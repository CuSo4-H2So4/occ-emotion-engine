#!/usr/bin/env python3
"""
semantic_polarity.py — 向量化语义极性判定层（OCC Emotion Engine 第二层）

关键词层（第一层）只认字面：换个措辞就认不出——「我有点顶不住了」命中不了
「扛不住」的语义域。本模块用本地 embedding 模型把词表每个词条（+ 语义种子句）
embed 成向量，输入文本向量化后与词表算余弦相似度，超阈值即命中。

设计约束（它是增强件，不是主链）：
  - 延迟加载：构造函数不做任何重活，第一次 score() 才加载模型
  - 优雅降级：fastembed 未安装 / 模型加载失败 → 打一次日志，之后永远返回
    None，调用方自动退回纯关键词；绝不抛异常拖垮情感引擎主链
  - 离线可用：模型走本地缓存（模型缓存目录显式指定，因为 TMPDIR 被改掉时
    fastembed 的默认缓存目录会跟着跑偏）。本模块不再设置 HF_HUB_OFFLINE；
    需要完全离线请自己 export HF_HUB_OFFLINE=1
  - 词表向量磁盘缓存：词表不变就不重新 embed

依赖（可选）：fastembed、numpy。两者缺失时本模块仍可 import，只是不可用。

组合关系：向量化本身在 bge_encoder.BgeEncoder（无状态，只管模型懒加载、锁、embed）；
本类只负责「词表向量 + 余弦最近邻」，线性分类头 linear_polarity.LinearPolarity 组合的是
同一个编码器——两个后端平等，互不碰对方的私有字段。

用法：
    from semantic_polarity import SemanticPolarity, build_vocabulary
    sem = SemanticPolarity(build_vocabulary(), threshold=0.70)
    hit = sem.score("我有点顶不住了")
    if hit: print(hit.label, hit.polarity, hit.similarity)
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("occ.semantic")


def _import_bge_encoder() -> Any:
    """导入同目录的 bge_encoder。

    先走常规 import；失败再按文件路径加载——插件不一定把本目录放进 sys.path
    （它会用 spec_from_file_location 单独加载本文件），常规导入在那条路径上必然失败。
    """
    import importlib.util  # noqa: PLC0415
    try:
        import bge_encoder  # noqa: PLC0415
        return bge_encoder
    except ImportError:
        pass
    path = Path(__file__).resolve().with_name("bge_encoder.py")
    spec = importlib.util.spec_from_file_location("occ_bge_encoder", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_bge = _import_bge_encoder()
BgeEncoder = _bge.BgeEncoder
DEFAULT_MODEL = _bge.DEFAULT_MODEL
DEFAULT_MAX_CHARS = _bge.DEFAULT_MAX_CHARS
DEFAULT_THRESHOLD = 0.70          # 标定：中性短句噪声区 <0.70（"。。"=0.667、"困死了"=0.698），真命中 ≥0.74
DEFAULT_MARGIN = 0.03          # 胜出类至少要比次高类高这么多（防「你好呀」被夸奖类吸走）
DEFAULT_MAX_CHARS = 256        # 输入截断：极性判定只看开头，省算力

# 四个语义类。positive/negative 是「对 AI 的态度」，compassion 是「主人自己的困境」
# （引擎要共情不罚），neutral 是竞争类——中性闲聊/技术任务句子最像它，就不会被极性类抢走。
CLASSES = ("positive", "negative", "compassion", "neutral")

# 语义种子句：短词的向量太散（「辛苦了」会把「快崩溃了」吸成正面），每类补几句
# 典型整句做锚点，判定质量主要来自这里。
ANCHORS: Dict[str, List[str]] = {
    "positive": [
        "你真棒，做得好", "太厉害了，好聪明", "好喜欢你，爱你", "谢谢你，多谢啦",
        "干得漂亮，真给力", "真贴心，帮大忙了", "你真可爱，好乖", "靠谱，好用，好使",
        "干得好，成了，搞定了", "辛苦了，谢谢你帮忙", "你可帮了我大忙，救了我一命",
    ],
    "negative": [
        "你真讨厌，恨你", "你就是个废物，真没用", "滚蛋，闭嘴，别烦我", "气死我了，太气人了",
        "你让我很失望", "你这样很丢人", "太差劲了，不如原来，退步了", "答非所问，重说",
        "你搁这儿糊弄我呢", "敷衍，冷漠，冷淡", "我不想理你了", "什么破玩意",
        "你就不能上点心吗", "你让我很心寒", "说的什么乱七八糟的", "一点用都没有，白搭", "你写的这代码真烂", "又搞砸了，能不能认真点",
    ],
    "compassion": [
        "我有点顶不住了，撑不下去了", "快崩溃了，心态炸了", "心里憋得慌，好难受",
        "今天过得挺糟心的", "太难了，压力好大", "我好累，心累，疲惫", "难过，伤心，想哭",
        "倒霉透了", "不想干了，想躺平", "最近状态很差，情绪低落",
    ],
    "neutral": [
        "你好呀", "今天天气不错呢", "帮我看看这个配置", "明天几点开会？",
        "嗯，好的，知道了", "报错了，端口连不上，帮我看看日志", "把这个函数改成异步的",
        "不用了，我自己来就行", "这代码写得真烂，重构一下",
    ],
}


def build_vocabulary(positive: Sequence[str] = (), negative: Sequence[str] = (),
                     compassion: Sequence[str] = (), neutral: Sequence[str] = (),
                     include_anchors: bool = True) -> Dict[str, List[str]]:
    """合成语义层词表（去重、去空、保持顺序）：种子句 + 可选的关键词层词条。

    标定结论（bge-small-zh-v1.5，60+ 句对照）：裸词条（"没用"、"不行"）向量太散，
    并入后误报明显上升（"不用了"→negative 0.81、"可以"→0.77），所以默认只含种子句；
    positive/negative/compassion/neutral 参数留给想并入自定义词条的调用方。
    """
    extra = {"positive": positive, "negative": negative,
             "compassion": compassion, "neutral": neutral}
    vocab: Dict[str, List[str]] = {}
    for cls in CLASSES:
        seen: List[str] = []
        for phrase in (list(ANCHORS[cls]) if include_anchors else []) + [p for p in extra[cls]]:
            phrase = (phrase or "").strip()
            if phrase and phrase not in seen:
                seen.append(phrase)
        vocab[cls] = seen
    return vocab


@dataclass(frozen=True)
class SemanticHit:
    """一次语义命中。polarity: positive→+1 / negative→-1 / compassion→-1（VA 走负，好感不罚）。"""
    label: str
    polarity: float
    similarity: float
    entry: str

    @property
    def is_compassion(self) -> bool:
        return self.label == "compassion"


class SemanticPolarity:
    """向量化语义极性判定（第二层）。不可用即降级，永不抛异常。"""

    def __init__(self, vocabulary: Dict[str, Sequence[str]], enabled: bool = True,
                 threshold: float = DEFAULT_THRESHOLD, model: str = DEFAULT_MODEL,
                 model_cache_dir: Optional[str] = None, margin: float = DEFAULT_MARGIN,
                 vector_cache_dir: Optional[str] = None,
                 max_chars: int = DEFAULT_MAX_CHARS, encoder: Any = None):
        if set(vocabulary) != set(CLASSES):
            raise ValueError(f"vocabulary 必须恰好包含四类: {CLASSES}")
        self.vocabulary = {k: [str(x).strip() for x in v if str(x).strip()] for k, v in vocabulary.items()}
        # 空类校验：空类别会让 _normalize 抛 AxisError、score 抛 ValueError（边界崩溃）
        empty_classes = [cls for cls in CLASSES if not self.vocabulary[cls]]
        if empty_classes:
            raise ValueError(f"vocabulary 存在空类别: {empty_classes}")
        self.enabled = enabled
        self.threshold = float(threshold)
        self.margin = float(margin)      # 曾经被下面的 self.margin = margin 覆盖成字符串
        self.model_name = model
        self.max_chars = int(max_chars)
        # 编码器只管「模型懒加载 + 锁 + embed」，可以与线性分类头共享同一个实例
        self._encoder = encoder or BgeEncoder(model, enabled=enabled, model_cache_dir=model_cache_dir,
                                              max_chars=self.max_chars)
        # 词表向量缓存目录：默认跟模型缓存放一起
        self._model_cache_dir = self._encoder.cache_dir   # 词表向量缓存默认落在模型缓存旁边
        self._vector_cache_dir = vector_cache_dir or self._model_cache_dir
        self._model: Any = None            # 就绪后指向编码器的模型对象
        self._vectors: Any = None          # {cls: normalized ndarray [n, dim]}
        self._np: Any = None
        self._lock = threading.RLock()
        self._state = "init"               # init → ready / unavailable
        self._unavailable_reason: Optional[str] = None

    # ------------------------------------------------------------------ 状态
    @property
    def state(self) -> str:
        """init（未加载）/ ready / unavailable（已降级）。"""
        return self._state

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._unavailable_reason

    def disable(self, reason: str = "disabled by caller") -> None:
        """手动关闭语义层（之后 score() 永远返回 None）。"""
        with self._lock:
            if self._state != "unavailable":
                self._state = "unavailable"
                self._unavailable_reason = reason
                logger.warning("occ.semantic: 语义层已关闭（%s），退回纯关键词", reason)

    def _mark_unavailable(self, reason: str) -> None:
        self._state = "unavailable"
        self._unavailable_reason = reason
        self._model = None
        self._vectors = None
        logger.warning("occ.semantic: 语义层不可用（%s），退回纯关键词", reason)

    # ------------------------------------------------------------------ 加载
    def _ensure_ready(self) -> bool:
        """懒加载：线程安全，只尝试一次，失败即永久降级。"""
        with self._lock:
            if self._state == "ready":
                return True
            if self._state == "unavailable":
                return False
            if not self.enabled:
                self._mark_unavailable("enabled=False")
                return False
            try:
                self._load()
            except Exception as exc:  # noqa: BLE001 — 语义层任何故障都不能冒泡
                self._mark_unavailable(f"{type(exc).__name__}: {exc}")
                return False
            self._state = "ready"
            logger.info("occ.semantic: 语义层就绪 model=%s threshold=%.2f entries=%d",
                        self.model_name, self.threshold,
                        sum(len(v) for v in self.vocabulary.values()))
            return True

    def _load(self) -> None:
        # 模型加载、HF_HUB_OFFLINE 不污染、缓存目录都在 BgeEncoder 里；这里只管词表向量。
        if not self._encoder.ensure_ready():
            raise RuntimeError(f"编码器不可用: {self._encoder.unavailable_reason}")
        self._np = self._encoder.np
        self._model = self._encoder.model

        cached = self._load_vector_cache()
        if cached is not None:
            self._vectors = cached
            return
        vecs: Dict[str, Any] = {}
        for cls in CLASSES:
            vecs[cls] = self._normalize(self._np.array(self._encoder.embed_documents(self.vocabulary[cls])))
        self._vectors = vecs
        self._save_vector_cache(vecs)

    def _normalize(self, mat: Any) -> Any:
        """行向量 L2 归一化（零向量防除零）→ 余弦相似度即点积。空矩阵原样返回。"""
        np = self._np
        if getattr(mat, "shape", (0,))[0] == 0:
            return mat
        return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)

    def _cache_key(self) -> str:
        payload = json.dumps({"model": self.model_name, "vocab": self.vocabulary},
                             ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _cache_file(self) -> Path:
        return Path(self._vector_cache_dir) / f"occ_semantic_vocab_{self._cache_key()}.npz"

    def _load_vector_cache(self) -> Optional[Dict[str, Any]]:
        path = self._cache_file()
        if not path.exists():
            return None
        try:
            np = self._np
            with np.load(path, allow_pickle=False) as data:
                out = {cls: data[cls] for cls in CLASSES}
            if all(out[cls].shape[0] == len(self.vocabulary[cls]) for cls in CLASSES):
                return out
            logger.info("occ.semantic: 词表向量缓存形状不符，重新 embed")
        except Exception as exc:  # noqa: BLE001 — 缓存坏了就重算
            logger.info("occ.semantic: 词表向量缓存读取失败（%s），重新 embed", exc)
        return None

    def _save_vector_cache(self, vecs: Dict[str, Any]) -> None:
        path = self._cache_file()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._np.savez(path, **vecs)
        except Exception as exc:  # noqa: BLE001 — 缓存写失败不影响判定
            logger.info("occ.semantic: 词表向量缓存写入失败（%s），忽略", exc)

    # ------------------------------------------------------------------ 判定
    def _embed_query(self, text: str) -> Any:
        # 持编码器的锁做推理：与线性头共享同一个模型对象时，onnx 调用必须串行
        model = self._model if self._model is not None else self._encoder.model
        with self._encoder.lock:
            vec = next(iter(model.query_embed([text])))
        return self._normalize(self._np.asarray(vec).reshape(1, -1))[0]

    def score(self, text: str) -> Optional[SemanticHit]:
        """返回最像的语义类命中；未超阈值 / 未启用 / 不可用 / 纯符号 → None。

    阈值边界：best <= threshold 不命中（恰好等于阈值也不算），best > threshold 才命中；
    另外胜出类要比次高类高出 margin，防止「你好呀」被夸奖类吸走。
    并发：每类的 (max_sim, best_idx) 在锁内一次算完；锁外只做纯数值比较与构造，
    不再二次访问 self._vectors（否则 disable()/降级把 _vectors 置 None 时会 TypeError）。
    """
        if not isinstance(text, str) or not self._ensure_ready():
            return None
        text = text.strip()[: self.max_chars]
        # 纯符号/空串没有语义（"？"、"。。" 的向量会乱飘到 0.6+）
        if not text or not any(ch.isalnum() for ch in text):
            return None
        try:
            with self._lock:
                if self._state != "ready" or self._vectors is None:   # 等锁期间被降级
                    return None
                q = self._embed_query(text)
                best_per_cls = {}
                for cls in CLASSES:
                    vectors = self._vectors.get(cls)
                    if vectors is None or vectors.shape[0] == 0:      # 空类不参与竞争
                        continue
                    scores = vectors @ q
                    idx = int(scores.argmax())
                    best_per_cls[cls] = (float(scores[idx]), idx)
        except Exception as exc:  # noqa: BLE001 — 推理故障 → 降级，不冒泡
            with self._lock:
                self._mark_unavailable(f"推理失败 {type(exc).__name__}: {exc}")
            return None

        if len(best_per_cls) < 2:      # 只剩一个可用类别，无从比较，保守不判
            return None
        ranked = sorted(best_per_cls.items(), key=lambda kv: -kv[1][0])
        (label, (best, best_idx)), (_, (second, _)) = ranked[0], ranked[1]
        # 阈值边界：恰好等于阈值不算命中；胜出类还要领先次高类 margin
        if best <= self.threshold or best - second < self.margin:
            return None
        if label == "neutral":
            return None
        polarity = {"positive": 1.0, "negative": -1.0, "compassion": -1.0}[label]
        # 强度随相似度线性抬升：刚过阈值 ≈ 0.5，完全一致 = 1.0
        polarity *= 0.5 + 0.5 * (best - self.threshold) / max(1e-6, 1.0 - self.threshold)
        entry = self.vocabulary[label][best_idx]
        return SemanticHit(label=label, polarity=polarity, similarity=best, entry=entry)


__all__ = ["SemanticPolarity", "SemanticHit", "build_vocabulary", "ANCHORS", "CLASSES",
           "DEFAULT_MODEL", "DEFAULT_THRESHOLD", "BgeEncoder"]
