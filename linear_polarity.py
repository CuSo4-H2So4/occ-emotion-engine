#!/usr/bin/env python3
"""linear_polarity.py — 语义层第三选项：bge 向量上的轻量线性分类头（默认后端）。

架构评审 P1-3：单锚点「最大余弦 + margin」在 bge 的各向异性空间里泛化有限，
而 5 分类线性头（W@x+b → softmax）零额外推理耗时、概率可校准、权重只有十几 KB。

三个后端：
    ① 关键词层                 occ_engine_demo.keyword_polarity（永远在，第一层）
    ② 锚点最近邻               semantic_polarity.SemanticPolarity   OCC_SEMANTIC_BACKEND=anchors
    ③ 线性分类头（本文件，默认） LinearPolarity                        OCC_SEMANTIC_BACKEND=linear
    `auto`（默认）：仓库里有权重文件就走 ③，没有就退回 ②，再没有就纯关键词。

五个类：positive / negative / compassion / neutral / sarcasm。
    neutral、sarcasm 是「弃权类」——.argmax 落在这两类就不给极性（宁可不加分也不错加分）。
    阈值是 softmax 置信度：conf <= threshold 同样不给极性（与锚点层「恰好等于阈值不算命中」同一边界语义）。
    推理前 logits 先除以温度 T（train_linear_head.py 在合成留出集上做温度缩放校准）。

设计约束与锚点层一致：懒加载、失败永久降级、任何异常都不冒泡到情感主链。
组合关系：本类与 SemanticPolarity 平等地组合同一个无状态编码器 bge_encoder.BgeEncoder，
不读取对方的任何私有字段；默认 auto 走线性头时，不再为了拿向量维度把锚点词表 embed 一遍。
"""

from __future__ import annotations

import json
import logging
import math
import threading
from pathlib import Path
from typing import Any, Optional

from bge_encoder import BgeEncoder, DEFAULT_MAX_CHARS, DEFAULT_MODEL
from semantic_polarity import SemanticHit

logger = logging.getLogger("occ.semantic.linear")

DEFAULT_HEAD_PATH = Path(__file__).resolve().parent / "occ_linear_head.npz"
DEFAULT_PROB_THRESHOLD = 0.55       # 权重 meta 里没写阈值时的兜底（盲猜线 0.20 之上留足余量）
LABEL_POLARITY = {"positive": 1.0, "negative": -1.0, "compassion": -1.0}
# 权重文件里允许出现的类别：三个给极性的类 + 两个弃权类。拼错/多出来的类别名一律拒载，
# 否则会在 score() 的查表处抛 KeyError 击穿主链。
VALID_CLASSES = frozenset(LABEL_POLARITY) | {"neutral", "sarcasm"}
ABSTAIN_CLASSES = ("neutral", "sarcasm")


class LinearPolarity:
    """bge 向量 + softmax 线性头。接口与 SemanticPolarity 同构（state/score）。"""

    backend = "linear"

    def __init__(self, head_path: Optional[str] = None, threshold: Optional[float] = None,
                 encoder: Any = None, enabled: bool = True,
                 model: str = DEFAULT_MODEL, max_chars: int = DEFAULT_MAX_CHARS):
        self.head_path = Path(head_path) if head_path else DEFAULT_HEAD_PATH
        self.threshold = float(threshold) if threshold is not None else None   # None → 用权重 meta 里的标定值
        self.max_chars = int(max_chars)
        self.enabled = enabled
        # 无状态编码器：只管模型懒加载、锁、embed。可与锚点层共享同一个实例
        self._encoder = encoder or BgeEncoder(model, enabled=enabled, max_chars=self.max_chars)
        self._np: Any = None
        self._W: Any = None
        self._b: Any = None
        self._classes: list = []
        self._meta: dict = {}
        self._T = 1.0
        self._lock = threading.RLock()
        self._state = "init"
        self._unavailable_reason: Optional[str] = None

    # ------------------------------------------------------------------ 状态
    @property
    def state(self) -> str:
        if self._state in ("ready", "unavailable"):
            return self._state
        return self._encoder.state

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._unavailable_reason or self._encoder.unavailable_reason

    @property
    def model_name(self) -> str:
        return self._encoder.model_name

    def disable(self, reason: str = "disabled by caller") -> None:
        with self._lock:
            if self._state != "unavailable":
                self._state = "unavailable"
                self._unavailable_reason = reason
                logger.warning("occ.semantic.linear: 线性头已关闭（%s）", reason)

    def _mark_unavailable(self, reason: str) -> None:
        self._state = "unavailable"
        self._unavailable_reason = reason
        logger.warning("occ.semantic.linear: 线性头不可用（%s），退回纯关键词", reason)

    # ------------------------------------------------------------------ 加载
    def _ensure_ready(self) -> bool:
        with self._lock:
            if self._state == "ready":
                return True
            if self._state == "unavailable":
                return False
            try:
                if not self.enabled:
                    raise RuntimeError("enabled=False")
                if not self._encoder.ensure_ready():
                    raise RuntimeError(f"编码器不可用: {self._encoder.unavailable_reason}")
                self._load_head()
            except Exception as exc:  # noqa: BLE001 — 任何故障都只降级
                self._mark_unavailable(f"{type(exc).__name__}: {exc}")
                return False
            self._state = "ready"
            logger.info("occ.semantic.linear: 线性头就绪 classes=%s threshold=%.2f T=%.2f dim=%d",
                        self._classes, self.threshold, self._T, self._W.shape[1])
            return True

    def _load_head(self) -> None:
        """载入并校验权重。任何不合法都在这里拒载（→ 降级），绝不留到 score() 才炸。"""
        np = self._encoder.np
        path = self.head_path
        if not path.exists():
            raise RuntimeError(f"权重缺失（先跑 train_linear_head.py）: {path}")
        with np.load(path, allow_pickle=False) as data:
            W = np.asarray(data["W"], dtype=np.float32)
            b = np.asarray(data["b"], dtype=np.float32)
            classes = [str(c) for c in data["classes"]]
            temperature = np.asarray(data["T"], dtype=np.float64).reshape(-1)[0] if "T" in data else 1.0
            meta = json.loads(str(data["meta"])) if "meta" in data else {}
        if W.ndim != 2 or W.shape[0] != len(classes) or b.shape[0] != len(classes):
            raise ValueError(f"权重形状不符: W={W.shape} b={b.shape} classes={classes}")
        if not classes or len(set(classes)) != len(classes):
            raise ValueError(f"类别表为空或有重复: {classes}")
        invalid = set(classes) - VALID_CLASSES
        if invalid:
            raise ValueError(f"权重包含未知类别: {sorted(invalid)}")
        dim = self._encoder.dim
        if W.shape[1] != dim:
            raise ValueError(f"权重维度 {W.shape[1]} 与模型维度 {dim} 不一致")
        if not (bool(np.isfinite(W).all()) and bool(np.isfinite(b).all())):
            raise ValueError("权重含 NaN/Inf")
        if not (math.isfinite(temperature) and temperature > 0):
            raise ValueError(f"温度 T 非法: {temperature}")
        if self.threshold is None:
            self.threshold = float(meta.get("threshold", DEFAULT_PROB_THRESHOLD))
        if not (math.isfinite(self.threshold) and 0.0 < self.threshold < 1.0):
            raise ValueError(f"阈值非法: {self.threshold}")
        self._np, self._W, self._b, self._classes, self._meta = np, W, b, classes, meta
        self._T = float(temperature)

    # ------------------------------------------------------------------ 判定
    def score(self, text: str) -> Optional[SemanticHit]:
        """返回最可能的语义类命中；弃权类 / 置信度不足 / 不可用 → None。

        铁律：状态核查、矩阵计算、查表全部在 self._lock 内完成，整个函数体不向外抛异常。
        边界：conf <= threshold 不命中（恰好等于阈值也不算），与锚点层一致。
        """
        if not isinstance(text, str) or not self._ensure_ready():
            return None
        text = text.strip()[: self.max_chars]
        if not text or not any(ch.isalnum() for ch in text):
            return None
        try:
            with self._lock:
                # 等锁期间可能被 disable()/降级：锁内二次核查，之后只读局部变量
                if self._state != "ready" or self._W is None or self._b is None:
                    return None
                W, b, classes, np = self._W, self._b, self._classes, self._np
                threshold, T = float(self.threshold), self._T     # 就绪后必为 float（_load_head 已校验）
                q = self._encoder.embed_query(text)        # 编码器自带推理锁（叶子锁，不会死锁）
                logits = (W @ q + b) / T
                logits = logits - logits.max()
                probs = np.exp(logits)
                probs = probs / probs.sum()
                idx = int(probs.argmax())
                label = classes[idx]
                conf = float(probs[idx])
                if label in ABSTAIN_CLASSES or conf <= threshold:
                    return None          # 反讽/中性：不给极性，宁可不加分也不错加分
                strength = 0.5 + 0.5 * (conf - threshold) / max(1e-6, 1.0 - threshold)
                return SemanticHit(label=label,
                                   polarity=LABEL_POLARITY[label] * strength,
                                   similarity=conf,
                                   entry=f"linear:{label} p={conf:.2f}")
        except Exception as exc:  # noqa: BLE001 — 推理故障 → 降级，不冒泡
            with self._lock:
                self._mark_unavailable(f"推理失败 {type(exc).__name__}: {exc}")
            return None


__all__ = ["LinearPolarity", "DEFAULT_HEAD_PATH", "DEFAULT_PROB_THRESHOLD", "VALID_CLASSES",
           "LABEL_POLARITY"]
