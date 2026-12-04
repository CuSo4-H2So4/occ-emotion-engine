#!/usr/bin/env python3
"""V2 复审发布清单回归：P0 异常逃逸 / 阈值边界 / 编码器解耦 / 正向召回 / tanh 梯度 / 训练隔离。

全部用假编码器，不依赖 fastembed——回归要在任何机器上都能跑。
真实模型的 OOD 指标下限（含正向召回 ≥0.75）在 test_ood_benchmark.py 里。
"""

import importlib.util
import inspect
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

import linear_polarity as LP  # noqa: E402
import occ_engine_demo as E  # noqa: E402
import semantic_polarity as SP  # noqa: E402
import train_linear_head as T  # noqa: E402
from bge_encoder import BgeEncoder  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CLASSES5 = ["positive", "negative", "compassion", "neutral", "sarcasm"]


class FakeEncoder:
    """不加载模型的编码器（与 BgeEncoder 公开接口同形）：embed_query 永远返回同一向量。"""

    model_name = "fake/bge"
    unavailable_reason = None
    cache_dir = "/nonexistent"

    def __init__(self, vec, fail=False):
        self._vec = np.asarray(vec, dtype=np.float32)
        self._fail = fail
        self.dim = int(self._vec.shape[0])
        self.state = "ready"
        self.np = np
        self.lock = threading.RLock()
        self.document_calls = 0

    def ensure_ready(self):
        return True

    def embed_query(self, text):
        if self._fail:
            raise RuntimeError("onnx dead")
        return self._vec

    def embed_documents(self, texts):
        self.document_calls += 1
        return [self._vec for _ in texts]

    @property
    def model(self):
        return self                      # 锚点层直接用 model.query_embed

    def query_embed(self, texts):
        return [self._vec]


class FakeSemantic:
    """可编程的假语义层：返回预设命中，并记录被调用的文本。"""

    state = "ready"

    def __init__(self, label, polarity):
        self.hit = LP.SemanticHit(label=label, polarity=polarity, similarity=0.6, entry="fake")
        self.calls = []

    def score(self, text):
        self.calls.append(text)
        return self.hit


def write_head(directory, classes=None, W=None, b=None, T=1.0, threshold=0.5, dim=4):
    """在临时目录里写一份权重文件。"""
    classes = list(classes or CLASSES5)
    if W is None:                       # 默认：positive 遥遥领先（置信度 ≈ 0.998）
        W = np.zeros((len(classes), dim), dtype=np.float32)
        W[0, 0] = 6.0
    else:
        W = np.asarray(W, dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32) if b is None else np.asarray(b, dtype=np.float32)
    meta = json.dumps({"threshold": threshold})
    path = Path(directory) / "head.npz"
    np.savez(path, W=W, b=b, classes=np.array(classes), T=np.float64(T), meta=meta)
    return path


def confidence_of(lin, text="随便"):
    """用与 LinearPolarity.score 完全相同的运算序列复算置信度（逐位一致，用于卡边界）。"""
    q = lin._encoder.embed_query(text)
    logits = (lin._W @ q + lin._b) / lin._T
    logits = logits - logits.max()
    probs = np.exp(logits)
    probs = probs / probs.sum()
    return float(probs[int(probs.argmax())])


# =====================================================================
# A. [P0] LinearPolarity：脏权重不许击穿主链
# =====================================================================
class TestLinearHeadSafety(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _lin(self, path, fail=False):
        return LP.LinearPolarity(head_path=str(path), encoder=FakeEncoder(self.vec, fail=fail))

    def test_dirty_classes_are_rejected_not_keyerror(self):
        """复审 P0：classes 混入拼错/新增类别名 → _load_head 拒载，而不是 score() 里 KeyError。"""
        path = write_head(self.tmp.name, classes=["positiv", "negative", "compassion", "neutral", "sarcasm"])
        with self.assertRaises(ValueError) as ctx:
            self._lin(path)._load_head()
        self.assertIn("未知类别", str(ctx.exception))

    def test_score_returns_none_on_dirty_classes(self):
        """脏权重走完整 score() 路径：返回 None + 降级，主链拿不到任何异常。"""
        path = write_head(self.tmp.name, classes=CLASSES5 + ["angry"])
        lin = self._lin(path)
        self.assertIsNone(lin.score("你真棒"))
        self.assertEqual(lin.state, "unavailable")
        self.assertIn("未知类别", lin.unavailable_reason)
        self.assertIsNone(lin.score("你真棒"), "降级后不重试")

    def test_inference_exception_degrades_and_never_raises(self):
        """推理异常 → 锁内降级 + 返回 None；之后永远 None。"""
        lin = self._lin(write_head(self.tmp.name), fail=True)
        self.assertIsNone(lin.score("你真棒"))
        self.assertEqual(lin.state, "unavailable")
        self.assertIn("推理失败", lin.unavailable_reason)

    def test_disable_after_ready_stops_scoring(self):
        lin = self._lin(write_head(self.tmp.name))
        self.assertIsNotNone(lin.score("你真棒"))
        lin.disable("caller")
        self.assertIsNone(lin.score("你真棒"))
        self.assertEqual(lin.unavailable_reason, "caller")

    def test_bad_temperature_and_nan_weights_rejected(self):
        with self.assertRaises(ValueError):
            self._lin(write_head(self.tmp.name, T=0.0))._load_head()
        W = np.zeros((5, 4), dtype=np.float32)
        W[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self._lin(write_head(self.tmp.name, W=W))._load_head()

    def test_old_weights_without_temperature_still_load(self):
        """兼容：没有 T 键的旧权重按 T=1 加载。"""
        path = Path(self.tmp.name) / "old.npz"
        W = np.zeros((5, 4), dtype=np.float32)
        W[0, 0] = 6.0
        np.savez(path, W=W, b=np.zeros(5, dtype=np.float32), classes=np.array(CLASSES5),
                 meta=json.dumps({"threshold": 0.5}))
        lin = self._lin(path)
        self.assertEqual(lin._T, 1.0)
        self.assertEqual(lin.score("你真棒").label, "positive")


# =====================================================================
# B. [P1] 阈值边界：两后端统一为「恰好等于阈值不命中」
# =====================================================================
class TestThresholdBoundary(unittest.TestCase):

    def test_linear_equal_threshold_is_miss_just_below_hits(self):
        """线性头：conf == threshold 不命中；conf 略大于 threshold 命中，强度 0.5。"""
        W = np.zeros((5, 4), dtype=np.float32)
        W[0, 0] = 2.0                     # positive 领先但未饱和 → 置信度可卡在阈值附近
        with tempfile.TemporaryDirectory() as tmp:
            lin = LP.LinearPolarity(head_path=str(write_head(tmp, W=W)), encoder=FakeEncoder([1, 0, 0, 0]))
            self.assertTrue(lin._ensure_ready())
            conf = confidence_of(lin)
            lin.threshold = conf
            self.assertIsNone(lin.score("你真棒"), "置信度恰好等于阈值不应命中")
            lin.threshold = float(np.nextafter(conf, 0.0))
            hit = lin.score("你真棒")
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.polarity, 0.5, places=6)

    def test_linear_and_training_use_le_comparison(self):
        """线性头与训练脚本选阈值用的是同一边界；锚点层既有行为不动。"""
        self.assertIn("conf <= threshold", inspect.getsource(LP.LinearPolarity.score))
        self.assertNotIn("conf < threshold", inspect.getsource(LP.LinearPolarity.score))
        train_src = (ROOT / "train_linear_head.py").read_text(encoding="utf-8")
        self.assertIn("conf[i] <= threshold", train_src)
        self.assertIn("best <= self.threshold", inspect.getsource(SP.SemanticPolarity.score))

    def test_anchor_boundary_unchanged(self):
        """锚点层：相似度恰好等于阈值不命中（与 test_semantic_polarity 的既有断言同口径）。"""
        vocab = {"positive": ["pos"], "negative": ["neg"], "compassion": ["comp"], "neutral": ["neu"]}
        sem = SP.SemanticPolarity(vocab, threshold=1.0, margin=0.0, model_cache_dir="/nonexistent")
        table = {"pos": [1.0, 0.0], "neg": [-1.0, 0.0], "comp": [0.0, 1.0], "neu": [0.0, -1.0]}

        class Query:
            def query_embed(self, texts):
                return [np.array([1.0, 0.0], dtype="float32")]

        sem._np, sem._model = np, Query()
        sem._vectors = {c: sem._normalize(np.array([table[v[0]]])) for c, v in vocab.items()}
        sem._state = "ready"
        self.assertIsNone(sem.score("x"))
        sem.threshold = 0.99
        self.assertIsNotNone(sem.score("x"))


# =====================================================================
# C. [P1] 编码器解耦：两个后端平等组合 BgeEncoder
# =====================================================================
class TestEncoderDecoupling(unittest.TestCase):

    def test_no_private_field_access_between_backends(self):
        """4 处 `# noqa: SLF001` 清零；线性头不再读锚点层的 _vectors。"""
        for name in ("linear_polarity.py", "semantic_polarity.py", "bge_encoder.py"):
            src = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("noqa: SLF001", src, f"{name} 仍有跨对象私有字段访问")
        self.assertNotIn("_vectors", (ROOT / "linear_polarity.py").read_text(encoding="utf-8"))

    def test_linear_head_does_not_embed_anchor_vocabulary(self):
        """默认线性头冷启动不许 embed 锚点词表（以前只为了拿一个 512）。"""
        enc = FakeEncoder([1, 0, 0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            lin = LP.LinearPolarity(head_path=str(write_head(tmp)), encoder=enc)
            self.assertIsNotNone(lin.score("你真棒"))
        self.assertEqual(enc.document_calls, 0)
        default = LP.LinearPolarity()
        self.assertIsInstance(default._encoder, BgeEncoder)
        self.assertNotIsInstance(default._encoder, SP.SemanticPolarity)

    def test_both_backends_can_share_one_encoder(self):
        """同一个编码器实例同时供锚点层和线性头使用，查询都经过它。"""
        enc = FakeEncoder([1, 0])
        calls = []
        inner = enc.embed_query
        enc.embed_query = lambda text: (calls.append(text), inner(text))[1]
        vocab = {"positive": ["pos"], "negative": ["neg"], "compassion": ["comp"], "neutral": ["neu"]}
        with tempfile.TemporaryDirectory() as tmp:
            lin = LP.LinearPolarity(head_path=str(write_head(tmp, dim=2)), encoder=enc)
            self.assertEqual(lin.score("甲").label, "positive")
            self.assertIs(lin._encoder, enc)
            sem = SP.SemanticPolarity(vocab, threshold=0.5, margin=0.0, encoder=enc, vector_cache_dir=tmp)
            sem._np = np                      # 手动就绪（不加载模型），词表向量落在四个轴向
            sem._vectors = {"positive": sem._normalize(np.array([[1.0, 0.0]])),
                            "negative": sem._normalize(np.array([[-1.0, 0.0]])),
                            "compassion": sem._normalize(np.array([[0.0, 1.0]])),
                            "neutral": sem._normalize(np.array([[0.0, -1.0]]))}
            sem._state = "ready"
            self.assertIs(sem._encoder, enc)
            hit = sem.score("乙")              # 锚点层走 encoder.model.query_embed
        self.assertEqual(hit.label, "positive")
        self.assertEqual(calls, ["甲"])

    def test_encoder_refuses_before_ready(self):
        """BgeEncoder 未加载就 embed → 抛 RuntimeError（组合方在锁内接住降级），不返回空向量。"""
        enc = BgeEncoder()
        self.assertEqual(enc.state, "init")
        self.assertEqual(enc.dim, 0)
        with self.assertRaises(RuntimeError):
            enc.embed_query("x")
        off = BgeEncoder(enabled=False)
        self.assertFalse(off.ensure_ready())
        self.assertEqual(off.state, "unavailable")
        self.assertEqual(off.unavailable_reason, "enabled=False")

    def test_missing_fastembed_degrades_with_reason(self):
        saved = sys.modules.get("fastembed")
        sys.modules["fastembed"] = None
        try:
            enc = BgeEncoder(model="no-such/model-xyz", model_cache_dir="/nonexistent/occ-test")
            self.assertFalse(enc.ensure_ready())
        finally:
            if saved is None:
                del sys.modules["fastembed"]
            else:
                sys.modules["fastembed"] = saved
        self.assertEqual(enc.state, "unavailable")
        self.assertIn("依赖缺失", enc.unavailable_reason)

    def test_semantic_module_loads_by_file_path_without_sys_path(self):
        """插件按文件路径加载 semantic_polarity.py（目录不在 sys.path）时，仍能带回 BgeEncoder。"""
        saved_path = list(sys.path)
        saved = {k: sys.modules.pop(k) for k in ("occ_semantic_polarity_test", "bge_encoder")
                 if k in sys.modules}
        try:
            sys.path = [p for p in sys.path if p and Path(p).resolve() != ROOT]   # 去掉 '' 与仓库根
            self.assertFalse(any(Path(p or ".").resolve() == ROOT for p in sys.path))
            spec = importlib.util.spec_from_file_location("occ_semantic_polarity_test",
                                                          ROOT / "semantic_polarity.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module          # dataclass 要在 sys.modules 里找到自己的模块
            spec.loader.exec_module(module)
            self.assertEqual(module.BgeEncoder.__qualname__, "BgeEncoder")
            sem = module.SemanticPolarity(module.build_vocabulary())
            self.assertIsInstance(sem._encoder, module.BgeEncoder)
        finally:
            sys.path = saved_path
            sys.modules.pop("occ_semantic_polarity_test", None)
            sys.modules.update(saved)


# =====================================================================
# D. [P1] 正向召回：含否定字的夸奖、叹服、托付
# =====================================================================
class TestPositiveRecall(unittest.TestCase):

    POSITIVE = ["这次多亏了你，不然我真搞不定", "这次总算没让我失望", "你办事我放心", "服了你了，真有一套"]
    # 守门反例：修召回不许把真批评放进来
    STILL_NEGATIVE = ["你让我很失望", "并不好", "别让我失望", "太让人失望了", "你太不靠谱了"]

    def test_four_sentences_now_positive_at_keyword_layer(self):
        """V2 复审：「服了你了」「多亏了你」曾被判负/判零，「没让我失望」被「失望」判负。"""
        for text in self.POSITIVE:
            with self.subTest(text=text):
                r = E.analyze_polarity(text, semantic=False)
                self.assertGreater(r.polarity, 0.0, f"「{text}」是夸奖，关键词层应给正分")
                self.assertEqual(r.layer, "keyword")

    def test_real_reproach_stays_negative(self):
        for text in self.STILL_NEGATIVE:
            with self.subTest(text=text):
                self.assertLess(E.keyword_polarity(text)[0], 0.0, f"「{text}」是批评，不许被否定作用域翻转")

    def test_negation_scope_rules(self):
        """否定词只隔连接成分才翻转负面词；负面词自身带否定字的不参与。"""
        self.assertGreater(E.keyword_polarity("没有让人失望")[0], 0.0)
        self.assertGreater(E.keyword_polarity("并没有失望")[0], 0.0)
        self.assertLess(E.keyword_polarity("服务很不好")[0], 0.0)
        self.assertGreater(E.keyword_polarity("还是你靠谱，别人我都不放心")[0], 0.0, "「我放心」不连续，不算正向词")

    def test_new_guards_do_not_reward_sarcasm(self):
        """新增反讽构式（明褒实贬）一律 0 分，不给好感。"""
        for text in ("厉害厉害，这都能搞错", "真是辛苦你了呢，越帮越忙", "行吧，你开心就好",
                     "太感谢了，感谢到想打人", "您可真厉害，一句话给我整不会了"):
            with self.subTest(text=text):
                r = E.analyze_polarity(text, semantic=False)
                self.assertEqual(r.polarity, 0.0)
                self.assertTrue(r.detail.get("sarcasm_blocked"))


# =====================================================================
# E. [加分项] 负向惩罚 tanh 软限幅：强弱要有梯度
# =====================================================================
class TestNegativePenaltyGradient(unittest.TestCase):

    @staticmethod
    def _delta(polarity):
        """复现 EmotionEngine.process 里 pid_feedback 的入参（首轮、last_u=0）。"""
        st = E.EmotionState(attachment=50, affection=60)
        ev = E.appraise_event(st, polarity)
        va = (ev[1], ev[2]) if ev else (polarity * 0.3, 0.2)
        if va[0] < 0:
            va = (va[0] * 1.5, va[1] * 1.2)
        E.pid_feedback(st, polarity, va[0] * 0.8)
        return st.affection - 60

    def test_moderate_negative_keeps_headroom(self):
        """−0.6 不再撞墙：落在 −1.1 ~ −1.4（旧实现直接 −2.0）。"""
        d = self._delta(-0.6)
        self.assertLessEqual(d, -1.1)
        self.assertGreaterEqual(d, -1.4)

    def test_severe_negative_reaches_cap(self):
        d = self._delta(-1.0)
        self.assertLessEqual(d, -1.9)
        self.assertGreaterEqual(d, -2.0)

    def test_gradient_is_monotonic_and_capped(self):
        a = E.negative_penalty(0.6, -0.6, -0.54)
        b = E.negative_penalty(0.67, -0.67, -0.54)
        c = E.negative_penalty(1.0, -1.0, -0.54)
        self.assertLess(a, b)
        self.assertLess(b, c)
        self.assertAlmostEqual(c, 2.0, places=6)
        self.assertLessEqual(E.negative_penalty(5.0, 5.0, 5.0), 2.0 + 1e-9, "任何输入都不超过单轮上限")

    def test_engine_cap_holds_across_turns(self):
        """连凶两轮：每轮扣分都不超过 2.0，且第二轮不比第一轮更狠（D 项回落）。"""
        engine = E.EmotionEngine("T", semantic=False)
        engine.process("你真讨厌，我不想理你了")
        first = 60 - engine.state.affection
        engine.process("你真讨厌，我不想理你了")
        second = (60 - first) - engine.state.affection
        self.assertLessEqual(first, 2.0 + 1e-9)
        self.assertLessEqual(second, first)
        self.assertGreater(second, 1.0)


# =====================================================================
# F. [P1] 文档口径：「我真是太笨了」为什么进了语义层
# =====================================================================
class TestSelfDeprecationDoc(unittest.TestCase):

    TEXT = "我真是太笨了，这点小事都能搞砸"

    def test_keyword_table_score_is_zero_so_semantic_layer_runs(self):
        """README ① 列的 −0.50 不是词表命中：原始关键词分是 0，所以正常进入语义层（没有绕过短路）。"""
        self.assertEqual(E.keyword_polarity(self.TEXT)[0], 0.0)
        fake = FakeSemantic("negative", -0.62)
        r = E.analyze_polarity(self.TEXT, semantic=fake)
        self.assertEqual(fake.calls, [self.TEXT])
        self.assertEqual(r.layer, "semantic")
        self.assertTrue(r.is_compassion)
        self.assertLess(r.polarity, 0.0)

    def test_keyword_only_minus_half_is_compassion_default(self):
        """纯关键词模式下的 −0.50 是「只有共情词」的默认极性，输出文案要说明这一点。"""
        r = E.analyze_polarity(self.TEXT, semantic=False)
        self.assertEqual(r.polarity, -0.5)
        self.assertTrue(r.detail.get("compassion_default"))
        self.assertIn("非词表命中", E._fmt_polarity(r))


# =====================================================================
# G. 训练：温度缩放 + 阈值区间 + 泄露判定
# =====================================================================
class TestTrainingCalibration(unittest.TestCase):

    def test_temperature_scaling_lowers_nll(self):
        """过度自信的 logits（放大 3 倍）→ 拟合出 T>1，NLL 下降。"""
        rng = np.random.RandomState(0)
        n = 600
        y = rng.randint(0, 5, n)
        Z = rng.normal(size=(n, 5)) * 0.2
        Z[np.arange(n), y] += 0.6
        Z3 = Z * 5.0                                   # 置信度被抬高到 ≈0.9+
        y = np.where(rng.rand(n) < 0.25, rng.randint(0, 5, n), y)   # 但 25% 的标签它根本学不会
        before = T._nll(Z3, y, 1.0)
        temp = T._fit_temperature(Z3, y)
        self.assertGreater(temp, 1.0)
        self.assertLess(T._nll(Z3, y, temp), before)

    def test_leak_rule_catches_exact_and_substring(self):
        self.assertTrue(T._is_leak("你先把大纲写出来", "你先把大纲写出来"))
        self.assertTrue(T._is_leak("被退回来了", "今天又被退回来了，白干一天"))
        self.assertTrue(T._is_leak("说了一长串", "说了一长串啊"))
        self.assertFalse(T._is_leak("靠谱", "还是你靠谱，别人我都不放心"), "1–2 字通用词不算泄露")
        self.assertFalse(T._is_leak("干得不错噢", "干得不错，继续保持"))

    def test_synthetic_corpus_has_no_ood_overlap(self):
        import ood_benchmark as B
        self.assertEqual(B.training_overlaps(B.load_cases()), [])

    def test_shipped_weights_are_calibrated_in_range(self):
        """随仓库发布的权重：温度 >0、阈值落在 0.45–0.55 且不低于扫描下限。"""
        with np.load(ROOT / "occ_linear_head.npz", allow_pickle=False) as data:
            temp = float(data["T"])
            meta = json.loads(str(data["meta"]))
            classes = [str(c) for c in data["classes"]]
        self.assertGreater(temp, 0.0)
        self.assertEqual(meta["temperature"], round(temp, 3))
        self.assertGreaterEqual(meta["threshold"], T.MIN_THRESHOLD)
        self.assertGreaterEqual(meta["threshold"], 0.45)
        self.assertLessEqual(meta["threshold"], 0.55)
        self.assertTrue(set(classes) <= LP.VALID_CLASSES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
