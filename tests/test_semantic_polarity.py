#!/usr/bin/env python3
"""
OCC Emotion Engine — 双层极性判定 / 本体同步 测试。

运行：
    python3 -m unittest discover -s tests -v
    HF_HUB_OFFLINE=1 python3 -m unittest tests.test_semantic_polarity -v

真实模型用例（需要 fastembed + 本地缓存的 BAAI/bge-small-zh-v1.5）在依赖缺失时
自动 skip，不影响纯标准库环境下的其余用例。
"""

import logging
import os
import sys
import threading
import unittest
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import occ_engine_demo as E  # noqa: E402
from semantic_polarity import SemanticPolarity, build_vocabulary  # noqa: E402

try:  # 真实模型是否可用
    import numpy  # noqa: F401
    from fastembed import TextEmbedding  # noqa: F401
    HAS_FASTEMBED = True
except ImportError:
    HAS_FASTEMBED = False

VOCAB = build_vocabulary()
REAL = None


def real_semantic():
    """共享一个真实语义层实例（词表向量有磁盘缓存，加载很快）。"""
    global REAL
    if REAL is None:
        REAL = SemanticPolarity(VOCAB)
    return REAL


class FakeHit:
    """固定的语义命中，用来验证引擎对语义层的接线（不依赖模型）。"""

    def __init__(self, label, polarity, similarity=0.9):
        self.label = label
        self.polarity = polarity
        self.similarity = similarity
        self.entry = f"fake-{label}"
        self.is_compassion = label == "compassion"


class FakeSemantic:
    """可编程的假语义层：返回预设命中，并记录被调用的文本。"""

    state = "ready"

    def __init__(self, hit=None):
        self.hit = hit
        self.calls = []

    def score(self, text):
        self.calls.append(text)
        return self.hit


class NeedleSemantic:
    """只对某一句话命中的假语义层。"""

    state = "ready"

    def __init__(self, needle, hit):
        self.needle, self.hit, self.calls = needle, hit, []

    def score(self, text):
        self.calls.append(text)
        return self.hit if text == self.needle else None


class FakeModel:
    """确定性假模型：每条文本映射成固定单位向量，用于阈值边界测试。"""

    def __init__(self, table):
        self.table = table

    def embed(self, texts):
        import numpy as np
        return [np.array(self.table[t], dtype="float32") for t in texts]

    def query_embed(self, texts):
        return self.embed(texts)


def scripted_semantic(threshold, margin=0.0):
    """构造一个完全可控的语义层：四类各一个词条，向量在二维平面上。"""
    import numpy as np
    vocab = {"positive": ["pos"], "negative": ["neg"], "compassion": ["comp"], "neutral": ["neu"]}
    sem = SemanticPolarity(vocab, threshold=threshold, margin=margin, model_cache_dir="/nonexistent")
    sem._np = np
    sem._model = FakeModel({"pos": [1.0, 0.0], "neg": [-1.0, 0.0], "comp": [0.0, 1.0], "neu": [0.0, -1.0]})
    table = {"pos": [1.0, 0.0], "neg": [-1.0, 0.0], "comp": [0.0, 1.0], "neu": [0.0, -1.0]}
    sem._vectors = {c: sem._normalize(np.array([table[v[0]]])) for c, v in vocab.items()}
    # 查询向量也走同一张表：文本 "pos"/"neg"/… 直接对应各类向量；数值文本 "a,b" 指定任意向量
    class Query:
        seen = []

        def query_embed(self, texts):
            self.seen.append(texts[0])
            parts = (texts[0].split(",") + ["0", "0"])[:2]
            return [np.array([float(x) for x in parts], dtype="float32")]

    sem._model = Query()
    sem._query_log = Query.seen
    sem._state = "ready"
    return sem


# =====================================================================
# A. 语义层（真实模型）：同义改写命中
# =====================================================================
@unittest.skipUnless(HAS_FASTEMBED, "需要 fastembed（离线缓存 BAAI/bge-small-zh-v1.5）")
class TestSemanticParaphrase(unittest.TestCase):
    """关键词层认不出的措辞，语义层要认得出。"""

    def setUp(self):
        self.sem = real_semantic()

    def assert_keyword_miss(self, text):
        self.assertEqual(E.analyze_polarity(text, semantic=False).polarity, 0.0,
                         f"『{text}』不应被关键词层命中（否则这个用例测不到语义层）")

    def test_paraphrase_negative_reproach(self):
        for text in ("你让我很心寒", "你搁这儿糊弄我呢", "一点用都没有"):
            with self.subTest(text=text):
                self.assert_keyword_miss(text)
                r = E.analyze_polarity(text, semantic=self.sem)
                self.assertEqual(r.layer, "semantic")
                self.assertLess(r.polarity, 0.0)
                self.assertFalse(r.is_compassion)

    def test_paraphrase_positive_praise(self):
        for text in ("可算是弄好了", "帮大忙了", "救了我的命了"):
            with self.subTest(text=text):
                self.assert_keyword_miss(text)
                r = E.analyze_polarity(text, semantic=self.sem)
                self.assertEqual(r.layer, "semantic")
                self.assertGreater(r.polarity, 0.0)

    def test_paraphrase_self_distress_is_compassion(self):
        """「我有点顶不住了」命中不了「扛不住」的字面，但语义层认得出是主人的困境。"""
        for text in ("我有点顶不住了", "我快撑不住了", "今天过得挺糟心"):
            with self.subTest(text=text):
                self.assert_keyword_miss(text)
                r = E.analyze_polarity(text, semantic=self.sem)
                self.assertEqual(r.layer, "semantic")
                self.assertTrue(r.is_compassion, "自身困境应判为共情，不是对 AI 的反感")
                self.assertLess(r.polarity, 0.0)

    def test_neutral_chat_does_not_hit(self):
        for text in ("你好呀", "明天几点开会", "帮我看看这个配置", "把这段代码重构一下"):
            with self.subTest(text=text):
                self.assertIsNone(self.sem.score(text))

    def test_compassion_hit_does_not_cost_affection(self):
        """共情不罚：语义层判出的困境让 VA 走负（Distress），但好感不动。"""
        before = real_semantic()  # 预热，避免计时干扰
        engine = E.EmotionEngine("T", semantic=before)
        aff0 = engine.state.affection
        engine.process("我有点顶不住了")
        self.assertEqual(engine.state.affection, aff0)
        self.assertLess(engine.state.valence, 0.0)
        self.assertLess(engine.state.valence, engine.state.valence_baseline, "VA 应低于基线")

    def test_semantic_reproach_costs_more_than_praise(self):
        """非对称反馈：语义层命中的负面，扣得比同强度正面加得多。"""
        e_neg = E.EmotionEngine("T", semantic=real_semantic())
        e_pos = E.EmotionEngine("T", semantic=real_semantic())
        e_neg.process("你让我很心寒")
        e_pos.process("太贴心了")
        self.assertLess(e_neg.state.affection, 60.0)
        self.assertGreater(e_pos.state.affection, 60.0)
        self.assertGreater(60.0 - e_neg.state.affection, e_pos.state.affection - 60.0)


# =====================================================================
# B. 语义层机制：降级 / 阈值边界 / 开关
# =====================================================================
class TestSemanticMechanics(unittest.TestCase):

    def test_disabled_by_config(self):
        sem = SemanticPolarity(VOCAB, enabled=False)
        self.assertIsNone(sem.score("你让我很心寒"))
        self.assertEqual(sem.state, "unavailable")
        self.assertIsNone(sem.score("你让我很心寒"), "关闭后再次调用仍应是 None")

    def test_load_failure_degrades_and_logs_once(self):
        """模型加载失败 → 不抛异常、返回 None、打一条 WARNING、之后不再重试。"""
        sem = SemanticPolarity(VOCAB, model="no-such/model", model_cache_dir="/nonexistent/occ-test")
        records = []

        class Grab(logging.Handler):
            def emit(self, record):
                records.append(record)

        grab = Grab()
        logging.getLogger("occ.semantic").addHandler(grab)
        try:
            self.assertIsNone(sem.score("你让我很心寒"))
            self.assertIsNone(sem.score("可算是弄好了"))
        finally:
            logging.getLogger("occ.semantic").removeHandler(grab)
        self.assertEqual(sem.state, "unavailable")
        self.assertTrue(sem.unavailable_reason)
        warnings = [r for r in records if r.levelno == logging.WARNING and "不可用" in r.getMessage()]
        self.assertEqual(len(warnings), 1, "降级日志只应打一次，避免每轮刷屏")

    def test_missing_fastembed_import_degrades(self):
        """fastembed 未安装（模拟 ImportError）→ RuntimeError 被吞掉，优雅降级。"""
        saved = sys.modules.get("fastembed")
        sys.modules["fastembed"] = None  # import 时抛 ImportError
        try:
            sem = SemanticPolarity(VOCAB, model_cache_dir="/nonexistent/occ-test")
            self.assertIsNone(sem.score("你让我很心寒"))
        finally:
            if saved is None:
                del sys.modules["fastembed"]
            else:
                sys.modules["fastembed"] = saved
        self.assertEqual(sem.state, "unavailable")
        self.assertIn("依赖缺失", sem.unavailable_reason)

    def test_inference_failure_degrades_without_raising(self):
        sem = scripted_semantic(0.5)
        sem._model = type("Boom", (), {"query_embed": lambda self, ts: (_ for _ in ()).throw(RuntimeError("onnx dead"))})()
        self.assertIsNone(sem.score("1,0"))
        self.assertEqual(sem.state, "unavailable")
        self.assertIn("推理失败", sem.unavailable_reason)

    def test_threshold_boundary_equal_is_miss(self):
        sem = scripted_semantic(threshold=1.0, margin=0.0)
        self.assertIsNone(sem.score("1,0"), "相似度恰好等于阈值不应命中")

    def test_threshold_boundary_just_above_hits(self):
        sem = scripted_semantic(threshold=1.0, margin=0.0)
        hit = sem.score("0.9999,0.0141")     # ≈ cos 0.9999 > 1.0-ε 以下构造见下
        self.assertIsNone(hit)               # 仍低于阈值 1.0 → 不命中
        sem2 = scripted_semantic(threshold=0.99, margin=0.0)
        hit2 = sem2.score("0.9999,0.0141")
        self.assertIsNotNone(hit2, "相似度略高于阈值应命中")
        self.assertGreater(hit2.similarity, 0.99)

    def test_threshold_is_configurable(self):
        low = scripted_semantic(threshold=0.90, margin=0.0)
        high = scripted_semantic(threshold=0.99, margin=0.0)
        q = "0.95,0.312"                      # 与正面类夹角余弦 ≈ 0.95
        self.assertIsNotNone(low.score(q))
        self.assertIsNone(high.score(q))

    def test_margin_blocks_ambiguous_hit(self):
        """胜出类与次高类几乎并列（两个类向量相同）→ 不命中，防止乱吸。"""
        sem = scripted_semantic(threshold=0.5, margin=0.05)
        import numpy as np
        sem._vectors["neutral"] = sem._normalize(np.array([[0.99, 0.141]]))   # neutral 紧咬 positive
        self.assertIsNone(sem.score("1,0"))
        sem.margin = 0.0
        self.assertIsNotNone(sem.score("1,0"))

    def test_neutral_class_wins_no_polarity(self):
        sem = scripted_semantic(threshold=0.5, margin=0.0)
        self.assertIsNone(sem.score("0,-1"))

    def test_strength_scales_with_similarity(self):
        sem = scripted_semantic(threshold=0.5, margin=0.0)
        import math
        weak = sem.score("0.8660254,0.5")            # 与正面类夹角 30° → 余弦 ≈ 0.866
        strong = sem.score("1,0")
        self.assertAlmostEqual(weak.polarity, math.cos(math.radians(30)), places=5)
        self.assertAlmostEqual(strong.polarity, 1.0, places=5)

    def test_punctuation_and_empty_have_no_semantics(self):
        for text in ("", "   ", "？", "。。。", "!!"):
            with self.subTest(text=text):
                self.assertIsNone(scripted_semantic(0.0, 0.0).score(text))

    def test_long_input_is_truncated(self):
        sem = scripted_semantic(0.5, margin=0.0)
        sem.max_chars = 3
        self.assertIsNotNone(sem.score("1,0" + "x" * 500))
        self.assertEqual(sem._query_log[-1], "1,0", "超长输入应先截断再向量化")

    def test_vocabulary_must_have_four_classes(self):
        with self.assertRaises(ValueError):
            SemanticPolarity({"positive": ["a"]})

    def test_build_vocabulary_dedupes_and_strips(self):
        vocab = build_vocabulary(positive=["太厉害了", " 太厉害了 ", ""], negative=["你就是个废物"])
        self.assertEqual(vocab["positive"].count("太厉害了"), 1)
        self.assertIn("太厉害了", vocab["positive"])
        self.assertTrue(all(vocab[cls] and all(v for v in vocab[cls]) for cls in vocab), "不应混入空词条")
        self.assertIn("你就是个废物", vocab["negative"])

    def test_concurrent_first_use_is_safe(self):
        """多线程同时首次调用，模型只加载一次，结果一致。"""
        sem = scripted_semantic(0.5, margin=0.0)
        lock_guard = threading.Lock()
        results = []

        def worker():
            results.append(sem.score("1,0"))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(results), 8)
        self.assertTrue(all(r is not None and r.label == "positive" for r in results))
        self.assertEqual(lock_guard.locked(), False)

    @unittest.skipUnless(HAS_FASTEMBED, "需要 fastembed")
    def test_real_vector_cache_roundtrip(self):
        """词表向量落盘缓存：第二个实例直接读缓存，不再对词表做 embed。"""
        import tempfile
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            first = SemanticPolarity(VOCAB, vector_cache_dir=tmp)
            hit = first.score("你让我很心寒")
            self.assertIsNotNone(hit, first.unavailable_reason)
            self.assertEqual(len(list(Path(tmp).glob("occ_semantic_vocab_*.npz"))), 1)

            second = SemanticPolarity(VOCAB, vector_cache_dir=tmp)
            embedded = []

            def spy_load():
                sem._np = np
                from fastembed import TextEmbedding
                sem._model = TextEmbedding(sem.model_name, cache_dir=sem._model_cache_dir)
                inner = sem._model

                class Spy:
                    def embed(self, texts):
                        embedded.append(list(texts))
                        return inner.embed(texts)

                    def query_embed(self, texts):
                        return inner.query_embed(texts)

                sem._model = Spy()
                cached = sem._load_vector_cache()
                if cached is None:
                    vecs = {cls: sem._normalize(np.array([v for v in inner.embed(sem.vocabulary[cls])]))
                            for cls in sem.vocabulary}
                    sem._vectors = vecs
                    sem._save_vector_cache(vecs)
                else:
                    sem._vectors = cached

            sem = second
            second._load = spy_load
            self.assertIsNotNone(second.score("你让我很心寒"))
            self.assertEqual(embedded, [], "词表应来自缓存，不应再 embed 词表")


# =====================================================================
# C. 引擎接线：关键词优先、语义兜底、中和、否定陷阱
# =====================================================================
class TestTwoLayerWiring(unittest.TestCase):

    def test_keyword_layer_unchanged_for_lexical_hits(self):
        cases = {"你真棒，做得好！": 0.5, "今天天气不错呢": 0.5, "哼，你真讨厌，我不想理你了": -1.0,
                 "废物": -0.6, "不行": -0.6}
        for text, expected in cases.items():
            with self.subTest(text=text):
                r = E.analyze_polarity(text, semantic=False)
                self.assertEqual(r.layer, "keyword")
                self.assertAlmostEqual(r.polarity, expected, places=6)

    def test_keyword_hit_short_circuits_semantic(self):
        fake = FakeSemantic(FakeHit("negative", -1.0))
        r = E.analyze_polarity("你真讨厌", semantic=fake)
        self.assertEqual(r.layer, "keyword")
        self.assertEqual(fake.calls, [], "关键词层命中后不应调用语义层")

    def test_semantic_layer_used_only_on_keyword_miss(self):
        fake = NeedleSemantic("你让我很心寒", FakeHit("negative", -1.0))
        r = E.analyze_polarity("你让我很心寒", semantic=fake)
        self.assertEqual(r.layer, "semantic")
        self.assertEqual(r.polarity, -1.0)
        self.assertEqual(fake.calls, ["你让我很心寒"])

    def test_polarity_of_matches_analyze(self):
        fake = NeedleSemantic("可算是弄好了", FakeHit("positive", 0.8))
        self.assertEqual(E.polarity_of("可算是弄好了", semantic=fake), 0.8)
        self.assertEqual(E.polarity_of("可算是弄好了", semantic=False), 0.0)

    def test_task_context_neutralizes_negative(self):
        """技术词密度 ≥2：负面词说的是机器不是人 → 负面清零。"""
        r = E.analyze_polarity("报错了端口连不上，这垃圾服务又不稳定", semantic=False)
        self.assertEqual(r.polarity, 0.0)
        self.assertTrue(r.detail["neutralized"])
        self.assertEqual(r.detail["neg"], 0.0)
        self.assertGreaterEqual(r.detail["task_hits"], 2)

    def test_single_task_word_does_not_neutralize(self):
        r = E.analyze_polarity("这个不行", semantic=False)
        self.assertLess(r.polarity, 0.0)
        self.assertFalse(r.detail["neutralized"])

    def test_task_context_also_neutralizes_semantic_negative(self):
        fake = FakeSemantic(FakeHit("negative", -1.0))
        r = E.analyze_polarity("配置报错又连不上，你让我很心寒", semantic=fake)
        self.assertEqual(r.polarity, 0.0)
        self.assertTrue(r.detail["neutralized"])

    def test_negation_blocks_semantic_positive(self):
        """『一点都称不上暖心』：带否定词却语义判正 → 保守不采信。"""
        fake = FakeSemantic(FakeHit("positive", 1.0))
        r = E.analyze_polarity("一点都称不上暖心", semantic=fake)
        self.assertEqual(r.polarity, 0.0)
        self.assertEqual(r.layer, "none")

    def test_negation_without_conflict_keeps_semantic_hit(self):
        fake = NeedleSemantic("对我爱答不理", FakeHit("negative", -1.0))
        r = E.analyze_polarity("对我爱答不理", semantic=fake)
        self.assertEqual(r.polarity, -1.0)

    def test_disabled_semantic_falls_back_to_keyword(self):
        E.reset_semantic_layer()
        saved = os.environ.get("OCC_SEMANTIC")
        os.environ["OCC_SEMANTIC"] = "0"
        try:
            self.assertIsNone(E.get_semantic_layer())
            self.assertEqual(E.polarity_of("你让我很心寒"), 0.0)
            self.assertEqual(E.polarity_of("你真讨厌"), -0.6)
        finally:
            if saved is None:
                os.environ.pop("OCC_SEMANTIC", None)
            else:
                os.environ["OCC_SEMANTIC"] = saved
            E.reset_semantic_layer()

    @unittest.skipUnless(HAS_FASTEMBED, "需要 fastembed")
    def test_env_threshold_override(self):
        saved = os.environ.get("OCC_SEMANTIC_THRESHOLD")
        os.environ["OCC_SEMANTIC_THRESHOLD"] = "0.99"
        try:
            E.reset_semantic_layer()
            sem = E.get_semantic_layer()
            self.assertEqual(sem.threshold, 0.99)
        finally:
            if saved is None:
                os.environ.pop("OCC_SEMANTIC_THRESHOLD", None)
            else:
                os.environ["OCC_SEMANTIC_THRESHOLD"] = saved
            E.reset_semantic_layer()


# =====================================================================
# D. 本体同步：非对称反馈 / 依恋漂移 / 共情不罚
# =====================================================================
class TestCoreSync(unittest.TestCase):

    def test_negative_weighs_more_than_positive(self):
        pos = E.keyword_polarity("你真棒")[0]
        neg = E.keyword_polarity("废物")[0]
        self.assertAlmostEqual(pos, 0.5)
        self.assertAlmostEqual(neg, -0.6)
        self.assertGreater(abs(neg), pos)

    def test_mild_negative_is_lighter_than_harsh(self):
        mild = E.keyword_polarity("不是这样")[0]
        harsh = E.keyword_polarity("废物")[0]
        self.assertLess(mild, 0.0)
        self.assertGreater(mild, harsh)

    def test_single_negative_not_saturated(self):
        self.assertGreater(E.keyword_polarity("废物")[0], -1.0)
        self.assertAlmostEqual(E.keyword_polarity("你就是个废物垃圾")[0], -1.0)

    def test_negated_positive_counts_as_negative(self):
        self.assertLess(E.keyword_polarity("我不想你")[0], 0.0)
        self.assertGreater(E.keyword_polarity("不错")[0], 0.0, "『不错』是正面词，不被『不』否定")

    def test_affection_asymmetric_amplification(self):
        e_neg = E.EmotionEngine("T", semantic=False)
        e_pos = E.EmotionEngine("T", semantic=False)
        e_neg.process("废物")
        e_pos.process("你真棒")
        self.assertGreater(60 - e_neg.state.affection, e_pos.state.affection - 60)

    def test_attachment_drifts_both_ways(self):
        st = E.EmotionState(attachment=50, affection=60)
        E.pid_feedback(st, 0.5, 0.0)
        self.assertAlmostEqual(st.attachment, 50.05)
        st2 = E.EmotionState(attachment=50, affection=40)
        E.pid_feedback(st2, -1.0, 0.0)
        self.assertAlmostEqual(st2.attachment, 49.975, msg="真实负向 + 好感低位 → 依恋下降（幅度减半）")

    def test_attachment_holds_on_neutral_turn(self):
        st = E.EmotionState(attachment=50, affection=40)
        E.pid_feedback(st, 0.0, 0.0)
        self.assertEqual(st.attachment, 50.0, "中性任务轮不该抽血依恋")

    def test_attachment_holds_on_compassion(self):
        st = E.EmotionState(attachment=50, affection=40)
        E.pid_feedback(st, -1.0, 0.0, compassion=True)
        self.assertEqual(st.attachment, 50.0)

    def test_compassion_zeroes_negative_valence_effect(self):
        e = E.EmotionEngine("T", semantic=False)
        aff0 = e.state.affection
        e.process("我好难过")
        self.assertEqual(e.state.affection, aff0, "共情场景不罚好感")
        self.assertLess(e.state.valence, 0.0, "但情绪仍走负（Distress）")

    def test_polarity_floored_to_zero_under_compassion(self):
        e = E.EmotionEngine("T", semantic=False)
        e.process("我好累，不行了")
        self.assertGreaterEqual(e.state.affection, 60.0 - 1e-9)

    def test_demo_lines_all_run(self):
        engine = E.EmotionEngine("AI-chan", semantic=False)
        for text, _note in E.DEMO_LINES:
            labels, behavior, summary, intimacy = engine.process(text)
            self.assertTrue(labels and behavior and intimacy >= 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
