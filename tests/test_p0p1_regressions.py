#!/usr/bin/env python3
"""评审 P0/P1 回归：锁外竞态、边界崩溃、共情吞极性、自贬/反讽、否定与单字误伤。

这些用例全部用假语义层，不依赖 fastembed —— 回归要在任何机器上都能跑。
"""

import os
import re
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import occ_engine_demo as E  # noqa: E402
from semantic_polarity import SemanticPolarity, build_vocabulary  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


class FakeHit:
    def __init__(self, label, polarity, similarity=0.9, entry=None):
        self.label = label
        self.polarity = polarity
        self.similarity = similarity
        self.entry = entry or f"fake-{label}"
        self.is_compassion = label == "compassion"


class FakeSemantic:
    state = "ready"

    def __init__(self, hit=None):
        self.hit = hit
        self.calls = []

    def score(self, text):
        self.calls.append(text)
        return self.hit


def scripted_semantic(threshold=0.5, margin=0.0):
    """四类各一条词条、向量固定在二维平面上，完全可控。"""
    import numpy as np
    vocab = {"positive": ["pos"], "negative": ["neg"], "compassion": ["comp"], "neutral": ["neu"]}
    sem = SemanticPolarity(vocab, threshold=threshold, margin=margin, model_cache_dir="/nonexistent")
    table = {"pos": [1.0, 0.0], "neg": [-1.0, 0.0], "comp": [0.0, 1.0], "neu": [0.0, -1.0]}
    sem._np = np
    sem._vectors = {c: sem._normalize(np.array([table[v[0]]])) for c, v in vocab.items()}

    class Query:
        def __init__(self):
            self.seen = []

        def query_embed(self, texts):
            self.seen.append(texts[0])
            parts = (texts[0].split(",") + ["0", "0"])[:2]
            try:
                vec = [float(x) for x in parts]
            except ValueError:
                vec = [1.0, 0.0]
            return [np.array(vec, dtype="float32")]

    sem._model = Query()
    sem._state = "ready"
    return sem


class TestLockRace(unittest.TestCase):
    """P0-2：score() 不许在锁外二次访问 self._vectors。"""

    def test_source_has_no_vectors_access_after_except(self):
        import inspect
        src = inspect.getsource(SemanticPolarity.score)
        lines = src.splitlines()
        tail_start = next(i for i, line in enumerate(lines) if "except Exception" in line)
        tail = "\n".join(lines[tail_start:])
        self.assertNotIn("_vectors", tail,
                         "score() 在 try/except 之后仍访问 _vectors → 并发 disable() 会 TypeError")

    def test_concurrent_disable_never_raises(self):
        """一边打分一边被降级/恢复：旧代码会在锁外下标 None，抛 TypeError。"""
        sem = scripted_semantic(0.5)
        backup = dict(sem._vectors)
        stop = threading.Event()
        errors = []

        def chaos():
            while not stop.is_set():
                with sem._lock:
                    sem._vectors = None
                    time.sleep(0.0005)
                    sem._vectors = dict(backup)

        def worker():
            for _ in range(40):
                try:
                    sem.score("1,0")
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)
                    return

        racer = threading.Thread(target=chaos)
        racer.start()
        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        stop.set()
        racer.join(timeout=2)
        self.assertEqual(errors, [], f"并发降级期间抛异常: {errors[:1]}")


class TestBoundaryRobustness(unittest.TestCase):
    """P1-4：空类、margin 笔误、全局环境污染、非法阈值。"""

    def test_empty_class_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            SemanticPolarity(build_vocabulary(include_anchors=False))
        self.assertIn("空类别", str(ctx.exception))

    def test_single_empty_class_raises(self):
        vocab = build_vocabulary()
        vocab["neutral"] = []
        with self.assertRaises(ValueError):
            SemanticPolarity(vocab)

    def test_score_with_emptied_vectors_is_none_not_crash(self):
        """构造后被外部清空某类向量：只剩一类可比 → 保守返回 None，不抛。"""
        sem = scripted_semantic(0.5)
        sem._vectors["negative"] = sem._vectors["negative"][:0]
        sem._vectors["compassion"] = sem._vectors["compassion"][:0]
        sem._vectors["neutral"] = sem._vectors["neutral"][:0]
        self.assertIsNone(sem.score("1,0"))

    def test_margin_kept_as_float(self):
        sem = SemanticPolarity(build_vocabulary(), margin="0.05")
        self.assertIsInstance(sem.margin, float)
        self.assertAlmostEqual(sem.margin, 0.05)

    def test_max_chars_coerced_to_int(self):
        self.assertEqual(SemanticPolarity(build_vocabulary(), max_chars="128").max_chars, 128)

    def test_load_does_not_force_hf_hub_offline(self):
        saved = os.environ.pop("HF_HUB_OFFLINE", None)
        try:
            sem = SemanticPolarity(build_vocabulary(), model="no-such/model-xyz",
                                   model_cache_dir="/nonexistent/occ-test")
            self.assertIsNone(sem.score("你让我很心寒"))
            self.assertIsNone(os.environ.get("HF_HUB_OFFLINE"),
                              "语义层不该再擅自设置全局 HF_HUB_OFFLINE")
        finally:
            if saved is not None:
                os.environ["HF_HUB_OFFLINE"] = saved

    def test_invalid_threshold_env_falls_back(self):
        saved = {k: os.environ.get(k) for k in ("OCC_SEMANTIC_THRESHOLD", "OCC_SEMANTIC_BACKEND")}
        os.environ["OCC_SEMANTIC_THRESHOLD"] = "not-a-number"
        os.environ["OCC_SEMANTIC_BACKEND"] = "anchors"
        try:
            E.reset_semantic_layer()
            layer = E.get_semantic_layer()
            self.assertIsNotNone(layer)
            self.assertAlmostEqual(layer.threshold, E.SEMANTIC_DEFAULT_THRESHOLD)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            E.reset_semantic_layer()

    def test_env_threshold_helper_never_raises(self):
        saved = os.environ.get("OCC_SEMANTIC_THRESHOLD")
        os.environ["OCC_SEMANTIC_THRESHOLD"] = "abc"
        try:
            self.assertEqual(E._env_threshold(), E.SEMANTIC_DEFAULT_THRESHOLD)
        finally:
            if saved is None:
                os.environ.pop("OCC_SEMANTIC_THRESHOLD", None)
            else:
                os.environ["OCC_SEMANTIC_THRESHOLD"] = saved


class TestCompassionAndRouting(unittest.TestCase):
    """P0-3 + 自贬/反讽路由。"""

    def test_compassion_zero_keyword_consults_semantic(self):
        fake = FakeSemantic(FakeHit("compassion", -0.8))
        r = E.analyze_polarity("我好累", semantic=fake)
        self.assertEqual(fake.calls, ["我好累"], "共情词零分时必须放行语义层，不能短路")
        self.assertEqual(r.layer, "semantic")
        self.assertTrue(r.is_compassion)
        self.assertLess(r.polarity, 0.0)

    def test_compassion_default_negative_without_semantic(self):
        r = E.analyze_polarity("压力好大", semantic=False)
        self.assertAlmostEqual(r.polarity, -0.5)
        self.assertTrue(r.is_compassion)
        self.assertEqual(r.layer, "keyword")

    def test_compassion_moves_va_but_not_affection(self):
        engine = E.EmotionEngine("T", semantic=False)
        aff0 = engine.state.affection
        engine.process("压力好大")
        self.assertEqual(engine.state.affection, aff0, "心疼不该扣好感")
        self.assertLess(engine.state.valence, engine.state.valence_baseline, "但 VA 要走负")

    def test_self_deprecation_keyword_negative_rewired(self):
        r = E.analyze_polarity("我真没用", semantic=False)
        self.assertLess(r.polarity, 0.0)
        self.assertTrue(r.is_compassion, "「我真没用」是自贬，不是攻击 AI")

    def test_self_deprecation_semantic_negative_rewired(self):
        fake = FakeSemantic(FakeHit("negative", -0.9))
        r = E.analyze_polarity("我真是太笨了，这点小事都能搞砸", semantic=fake)
        self.assertLess(r.polarity, 0.0)
        self.assertTrue(r.is_compassion, "语义层误判 negative 也要重路由到共情")

    def test_self_deprecation_does_not_cost_affection(self):
        engine = E.EmotionEngine("T", semantic=False)
        aff0 = engine.state.affection
        engine.process("我真没用")
        self.assertGreaterEqual(engine.state.affection, aff0 - 1e-9)

    def test_sarcasm_constructs_return_zero(self):
        for text in ("我可真是谢谢你了啊", "好一个贴心小助手", "谢谢您嘞", "算你狠"):
            with self.subTest(text=text):
                r = E.analyze_polarity(text, semantic=False)
                self.assertEqual(r.polarity, 0.0, f"反讽构式 {text} 不许给正分")
                self.assertTrue(r.detail.get("sarcasm_blocked"))

    def test_genuine_praise_not_blocked(self):
        r = E.analyze_polarity("你真棒，做得好！", semantic=False)
        self.assertGreater(r.polarity, 0.0)


class TestNegationAndWordBoundary(unittest.TestCase):
    """P1-5：伪否定白名单 + 高危单字守卫。"""

    def test_pseudo_negation_allows_positive(self):
        for text in ("没想到你这么靠谱", "不愧是你", "别客气，帮大忙了"):
            with self.subTest(text=text):
                fake = FakeSemantic(FakeHit("positive", 0.9))
                r = E.analyze_polarity(text, semantic=fake)
                self.assertGreater(r.polarity, 0.0, f"「{text}」是伪否定，不该被误杀")

    def test_real_negation_still_blocks_semantic_positive(self):
        fake = FakeSemantic(FakeHit("positive", 0.9))
        r = E.analyze_polarity("一点都称不上暖心", semantic=fake)
        self.assertEqual(r.polarity, 0.0)

    def test_single_char_false_positives(self):
        cases = {
            "这道题好困难": "困",          # 困 不是 困难
            "我买了个牛肉面": "牛",        # 牛 不是 牛肉面
            "滚动条卡住了": "滚",          # 滚 不是 滚动条
            "今晚月色真灿烂": "烂",        # 烂 不是 灿烂
            "积累了不少经验": "累",        # 累 不是 积累
        }
        for text, char in cases.items():
            with self.subTest(text=text):
                score, _detail = E.keyword_polarity(text)
                self.assertEqual(score, 0.0, f"「{char}」在「{text}」里不该误伤")

    def test_single_char_true_hits_preserved(self):
        self.assertLess(E.keyword_polarity("滚蛋")[0], 0.0)
        self.assertGreater(E.keyword_polarity("真牛")[0], 0.0)
        self.assertTrue(E._is_compassion_text("我好困"))

    def test_conditional_timeout_budget_is_short(self):
        """.P1-6 同步等待上限收到 300ms（在插件侧断言，这里守住 demo 侧没有回退）。"""
        src = (ROOT / "occ_engine_demo.py").read_text(encoding="utf-8")
        self.assertNotIn("timeout=3.0", src)


class TestSemanticSingleton(unittest.TestCase):
    def test_get_semantic_layer_is_thread_safe(self):
        try:
            import numpy  # noqa: F401
            from fastembed import TextEmbedding  # noqa: F401
        except ImportError:
            self.skipTest("需要 fastembed")
        E.reset_semantic_layer()
        results, errors = [], []

        def worker():
            try:
                results.append(E.get_semantic_layer())
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len({id(r) for r in results}), 1, "16 个线程必须拿到同一个单例")
        E.reset_semantic_layer()


if __name__ == "__main__":
    unittest.main(verbosity=2)
