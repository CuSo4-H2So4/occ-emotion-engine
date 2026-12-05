#!/usr/bin/env python3
"""2026-12-05 三颗 P0 的回归（不依赖 fastembed）。

P0-2  锁外竞态：score() 里对共享可变状态的读取必须全部落在 self._lock 内（源码级 AST 断言
      + 并发 chaos 压测）。锚点层与线性头两个后端都查。
P0-3  共情吞极性：(a) 只有共情词的句子必须拿到负极性（旧 bug：「我好累」VA 纹丝不动）；
      (b) 共情词与对 AI 的指责同句时，共情豁免不许把负极性吞掉（「我好累，你还在敷衍我」）；
      (c) 纯倾诉（没有「你」/只有轻微纠正）照旧豁免，好感一分不扣。
P0-1  的数据集断言在 test_ood_holdout.py。
"""

import ast
import copy
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import occ_engine_demo as E  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


class FakeHit:
    def __init__(self, label, polarity, similarity=0.9):
        self.label = label
        self.polarity = polarity
        self.similarity = similarity
        self.is_compassion = label == "compassion"


class FakeSemantic:
    state = "ready"

    def __init__(self, hits):
        self.hits = hits

    def score(self, text):
        return self.hits.get(text)


# --------------------------------------------------------------------------- P0-2
SHARED = {"_vectors", "_W", "_b", "_classes", "_np", "_model", "_T", "_state"}


def _shared_reads_outside_lock(path: Path):
    """score() 里不在任何 `with self._lock:` 块内的共享状态读取 → [(行号, 属性), ...]。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "score":
            covered = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.With) and any(
                        isinstance(i.context_expr, ast.Attribute) and i.context_expr.attr == "_lock"
                        for i in sub.items):
                    covered.update(x.lineno for x in ast.walk(sub) if hasattr(x, "lineno"))
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in SHARED and sub.lineno not in covered:
                    out.append((sub.lineno, sub.attr))
    return sorted(out)


class TestP02LockScope(unittest.TestCase):
    """P0-2：两个后端的 score() 都不许在锁外读共享可变状态。"""

    def test_anchor_score_reads_shared_state_only_under_lock(self):
        self.assertEqual(_shared_reads_outside_lock(ROOT / "semantic_polarity.py"), [])

    def test_linear_score_reads_shared_state_only_under_lock(self):
        self.assertEqual(_shared_reads_outside_lock(ROOT / "linear_polarity.py"), [])


class TestP02Chaos(unittest.TestCase):
    """P0-2：一边打分一边（不持对象锁地）清空/恢复共享状态，不许抛异常也不许中断。"""

    def _run(self, make, victim_attrs):
        try:
            obj = make()
        except Exception as exc:  # noqa: BLE001 — 没装 numpy 就跳过
            self.skipTest(f"后端构造失败: {exc}")
        backup = {a: getattr(obj, a) for a in victim_attrs}
        stop = threading.Event()
        errors, results = [], []

        def chaos():
            while not stop.is_set():
                # 不持对象锁地改共享状态：专打「锁外读」的窗口
                for a in victim_attrs:
                    setattr(obj, a, None)
                time.sleep(0.0003)
                for a, v in backup.items():
                    setattr(obj, a, copy.copy(v))
                time.sleep(0.0003)

        def worker():
            for _ in range(60):
                try:
                    results.append(obj.score("1,0"))
                except Exception as exc:  # noqa: BLE001
                    errors.append(repr(exc))
                    return

        racer = threading.Thread(target=chaos)
        racer.start()
        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        stop.set()
        racer.join(timeout=2)
        self.assertEqual(errors, [], f"并发降级期间抛异常: {errors[:1]}")
        self.assertEqual(len(results), 360, "每次 score() 都必须返回（None 或命中），不能中断")

    def test_anchor_backend(self):
        from test_p0p1_regressions import scripted_semantic  # noqa: PLC0415
        self._run(lambda: scripted_semantic(0.5), ["_vectors"])

    def test_linear_backend(self):
        import numpy as numpy  # noqa: PLC0415
        from linear_polarity import LinearPolarity  # noqa: PLC0415

        class Enc:
            state = "ready"
            np = numpy
            dim = 2
            lock = threading.RLock()

            def ensure_ready(self):
                return True

            def embed_query(self, text):
                return np.array([1.0, 0.0], dtype=np.float32)

        def make():
            lin = LinearPolarity(encoder=Enc(), enabled=True)
            lin._state = "ready"
            lin.threshold = 0.5
            lin._np = numpy
            lin._W = numpy.array([[4.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=numpy.float32)
            lin._b = numpy.zeros(4, dtype=numpy.float32)
            lin._classes = ["positive", "negative", "compassion", "neutral"]
            return lin

        self._run(make, ["_W", "_b", "_classes"])


# --------------------------------------------------------------------------- P0-3
class TestP03CompassionPolarity(unittest.TestCase):
    def test_compassion_only_still_gets_negative_polarity(self):
        """(a) 旧 bug 的复现面：只有共情词时也必须给负极性。"""
        for text in ("我好累", "压力好大", "今天好累", "心里难受"):
            with self.subTest(text=text):
                r = E.analyze_polarity(text, semantic=False)
                self.assertLess(r.polarity, 0.0, "只有共情词也必须给负极性")
                self.assertTrue(r.is_compassion)

    def test_reproach_with_compassion_word_is_not_exempt(self):
        """(b) 同句有对 AI 的指责：负极性不许被共情词吞掉（词面判据）。"""
        cases = {
            "我好累，你还在敷衍我": "敷衍",
            "我难过死了，你就是个废物": "废物",
            "压力好大，你这回答真烂": "烂",
            "我好累，你真让我失望": "失望",
            "今天很倒霉，你真讨厌": "讨厌",
        }
        for text, why in cases.items():
            with self.subTest(text=text):
                r = E.analyze_polarity(text, semantic=False)
                self.assertLess(r.polarity, 0.0)
                self.assertFalse(r.is_compassion, f"同句有对 AI 的指责「{why}」，不许被共情词吞掉")
                self.assertTrue(r.detail.get("compassion_revoked"))

    def test_semantic_negative_revoke_when_keyword_sees_only_compassion(self):
        """(b) 「你把我弄哭了」：词面只剩共情词「哭」，靠语义层看出主语是「你」。"""
        text = "你把我弄哭了"
        self.assertTrue(E.analyze_polarity(text, semantic=False).is_compassion)
        r = E.analyze_polarity(text, semantic=FakeSemantic({text: FakeHit("negative", -0.8)}))
        self.assertFalse(r.is_compassion)
        self.assertLess(r.polarity, 0.0)

    def test_semantic_negative_hit_is_not_marked_compassion(self):
        """(b) 关键词零命中 + 句中共情词 + 语义层判 negative 且有「你」→ 是指责。"""
        text = "我心情低落，你太让人寒心了"
        r = E.analyze_polarity(text, semantic=FakeSemantic({text: FakeHit("negative", -0.7)}))
        self.assertFalse(r.is_compassion)
        self.assertLess(r.polarity, 0.0)

    def test_pure_venting_still_exempt(self):
        """(c) 修过头防护：纯倾诉 / 求安慰 / 轻微纠正照旧豁免。"""
        cases = [
            "我好累", "我真没用", "我好困", "我难过，都是我的错",
            "我今天难过，想让你陪陪我",           # 有「你」，但是求助不是指责
            "我好累，你是不是嫌我烦",             # 轻微纠正词（-0.24），不算指责
            "我被领导骂了，我好难过，你安慰安慰我",   # 不快在说领导：含「你」的子句没有指责词 → 豁免
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertTrue(E.analyze_polarity(text, semantic=False).is_compassion,
                                "纯倾诉必须照旧豁免（共情不罚）")

    def test_self_deprecation_unchanged(self):
        for text in ("我真是太笨了，这点小事都能搞砸", "我真是个废物，别理我了"):
            with self.subTest(text=text):
                r = E.analyze_polarity(text, semantic=False)
                self.assertTrue(r.is_compassion)
                self.assertLess(r.polarity, 0.0)

    def test_positive_with_compassion_word_untouched(self):
        r = E.analyze_polarity("我好累，谢谢你还陪着我", semantic=False)
        self.assertGreater(r.polarity, 0.0)


class TestP03AffectionBookkeeping(unittest.TestCase):
    """P0-3 落到记账：被吞掉的负极性必须真的扣好感；纯倾诉一分不扣。"""

    def _delta(self, text):
        engine = E.EmotionEngine(semantic=False)
        before = engine.state.affection
        engine.process(text)
        return engine.state.affection - before

    def test_reproach_costs_affection(self):
        for text in ("我好累，你还在敷衍我", "我难过死了，你就是个废物"):
            with self.subTest(text=text):
                self.assertLess(self._delta(text), -0.3)

    def test_venting_costs_nothing(self):
        for text in ("我好累", "我真没用", "我好累，你是不是嫌我烦"):
            with self.subTest(text=text):
                self.assertGreaterEqual(self._delta(text), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
