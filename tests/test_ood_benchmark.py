#!/usr/bin/env python3
"""OOD 回归：150 句零泄露评测集 + 指标下限。

这是「评测」不是「调参」：语料在评测前写定，阈值与词表不因本文件失败而改
（改阈值必须另有独立留出集证据）。所以下限取得保守，只防回归、不追高分。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ood_benchmark as B  # noqa: E402

try:
    import numpy  # noqa: F401
    from fastembed import TextEmbedding  # noqa: F401
    HAS_FASTEMBED = True
except ImportError:
    HAS_FASTEMBED = False

CASES = B.load_cases()


class TestOodDataset(unittest.TestCase):
    """数据集本身的完整性（不依赖模型）。"""

    def test_exactly_164_cases(self):
        self.assertEqual(len(CASES), 164)

    def test_covers_eight_pragmatic_tags(self):
        tags = {c["tag"] for c in CASES}
        self.assertEqual(tags, {"positive", "negative", "compassion", "neutral",
                                "sarcasm", "self_deprecation", "tech", "play_negative"})
        for tag in tags:
            n = sum(1 for c in CASES if c["tag"] == tag)
            self.assertGreaterEqual(n, 10, f"{tag} 样本太少（{n}）")

    def test_expected_labels_are_valid(self):
        for c in CASES:
            self.assertIn(c["expected"], ("positive", "negative", "compassion", "neutral"))
            self.assertTrue(c["text"].strip())

    def test_zero_overlap_with_anchors(self):
        """P0-1 的核心断言：与 ANCHORS 不许有任何原句/子串重叠。"""
        self.assertEqual(B.anchor_overlaps(CASES), [])

    def test_zero_overlap_with_training_corpus(self):
        """V2 复审 P0-1 补漏：与线性头的合成训练语料也要零重叠（原句相同或互为子串都算）。

        旧断言只查了 ANCHORS。实际排查发现训练种子句里有 4 句与 OOD 原句完全相同、
        35 句是 OOD 句子的子串（见 train_linear_head.py 的改写记录）。
        """
        try:
            import train_linear_head  # noqa: F401
        except ImportError:
            self.skipTest("需要 numpy（训练脚本依赖）")
        self.assertEqual(B.training_overlaps(CASES), [])

    def test_no_duplicate_sentences(self):
        texts = [c["text"] for c in CASES]
        self.assertEqual(len(texts), len(set(texts)))


class TestOodMetrics(unittest.TestCase):
    """指标回归（依赖真实模型，缺依赖自动 skip）。"""

    @classmethod
    def setUpClass(cls):
        if not HAS_FASTEMBED:
            return
        import occ_engine_demo as E
        E.reset_semantic_layer()
        cls.layer = E.get_semantic_layer()
        cls.analyze = lambda text: E.analyze_polarity(text, semantic=cls.layer)
        cls.report = B.evaluate(cls.analyze, CASES)

    def setUp(self):
        if not HAS_FASTEMBED:
            self.skipTest("需要 fastembed + 本地 bge 模型")

    def test_overall_accuracy_floor(self):
        self.assertGreaterEqual(self.report["accuracy"], 0.75,
                                f"OOD 总体准确率跌到 {self.report['accuracy']:.3f}")

    def test_per_tag_floors(self):
        floors = {"compassion": 0.80, "negative": 0.90, "neutral": 0.90,
                  "tech": 0.85, "sarcasm": 0.50, "self_deprecation": 0.60,
                  "play_negative": 0.85}
        for tag, floor in floors.items():
            got = self.report["per_tag"][tag]["acc"]
            self.assertGreaterEqual(got, floor, f"{tag} 准确率 {got:.2f} < {floor}")

    def test_positive_recall_floor(self):
        """V2 复审：正向召回曾只有 0.62（含否定字的夸奖被判负）。下限 0.75。"""
        self.assertGreaterEqual(self.report["per_class"]["positive"]["recall"], 0.75)

    def test_never_rewards_neutral_with_positive(self):
        """中性句被当成正面夸奖是最伤的错（无端涨好感），必须很低。"""
        self.assertLessEqual(self.report["neutral_fp_rate"], 0.10)

    def test_latency_p99_under_50ms(self):
        self.assertLess(self.report["latency_ms"]["p99"], 50.0,
                        f"p99={self.report['latency_ms']['p99']:.1f}ms")


class TestBenchmarkGuards(unittest.TestCase):
    def test_benchmark_refuses_leaky_dataset(self):
        leaky = [{"text": "你让我很心寒", "expected": "negative", "tag": "negative"}]
        self.assertTrue(B.anchor_overlaps(leaky), "锚点原句必须被识别为泄露")

    def test_keyword_only_runs_and_has_signal(self):
        report = B.evaluate(lambda t: B.E.analyze_polarity(t, semantic=False), CASES)
        self.assertGreater(report["accuracy"], 0.35)
        self.assertLess(report["accuracy"], 0.75, "关键词层不该突然全能——那说明语义层没被真正测到")


if __name__ == "__main__":
    unittest.main(verbosity=2)
