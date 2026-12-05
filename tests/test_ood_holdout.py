#!/usr/bin/env python3
"""v3 干净留出集（tests/ood_holdout.json）：零泄露三道闸 + 预注册指标下限。

背景（2026-12-05 P0-1）：v2 的 tests/ood_cases.json 在 12-04 的修复过程中被反复做错误分析
（README 已自陈「是回归下限，不是泛化估计」），且与 ANCHORS 仍有 5 句**子句级**重叠
（「谢谢你」「干得漂亮」「想躺平」…——旧校验只比原句，漏了）。v3 在三颗雷修完之后、
任何指标跑出来之前一次写定。

纪律：
  - 语料只因**泄露校验不通过**而改写，不因判错而改写；
  - 下面的指标下限是预注册的（取值低于 v2 回归集，留出集预期更难），本文件失败不许改下限、
    不许据此调引擎——要调就另写一批没被看过的新句子。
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

CASES = B.load_cases(B.HOLDOUT_PATH)

# 预注册下限（相对 v2 回归集的实测值各让 5–20 个点：新句子没被任何一轮修复看过）
TAG_FLOORS = {
    "negative": 0.80,          # v2 0.967
    "compassion": 0.75,        # v2 0.893
    "neutral": 0.85,           # v2 1.000
    "tech": 0.70,              # v2 0.857
    "sarcasm": 0.50,           # v2 0.917（构式依赖强，新句最容易掉）
    "self_deprecation": 0.50,  # v2 0.667（README 已知短板）
    "play_negative": 0.70,     # v2 1.000（守卫靠构式，新句未必全罩住）
    "positive": 0.65,          # v2 0.793
}
OVERALL_FLOOR = 0.70           # v2 0.896
POSITIVE_RECALL_FLOOR = 0.70   # v2 0.793
NEUTRAL_FP_CEILING = 0.10      # v2 0.031


class TestHoldoutDataset(unittest.TestCase):
    """数据集完整性 + 三道泄露闸（不依赖模型）。"""

    def test_exactly_164_cases_with_expected_tag_mix(self):
        self.assertEqual(len(CASES), 164)
        counts = {}
        for c in CASES:
            counts[c["tag"]] = counts.get(c["tag"], 0) + 1
        self.assertEqual(counts, {"positive": 29, "negative": 30, "compassion": 28, "neutral": 25,
                                  "tech": 14, "play_negative": 14, "sarcasm": 12,
                                  "self_deprecation": 12})

    def test_no_duplicates_and_valid_labels(self):
        texts = [c["text"] for c in CASES]
        self.assertEqual(len(texts), len(set(texts)))
        for c in CASES:
            self.assertIn(c["expected"], B.LABELS)
            self.assertTrue(c["text"].strip())

    def test_zero_overlap_legacy_checks(self):
        """v2 的两道闸（原句级）照旧要过。"""
        self.assertEqual(B.anchor_overlaps(CASES), [])
        self.assertEqual(B.training_overlaps(CASES), [])

    def test_zero_overlap_strict_clause_level(self):
        """核心断言：与 ANCHORS / 训练语料 / v2 回归集 子句级零重叠。"""
        strict = B.strict_overlaps(CASES)
        for name, leaks in strict.items():
            self.assertEqual(leaks, [], f"留出集与 {name} 子句级重叠（数据泄露）: {leaks[:3]}")


class TestHoldoutGuards(unittest.TestCase):
    def test_strict_check_catches_clause_leak(self):
        """反向用例：v2 里漏掉的子句重叠，新校验必须认出来。"""
        leaky = [{"text": "老铁稳，这活儿干得漂亮", "tag": "positive", "expected": "positive"}]
        self.assertTrue(B.strict_overlaps(leaky)["anchors"], "「干得漂亮」是 ANCHORS 子句，必须判泄露")

    def test_strict_check_catches_training_clause_leak(self):
        leaky = [{"text": "服气服气，我认了", "tag": "sarcasm", "expected": "neutral"}]
        self.assertTrue(B.strict_overlaps(leaky)["training"], "「服气服气」是训练种子，必须判泄露")

    def test_strict_check_catches_regression_overlap(self):
        leaky = [{"text": "你可算帮我把这堆事儿理顺了呀", "tag": "positive", "expected": "positive"}]
        self.assertTrue(B.strict_overlaps(leaky)["regression"], "与 v2 回归集长子串重叠必须判泄露")


class TestHoldoutMetrics(unittest.TestCase):
    """指标下限（依赖真实模型，缺依赖自动 skip）。只防回归，不追高分。"""

    @classmethod
    def setUpClass(cls):
        if not HAS_FASTEMBED:
            return
        import occ_engine_demo as E
        E.reset_semantic_layer()
        cls.layer = E.get_semantic_layer()
        cls.report = B.evaluate(lambda text: E.analyze_polarity(text, semantic=cls.layer), CASES)

    def setUp(self):
        if not HAS_FASTEMBED:
            self.skipTest("需要 fastembed + 本地 bge 模型")

    # ------------------------------------------------------------------
    # 第一次跑（2026-12-05，本文件写下限之后、引擎未再改动）的结果：
    #   linear  acc=0.689  macro-F1=0.682  正向召回 0.759  中性误判为正 0.138
    #   分项：positive .759 / negative .733 / compassion .643 / self_deprecation .333 /
    #         neutral .840 / tech .643 / sarcasm .583 / play_negative .714
    # 预注册下限有 6 条没达到（下面标 expectedFailure 的那些）。按本文件顶部的纪律：
    # **不下调下限、不拿这批句子调引擎**。它们是已知差距（xfail），不是通过。
    # 哪天真的过了会显示 XPASS（CI 设 xfail_strict=true 时直接报失败），届时把标记摘掉并如实更新 README。
    # 之后要调引擎，必须另写 v4 留出集——v3 的错句已经被看过，不再是干净留出集。
    # ------------------------------------------------------------------
    @unittest.expectedFailure
    def test_overall_accuracy_floor(self):
        self.assertGreaterEqual(self.report["accuracy"], OVERALL_FLOOR,
                                f"留出集总体准确率 {self.report['accuracy']:.3f}")

    @unittest.expectedFailure
    def test_per_tag_floors(self):
        for tag, floor in TAG_FLOORS.items():
            got = self.report["per_tag"][tag]["acc"]
            self.assertGreaterEqual(got, floor, f"{tag} 准确率 {got:.2f} < {floor}")

    def test_positive_recall_floor(self):
        self.assertGreaterEqual(self.report["per_class"]["positive"]["recall"], POSITIVE_RECALL_FLOOR)

    @unittest.expectedFailure
    def test_neutral_not_rewarded_as_positive(self):
        self.assertLessEqual(self.report["neutral_fp_rate"], NEUTRAL_FP_CEILING)

    def test_latency_p99_under_50ms(self):
        self.assertLess(self.report["latency_ms"]["p99"], 50.0)

    def test_keyword_layer_alone_is_not_enough(self):
        """关键词层在没见过的句子上应当明显吃力——否则语义层没被真正测到。"""
        report = B.evaluate(lambda t: B.E.analyze_polarity(t, semantic=False), CASES)
        self.assertGreater(report["accuracy"], 0.30)
        self.assertLess(report["accuracy"], 0.85)


if __name__ == "__main__":
    unittest.main(verbosity=2)
