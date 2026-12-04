#!/usr/bin/env python3
"""调情式负面（play-negative）守卫回归。

盲区背景：亲密对话里「吓哭了」「伤心了（并不存在眼泪）」「杂口琉璃～」这类
字面负面实为撒娇调情，按字面记账会虚扣心情（现场事故：一晚 -18）。
守卫：玩闹构式 → 极性归零；真实性标记 / 强攻击词 → 不按 play 处理（不误吞）。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import occ_engine_demo as E  # noqa: E402


def analyze(text):
    return E.analyze_polarity(text, semantic=False)


class TestPlayNegative(unittest.TestCase):
    def test_play_sentences_zero_polarity(self):
        """强化负面词 + 亲昵信号共存 → play，极性归零。"""
        for text in ("吓哭了喵", "哼，不理你了", "杂口琉璃～", "呜呜宝宝不理你了啦～",
                     "生气了喵，给你一拳（软的）", "主人才没有欺负琉璃，哼哼"):
            r = analyze(text)
            self.assertEqual(r.polarity, 0.0, f"「{text}」是撒娇调情，不许扣分")
            self.assertTrue(r.detail.get("play_negative"), f"「{text}」应标 play_negative")

    def test_paren_self_annotation_marks_play(self):
        """规则①：句含卖萌括号自标注 → 整句标 play（哪怕亲昵信号缺席）。"""
        for text in ("伤心了（并不存在眼泪）", "（无实证哭）你怎么可以这样对人家",
                     "吓哭了（假装的）"):
            r = analyze(text)
            self.assertEqual(r.polarity, 0.0, f"「{text}」括号已自标注玩闹")
            self.assertTrue(r.detail.get("play_negative"))

    def test_real_negative_not_swallowed(self):
        """规则③：与真实负面共存（真实性标记）时不误吞，照旧给负分。"""
        for text in ("吓哭了而且是真的", "你真的让我很失望，哼",
                     "这次不是装的，你真的答非所问"):
            r = analyze(text)
            self.assertLess(r.polarity, 0.0, f"「{text}」是真的负面，不许被守卫吞掉")
            self.assertFalse(r.detail.get("play_negative"))

    def test_strong_attack_words_escape_play(self):
        """强攻击词逃生门：调情句不会带这些词，带了就不是玩闹。"""
        for text in ("闭嘴，滚蛋，别烦我", "你就是个废物，哼"):
            r = analyze(text)
            self.assertLess(r.polarity, 0.0)
            self.assertFalse(r.detail.get("play_negative"))

    def test_mixed_sentence_prefers_real_negative(self):
        """混合句：括号自标注 + 真实负面词共存 → 按真负面处理，不归零。"""
        r = analyze("吓哭了（不开玩笑），这次你真的把我气到了")
        self.assertLess(r.polarity, 0.0, "混合句里真实性标记优先，不许整句归零")
        self.assertFalse(r.detail.get("play_negative"))

    def test_plain_negative_keeps_no_play_flag(self):
        """普通负面（无玩闹构式）不受守卫影响，不标 play。"""
        r = analyze("你让我很失望")
        self.assertLess(r.polarity, 0.0)
        self.assertFalse(r.detail.get("play_negative"))

    def test_play_neutral_sentences_unaffected(self):
        """中性闲聊/共情句不被 play 守卫误伤。"""
        r = analyze("我今天好累，压力好大")
        self.assertTrue(r.is_compassion, "共情句不许被 play 守卫拦下")
        r2 = analyze("帮我看看这个配置")
        self.assertFalse(r2.detail.get("play_negative"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
