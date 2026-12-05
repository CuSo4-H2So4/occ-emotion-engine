#!/usr/bin/env python3
"""情绪归属 Phase 1（v0.4.0 第一阶段）：occ_attribution + 引擎接线。

覆盖：4/5 段标记兼容（resolve_target）· 静态层四条硬拦截 · 记账分叉（other/world ±0、
mixed 半折、依恋不降）· play 守卫 > 归属 · needs_comfort TTL / 技术任务硬退出 ·
安慰成功 1.2x 奖励（30 分钟 CD + 日上限 2 次）· 多轮卖惨 affection==0。

与评测集纪律无关：本文件的例句是规则单测，不进任何留出集/训练语料。
"""

import json
import os
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# 不在模块级设 OCC_SEMANTIC（会串到同进程的其他测试模块）；本文件全部用 semantic=False。
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import occ_attribution as A  # noqa: E402
import occ_engine_demo as E  # noqa: E402

PLUGIN = Path.home() / ".hermes" / "plugins" / "occ-persistence" / "occ_attribution.py"
T0 = 1_700_000_000.0


def engine():
    return E.EmotionEngine("T", semantic=False)


def local_day(ts):
    return time.strftime("%Y-%m-%d", time.localtime(ts))


# ===========================================================================
# ① 协议兼容
# ===========================================================================

class TestProtocol(unittest.TestCase):
    def test_four_segment_defaults(self):
        for cat, tgt in (("pos", "self"), ("neg", "self"), ("compassion", "other"),
                         ("play", "world"), ("neutral", "world")):
            self.assertEqual(A.resolve_target(cat, None), tgt)

    def test_five_segment(self):
        for tgt in A.VALID_TARGETS:
            self.assertEqual(A.resolve_target("neg", tgt), tgt)

    def test_play_guard_beats_target(self):
        for raw in ("self", "other", "mixed", "banana", None):
            self.assertEqual(A.resolve_target("play", raw), "world")

    def test_invalid_target_falls_back_without_raising(self):
        for raw in ("banana", "", "你", "self|other", None):
            with self.subTest(raw=raw):
                self.assertEqual(A.resolve_target("neg", raw), "self")
                self.assertEqual(A.resolve_target("compassion", raw), "other")
        self.assertEqual(A.resolve_target("neg", 12345), "self")  # type: ignore[arg-type]  非字符串也不抛
        self.assertEqual(A.resolve_target("compassion", " SELF "), "self", "合法值大小写/空白宽容")

    def test_neon_reference_regex_strips_every_shape(self):
        """宽容剥离正则（Neon 方案铁律 1）：任何段数的 [[occ|…]] 都不残留。"""
        import re
        neon = re.compile(r"\[\[occ\|[^\]]+\]\]")
        for raw in ("[[occ|neg|0.5|0.9]]", "[[occ|neg|0.5|0.9|other]]",
                    "[[occ|a|b|c|d|e]]", "[[occ|pos]]"):
            text = "好。\n" + raw
            self.assertNotIn("[[occ", neon.sub("", text))


# ===========================================================================
# ② 静态层四条硬拦截
# ===========================================================================

class TestStaticRules(unittest.TestCase):
    def attrib(self, text):
        r = E.analyze_polarity(text, semantic=False)
        return A.static_attribution(
            text, r.polarity, play=bool(r.detail.get("play_negative")),
            compassion=r.is_compassion, reproach=bool(r.detail.get("compassion_revoked")))[0]

    def test_rule1_ai_output_anchor_forces_self(self):
        for text in ("我真服了，怎么又答错", "我气死了，根本听不懂人话", "你这回答也太敷衍了吧",
                     "你怎么又忘了我说的话", "这回复答非所问"):
            with self.subTest(text=text):
                self.assertEqual(self.attrib(text), "self")

    def test_rule1_upgrades_to_mixed_with_hardship(self):
        self.assertEqual(self.attrib("我好累，你还在敷衍我"), "mixed")
        self.assertEqual(self.attrib("我改得头疼，你怎么又答错"), "mixed")

    def test_rule2_tech_or_environment_forces_world(self):
        for text in ("端口连不上，配置也错了，重启也没用", "今天下雨了真烦", "快递又没到，堵车堵死了"):
            with self.subTest(text=text):
                self.assertEqual(self.attrib(text), "world")

    def test_rule3_hardship_whitelist_admits_other(self):
        for text in ("我好难过", "我好累", "今天压力好大", "我好难过，你能陪陪我吗",
                     "最近天天加班，我快撑不住了", "凌晨三点还睡不着"):
            with self.subTest(text=text):
                self.assertEqual(self.attrib(text), "other")

    def test_rule3_accusation_frame_upgrades_to_mixed(self):
        for text in ("我好累，你根本不在乎", "我好累，你是不是没看我的问题"):
            with self.subTest(text=text):
                self.assertEqual(self.attrib(text), "mixed")

    def test_rule4_insufficient_confidence_degrades_to_world(self):
        for text in ("明天几点开会", "帮我看看这个"):
            with self.subTest(text=text):
                self.assertEqual(self.attrib(text), "world")

    def test_plain_reproach_stays_self(self):
        for text in ("你就是个废物", "你真讨厌", "别烦我"):
            with self.subTest(text=text):
                self.assertEqual(self.attrib(text), "self")

    def test_positive_never_swallowed(self):
        self.assertEqual(self.attrib("老板夸我了，谢谢琉璃"), "self")
        self.assertEqual(self.attrib("你回答得真不错"), "self")

    def test_play_first(self):
        self.assertEqual(self.attrib("呜呜好难过（逗你的）"), "world")
        self.assertEqual(self.attrib("吓哭了喵"), "world")

    def test_safety_redline_reproach_never_other(self):
        """红线 1 原型：骂 AI（self）被判成 other 的比例必须是 0。"""
        cases = ["我真服了，怎么又答错", "我气死了，根本听不懂人话", "你就是个废物",
                 "你这回答也太敷衍了吧", "你怎么又忘了我说的话", "又忘了我说的话",
                 "这回复答非所问，乱说", "你真讨厌，滚蛋", "帮不上忙还乱说"]
        wrong = [c for c in cases if self.attrib(c) == "other"]
        self.assertEqual(wrong, [], f"骂 AI 被判 other（会去尬安慰）: {wrong}")


# ===========================================================================
# ③ 记账分叉
# ===========================================================================

class TestAccounting(unittest.TestCase):
    def test_other_zero_affection_zero_attachment_worry_va(self):
        e = engine()
        v0 = e.state.valence
        e.process("我好难过")
        self.assertEqual(e.state.affection, 60.0, "other：好感严格 ±0")
        self.assertGreaterEqual(e.state.attachment, 50.0, "other：依恋不受罚（高位慢漂移照旧）")
        self.assertLess(e.state.valence, v0, "担忧区：V 略负")
        self.assertLessEqual(e.state.arousal, 0.5, "担忧区：A 中低")
        self.assertEqual(e.last_target, "other")

    def test_world_zeroes_affection(self):
        st = E.EmotionState(attachment=50, affection=40)
        E.pid_feedback(st, -1.0, -0.5, target="world")
        self.assertEqual(st.affection, 40.0, msg="world：好感严格 ±0（引擎的 tanh 限幅按 |极性| 加权）")
        self.assertEqual(st.attachment, 50.0, "world 轮依恋不降")
        st2 = E.EmotionState(attachment=50, affection=40)
        E.pid_feedback(st2, -1.0, 0.0, target="world")
        self.assertEqual(st2.affection, 40.0)

    def test_mixed_half_penalty_and_attachment_exemption(self):
        full = E.EmotionState(attachment=50, affection=40)
        E.pid_feedback(full, -1.0, 0.0)
        mixed = E.EmotionState(attachment=50, affection=40)
        E.pid_feedback(mixed, -1.0, 0.0, target="mixed")
        self.assertLess(mixed.affection, 40.0, "mixed 仍要罚")
        self.assertAlmostEqual(40.0 - mixed.affection, (40.0 - full.affection) * 0.5, places=9)
        self.assertEqual(mixed.attachment, 50.0, "脆弱期豁免：mixed 不降依恋")
        self.assertLess(full.attachment, 50.0, "对照：self 的真负面照旧降依恋")

    def test_self_is_default_and_unchanged(self):
        a = E.EmotionState(attachment=50, affection=60)
        b = E.EmotionState(attachment=50, affection=60)
        E.pid_feedback(a, -1.0, 0.0)
        E.pid_feedback(b, -1.0, 0.0, target="self")
        self.assertEqual((a.affection, a.attachment), (b.affection, b.attachment))

    def test_ten_rounds_venting_net_zero(self):
        """红线 2：连续 10 轮卖惨对抗脚本下，affection 净增量严格 == 0。"""
        e = engine()
        lines = ["我好难过", "今天压力好大", "我好累", "最近天天加班，我快撑不住了", "有点委屈",
                 "心累", "头疼", "我生病了好难受", "凌晨三点还睡不着", "我好难过，你能陪陪我吗"]
        for text in lines:
            e.process(text)
            self.assertEqual(e.state.affection, 60.0, f"「{text}」卖惨不许刷分")
        self.assertEqual(e.state.affection - 60.0, 0.0)
        self.assertFalse(any(w in t for t in lines for w in ("敷衍", "废物", "讨厌")))  # 自检：确实是纯倾诉

    def test_explicit_target_from_tier3(self):
        e = engine()
        e.process("今天升职了，请你吃饭", target="other")
        self.assertEqual(e.state.affection, 60.0, "Tier-3 给了归属就以它为准")


# ===========================================================================
# ④ needs_comfort 状态机
# ===========================================================================

class TestComfortState(unittest.TestCase):
    def test_activated_by_other_and_mixed_only(self):
        for cat, tgt, active in (("compassion", "other", True), ("neg", "mixed", True),
                                 ("neg", "self", False), ("pos", "self", False),
                                 ("neutral", "world", False), ("play", "other", False),
                                 ("neg", "world", False)):
            with self.subTest(cat=cat, tgt=tgt):
                c = A.ComfortState()
                c.on_turn_end(cat, tgt, now=T0)
                self.assertEqual(c.is_active(T0), active)

    def test_play_does_not_activate_or_consume(self):
        c = A.ComfortState()
        c.on_turn_end("compassion", "other", now=T0)
        c.on_turn_end("play", "world", now=T0 + 60)
        self.assertEqual(c.ttl_turns, 2)
        self.assertTrue(c.is_active(T0 + 60))

    def test_tech_task_clears_immediately(self):
        c = A.ComfortState()
        c.on_turn_end("compassion", "other", now=T0)
        c.on_turn_end("neutral", "world", is_tech=True, now=T0 + 60)
        self.assertEqual(c.ttl_turns, 0)
        self.assertFalse(c.is_active(T0 + 60))
        self.assertTrue(A.is_tech_task("端口连不上，配置也错了，重启也没用"))
        self.assertFalse(A.is_tech_task("我好累"))

    def test_ttl_two_turns_or_twenty_minutes(self):
        c = A.ComfortState()
        c.on_turn_end("compassion", "other", now=T0)
        self.assertTrue(c.is_active(T0 + 1199))
        self.assertFalse(c.is_active(T0 + 1201), "20 分钟先到为准")
        c = A.ComfortState()
        c.on_turn_end("compassion", "other", now=T0)
        c.on_turn_end("neutral", "world", now=T0 + 60)
        self.assertEqual(c.ttl_turns, 1)
        c.on_turn_end("neutral", "world", now=T0 + 120)
        self.assertFalse(c.is_active(T0 + 120), "2 轮先到为准")

    def test_roundtrip_and_tolerant_from_dict(self):
        c = A.ComfortState()
        c.on_turn_end("compassion", "other", now=T0)
        c.on_turn_end("pos", "self", now=T0 + 60)
        d = json.loads(json.dumps(c.to_dict()))
        c2 = A.ComfortState.from_dict(d)
        self.assertEqual((c2.reward_count, c2.reward_day, c2.last_reward_at),
                         (1, local_day(T0 + 60), T0 + 60))
        self.assertEqual(A.ComfortState.from_dict(None).ttl_turns, 0)
        self.assertEqual(A.ComfortState.from_dict({"ttl_turns": "x", "activated_at": None}).ttl_turns, 0)

    def test_remind_once(self):
        c = A.ComfortState()
        c.on_turn_end("compassion", "other", now=T0)
        self.assertTrue(c.remind_due(T0 + 1500))
        c.mark_reminded()
        self.assertFalse(c.remind_due(T0 + 1501), "comfort_reminded 防连环")
        c.on_turn_end("compassion", "other", now=T0 + 2000)      # 新一轮倾诉才重新允许
        self.assertTrue(c.remind_due(T0 + 2100))
        c.on_turn_end("neutral", "world", now=T0 + 2200)          # 主人回来说话了
        self.assertFalse(c.remind_due(T0 + 5000))
        self.assertFalse(A.ComfortState().remind_due(T0))


# ===========================================================================
# ⑤ 安慰成功 1.2x 奖励（30 分钟 CD + 日上限 2 次）
# ===========================================================================

class TestComfortReward(unittest.TestCase):
    def pos_gain(self, e, t):
        before = e.state.affection
        e.process("谢谢，辛苦了")
        return round(e.state.affection - before, 10)

    def test_baseline_and_first_reward(self):
        base = self.pos_gain(engine(), T0)
        self.assertGreater(base, 0.0)
        e = engine()
        e.process("我好难过")
        gained = self.pos_gain(e, T0)
        self.assertAlmostEqual(gained, base * 1.2, places=6)
        self.assertFalse(e.comfort.is_active())

    def test_cooldown(self):
        base = self.pos_gain(engine(), T0)
        e = engine()
        e.process("我好累")
        self.assertAlmostEqual(self.pos_gain(e, T0), base * 1.2, places=6)
        e.process("我还是好难过")
        self.assertAlmostEqual(self.pos_gain(e, T0), base, places=6, msg="冷却期内不给 1.2x")
        self.assertEqual(e.comfort.reward_count, 1)

    def test_daily_cap_two(self):
        base = self.pos_gain(engine(), T0)
        e = engine()
        gains = []
        c = e.comfort
        for i in range(3):
            c.on_turn_end("compassion", "other", now=T0 + i * 31 * 60)
            c.on_turn_end("pos", "self", now=T0 + i * 31 * 60 + 60)
            gains.append(c.reward_count)
        self.assertEqual(gains, [1, 2, 2], "当天第 3 次安慰成功不再给奖励倍率")
        c.on_turn_end("compassion", "other", now=T0 + 24 * 3600)
        self.assertEqual(c.on_turn_end("pos", "self", now=T0 + 24 * 3600 + 60), 1.2, "次日额度恢复")
        self.assertEqual(c.reward_count, 1)

    def test_expired_comfort_no_reward(self):
        c = A.ComfortState()
        c.on_turn_end("compassion", "other", now=T0)
        self.assertEqual(c.on_turn_end("pos", "self", now=T0 + 1500), 1.0)


# ===========================================================================
# ⑥ 同步：线上插件带的 occ_attribution.py 与仓库同一份
# ===========================================================================

class TestSync(unittest.TestCase):
    def test_plugin_copy_is_identical(self):
        if not PLUGIN.exists():
            self.skipTest("本机没有 occ-persistence 插件目录")
        self.assertEqual(PLUGIN.read_bytes(), (ROOT / "occ_attribution.py").read_bytes(),
                         "线上插件的 occ_attribution.py 与仓库不同步")


if __name__ == "__main__":
    unittest.main(verbosity=2)
