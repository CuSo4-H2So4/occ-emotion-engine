"""occ_attribution — 情绪归属（OCC Desirability-for-Other）协议、静态兜底与安慰状态机。

v0.4.0 Phase 1（插件 v0.3.2）落地内容，设计定案见《情绪归属大修 · Neon 评审与 v0.4.0 执行方案》：

1. 归属枚举 ``target ∈ {self, other, world, mixed}``
   - self  指向琉璃受损/受赞 → 现行非对称奖惩
   - other 主人自身受苦/倾诉 → affection 严格 ±0，VA 进担忧区，置 needs_comfort
   - world 第三方/环境/技术故障 → affection 严格 ±0，VA 轻微同调
   - mixed 主人受苦 + 迁怒琉璃 → 半折轻罚，attachment 不降，置 needs_comfort
2. Tier-3 标记协议向后兼容：尾部追加可选第 5 段 ``[[occ|类别|强度|自信度|归属]]``；
   4 段按缺省表补齐（pos/neg→self、compassion→other、play/neutral→world），
   非法归属静默回退；play 守卫优先级高于归属。
3. 静态层四条硬拦截（宁可降级 world/neutral，绝不把骂 AI 判成 other 去尬安慰）。
4. ComfortState：带 TTL 的 needs_comfort（2 轮或 20 分钟先到为准）+ 安慰成功 1.2x 奖励
   （30 分钟冷却 + 每日上限）。

纯标准库、无状态外部依赖；插件与公开引擎仓库共用同一份文件（字节级同步）。
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("occ.attribution")

VALID_CATEGORIES = ("play", "neg", "pos", "compassion", "neutral")
VALID_TARGETS = ("self", "other", "world", "mixed")

# 4 段旧格式的缺省归属（v0.3.x → v0.4.0 兼容铁律 2）
DEFAULT_TARGET_BY_CAT = {
    "pos": "self",
    "neg": "self",
    "compassion": "other",
    "play": "world",
    "neutral": "world",
}

# 各归属的 VA 目标区（担忧区：V 略负、A 中低）
VA_BY_TARGET = {
    "other": (-0.18, 0.30),     # 担忧/心疼
    "mixed": (-0.28, 0.40),     # 担忧 + 轻委屈
}

# mixed 的轻罚系数
MIXED_PENALTY_FACTOR = 0.5


def resolve_target(category: str, raw_target: Optional[str]) -> str:
    """把标记第 5 段解析成合法归属。

    - play 守卫 > 归属：play 一律 world（不触发 needs_comfort 与担忧 VA）；
    - 第 5 段合法 → 采用；缺省/非法 → 按类别缺省表回退（非法记 WARNING，绝不抛异常）。
    """
    if category == "play":
        return "world"
    if raw_target is None:
        return DEFAULT_TARGET_BY_CAT.get(category, "world")
    target = str(raw_target).strip().lower()
    if target in VALID_TARGETS:
        return target
    logger.warning("occ.attribution: 非法归属 %r（类别 %s），回退缺省映射", raw_target, category)
    return DEFAULT_TARGET_BY_CAT.get(category, "world")


# ---------------------------------------------------------------------------
# 静态层兜底：四条硬拦截规则（Neon 方案 §2.3）
#
# 原则：宁可降级 world/neutral，绝不把骂 AI 判成 other 去尬安慰。
#   规则 1  AI 产出锚词最高优拦截：回答/回复/答非所问/听不懂/敷衍/乱说/又错/又忘/帮不上…
#          → 无论是否含「你」强制 self；同时命中自身困境词 → 升格 mixed。
#   规则 2  技术/环境词拦截：技术词 ≥2 或含第三方/环境词 → 强制 world。
#   规则 3  自身困境白名单准入：明确躯体/内耗词 + 第一人称 + 未触发规则 1/2 → other；
#          「你」仅在紧跟指控框架时升格 mixed（放行「你能陪陪我吗」）。
#   规则 4  其余置信不足 → world/neutral（不扣分、不置 needs_comfort）。
#
# 两处解释性细化（见 REPORT「与 Neon 方案的偏差」）：
#   a. 规则 1 与规则 2 撞车时（技术词 ≥2 且含 AI 锚词）：句中有「你」→ 规则 1（self），
#      无「你」的纯技术排障 → 规则 2（world）。
#   b. 环境词（老板/同事/甲方…）与困境白名单词同句（「被老板骂了好委屈」）：困境词是
#      对主人更安全的信号，判 other（ENV_WORDS_BLOCK_HARDSHIP=True 可切回字面规则）。
# ---------------------------------------------------------------------------

# 规则 1：指向 AI 产出的锚词
AI_OUTPUT_ANCHOR_RE = re.compile(
    r"回答|回复|答非所问|答错|听不懂|没听懂|敷衍|乱说|又错|又忘|帮不上|重说"
)
# 规则 3：「你」紧跟指控框架才升格 mixed
ACCUSATION_FRAME_RE = re.compile(
    r"你根本|你怎么又|你是不是(没|不|又)|你太|你是不是没|你把|你让我|你弄得|你害我|你就是"
)
# 规则 3：明确躯体/内耗词白名单（「累」带词边界守卫：积累/连累/拖累不算）
HARDSHIP_RE = re.compile(
    r"(?<!积)(?<!牵)(?<!拖)(?<!连)(?<!受)累|难过|委屈|压力|焦虑|头疼|撑不住|睡不着|心态炸"
    r"|难受|心累|疲惫|失眠|生病|发烧|崩溃了|emo"
)
FIRST_PERSON_RE = re.compile(r"我|自己|俺")
THIRD_PERSON_RE = re.compile(r"他|她|它|他们|她们|它们")
# 规则 2：技术词与第三方/环境词
TASK_WORDS = ["报错", "错误", "蓝屏", "卡死", "死机", "崩溃", "崩了", "坏了", "坏掉",
              "失败", "不稳定", "有问题", "出问题", "不生效", "打不开", "连不上",
              "重启", "固件", "驱动", "配置", "日志", "端口", "报错码",
              "bug", "error", "fail", "exception", "traceback", "又蓝", "又卡"]
TASK_NEUTRAL_HITS = 2
ENVIRONMENT_WORDS = ["老板", "同事", "甲方", "天气", "堵车", "快递", "下雨", "领导", "客户"]
ENV_WORDS_BLOCK_HARDSHIP = False   # False = 环境词与困境词同句时判 other（细化 b）


def task_hits(text: str) -> int:
    """技术词命中数（与插件 TASK_NEUTRAL_WORDS 同表）。"""
    t = (text or "").lower()
    return sum(1 for w in TASK_WORDS if w in t)


def is_tech_task(text: str) -> bool:
    """技术任务轮：技术词 ≥2（needs_comfort 的硬退出条件之一）。"""
    return task_hits(text) >= TASK_NEUTRAL_HITS


def has_hardship(text: str) -> bool:
    """句中是否有明确自身困境词 + 第一人称（或无其他人称主语的省略主语句）。"""
    t = text or ""
    if not HARDSHIP_RE.search(t):
        return False
    if FIRST_PERSON_RE.search(t):
        return True
    # 「今天好累」：省略主语。句中没有「你」也没有第三人称 → 默认在说自己
    return "你" not in t and not THIRD_PERSON_RE.search(t)


def static_attribution(text: str, polarity: float, *, play: bool = False,
                       compassion: bool = False, reproach: bool = False) -> Tuple[str, str]:
    """静态层归属兜底：返回 ``(target, category)``。

    入参都是调用方（极性层）已经算好的事实：
      polarity    静态层极性 -1~1（play 轮传 0）
      play        命中调情式负面守卫
      compassion  极性层认定「主人在表露自身困境」（共情词/自贬/语义层 compassion）
      reproach    极性层认定「共情词与对 AI 的真指责同句」（_ai_reproach_with_compassion）
    规则顺序：play > pos > 规则1 > 规则2 > 规则3 > 单技术词 > 负向默认 self > 规则4。
    """
    t = text or ""
    if play:
        return "world", "play"
    if polarity > 0:
        # 正向一律记在琉璃头上（pos→self）：Phase 1 不动正向召回，环境词不吞夸奖
        return "self", "pos"

    tech = task_hits(t)
    env = any(w in t for w in ENVIRONMENT_WORDS)
    hardship = has_hardship(t) or compassion
    neg_cat = "neg" if polarity < 0 else "neutral"

    # 规则 1：AI 产出锚词最高优（细化 a：技术词 ≥2 且无「你」的排障句让位给规则 2）
    if AI_OUTPUT_ANCHOR_RE.search(t) and ("你" in t or tech < TASK_NEUTRAL_HITS):
        # 升格 mixed 只认明确的自身疲惫/痛苦白名单词（宽泛共情词如「忙」不算）
        if has_hardship(t):
            return "mixed", ("neg" if polarity < 0 else "compassion")
        return "self", neg_cat

    # 规则 2：技术词 ≥2 或环境词 → world
    if tech >= TASK_NEUTRAL_HITS:
        return "world", neg_cat
    if env and (ENV_WORDS_BLOCK_HARDSHIP or not hardship):
        return "world", neg_cat

    # 规则 3：自身困境白名单准入
    if hardship:
        if ACCUSATION_FRAME_RE.search(t) or reproach:
            return "mixed", ("neg" if polarity < 0 else "compassion")
        return "other", "compassion"

    # 单个技术词且没有「你」→ 环境吐槽（「我电脑又蓝屏了，气死我了」）
    if tech >= 1 and "你" not in t:
        return "world", neg_cat

    # 负向且无任何困境证据 → 指向琉璃的现行逻辑
    if polarity < 0:
        return "self", "neg"

    # 规则 4：置信不足 → world/neutral（不扣分、不置 needs_comfort）
    return "world", "neutral"


# ---------------------------------------------------------------------------
# needs_comfort 状态机
# ---------------------------------------------------------------------------

class ComfortState:
    """带 TTL 的 needs_comfort 状态 + 安慰成功奖励的冷却/日上限记账。

    生命周期：
      激活   target ∈ {other, mixed} 且类别 ∈ {compassion, neg}（play 永不激活/消耗）
      TTL    2 轮 或 20 分钟，先到为准
      硬退出 主人切回技术任务（技术词 ≥2）或给出正向缓解（pos）→ 立即清零；
             pos 结算一次性 1.2x 安慰奖励（30 分钟 CD，每日上限 2 次）
    冒泡联动（由 bubble-nudge 的既有定时器读取，不另建计时器）：
      remind_open 在激活时置位、主人其后任何一轮发言/被提醒后关闭；
      bubble-nudge 仅在 remind_open 且未提醒且主人沉默 ≥20 分钟时关心冒泡，最多 1 次。
    """

    TTL_TURNS = 2
    TTL_SEC = 20 * 60.0
    REWARD_CD_SEC = 30 * 60.0
    REWARD_MULT = 1.2
    REWARD_DAILY_CAP = 2
    REMIND_WINDOW_SEC = 4 * 3600.0     # 激活后超过这个时长就不再追着关心

    __slots__ = ("ttl_turns", "expires_at", "reminded", "last_reward_at",
                 "reward_day", "reward_count", "activated_at", "remind_open")

    def __init__(self, ttl_turns: int = 0, expires_at: float = 0.0, reminded: bool = False,
                 last_reward_at: float = 0.0, reward_day: str = "", reward_count: int = 0,
                 activated_at: float = 0.0, remind_open: bool = False):
        self.ttl_turns = int(ttl_turns)
        self.expires_at = float(expires_at)
        self.reminded = bool(reminded)
        self.last_reward_at = float(last_reward_at)
        self.reward_day = str(reward_day)
        self.reward_count = int(reward_count)
        self.activated_at = float(activated_at)
        self.remind_open = bool(remind_open)

    # --- 持久化 ---
    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {}
        if self.ttl_turns:
            d["ttl_turns"] = self.ttl_turns
        if self.expires_at:
            d["expires_at"] = self.expires_at
        if self.reminded:
            d["reminded"] = True
        if self.remind_open:
            d["remind_open"] = True
        if self.activated_at:
            d["activated_at"] = self.activated_at
        if self.last_reward_at:
            d["last_reward_at"] = self.last_reward_at
        if self.reward_day:
            d["reward_day"] = self.reward_day
        if self.reward_count:
            d["reward_count"] = self.reward_count
        return d

    @classmethod
    def from_dict(cls, data: Any) -> "ComfortState":
        if not isinstance(data, dict):
            return cls()

        def _f(key: str) -> float:
            try:
                return float(data.get(key) or 0.0)
            except (TypeError, ValueError):
                return 0.0
        return cls(ttl_turns=int(_f("ttl_turns")), expires_at=_f("expires_at"),
                   reminded=bool(data.get("reminded")), last_reward_at=_f("last_reward_at"),
                   reward_day=str(data.get("reward_day") or ""), reward_count=int(_f("reward_count")),
                   activated_at=_f("activated_at"), remind_open=bool(data.get("remind_open")))

    # --- 状态 ---
    def is_active(self, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        return self.ttl_turns > 0 and now < self.expires_at

    def activate(self, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        self.ttl_turns = self.TTL_TURNS
        self.expires_at = now + self.TTL_SEC
        self.activated_at = now
        self.reminded = False
        self.remind_open = True

    def clear(self) -> None:
        self.ttl_turns = 0
        self.expires_at = 0.0
        self.reminded = False
        self.remind_open = False

    def remind_due(self, now: Optional[float] = None) -> bool:
        """是否允许发起一次关心冒泡（沉默时长由 bubble-nudge 判定）。"""
        now = time.time() if now is None else now
        return (self.remind_open and not self.reminded and self.activated_at > 0
                and now - self.activated_at <= self.REMIND_WINDOW_SEC)

    def mark_reminded(self) -> None:
        self.reminded = True
        self.remind_open = False

    # --- 回合推进 ---
    def reward_allowed(self, now: float) -> bool:
        if now - self.last_reward_at < self.REWARD_CD_SEC:
            return False
        day = time.strftime("%Y-%m-%d", time.localtime(now))
        if self.reward_day == day and self.reward_count >= self.REWARD_DAILY_CAP:
            return False
        return True

    def _grant_reward(self, now: float) -> None:
        day = time.strftime("%Y-%m-%d", time.localtime(now))
        if self.reward_day != day:
            self.reward_day = day
            self.reward_count = 0
        self.reward_count += 1
        self.last_reward_at = now

    def on_turn_end(self, category: str, target: str, is_tech: bool = False,
                    now: Optional[float] = None) -> float:
        """按本轮裁决推进状态机，返回本轮 pos 的奖励倍率（1.0 或 1.2）。

        调用约定：一轮对话结束时调用一次；非主人本人消息（冒泡唤醒）不要调用。
        """
        now = time.time() if now is None else now
        if category == "play":
            return 1.0        # play 守卫优先级最高：不激活也不消耗

        if target in ("other", "mixed") and category in ("compassion", "neg"):
            self.activate(now)
            return 1.0

        # 主人回来了（任何非倾诉轮）：关心冒泡不再需要
        self.remind_open = False

        if is_tech and target != "other" and category != "compassion":
            self.clear()      # 硬退出：切回技术任务立即清零
            return 1.0

        if not self.is_active(now):
            self.clear()
            return 1.0

        if category == "pos":
            self.clear()      # 正向缓解：结算一次性安慰奖励后退场
            if self.reward_allowed(now):
                self._grant_reward(now)
                return self.REWARD_MULT
            return 1.0

        # 普通回合自然衰减（2 轮或 20 分钟先到为准）
        self.ttl_turns = max(0, self.ttl_turns - 1)
        if self.ttl_turns == 0:
            self.expires_at = 0.0
        return 1.0
