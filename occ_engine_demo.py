#!/usr/bin/env python3
"""
OCC Emotion Engine — 可运行示例（开源发布版）

OCC 认知情感模型 × 工程控制论 融合架构的 Python 实现。
纯标准库，无第三方依赖，直接运行即可体验。

用法：
    python3 occ_engine_demo.py              # 交互模式
    python3 occ_engine_demo.py --demo       # 自动演示脚本
    python3 occ_engine_demo.py --compare    # 关键词层 vs 双层判定对照表

极性判定是双层的（见 semantic_polarity.py）：
    ① 关键词快速通道（纯标准库，零依赖）
    ② 语义层：fastembed + BAAI/bge-small-zh-v1.5 本地向量（可选，装了才有；
       未安装/加载失败自动降级为纯关键词）。两个可热切换的后端：
         锚点最近邻 SemanticPolarity（OCC_SEMANTIC_BACKEND=anchors）
         线性分类头   LinearPolarity  （OCC_SEMANTIC_BACKEND=linear，auto 时有权重即默认）
       环境变量 OCC_SEMANTIC=0 关闭；OCC_SEMANTIC_THRESHOLD 覆盖阈值
       （锚点层是余弦相似度，线性头是 softmax 置信度，两者边界语义一致：恰好等于阈值不算命中）。

设计来源：
    - Ortony-Clore-Collins 认知情感模型（OCC, 1988）
    - 钱学森工程控制论（反馈控制/系统层次/稳态调节）
"""

import math
import os
import re
import sys
import threading
import time

# 语义层（第二层，可选）：fastembed 未安装时 import 失败 → 纯关键词兜底，零依赖照常运行
try:
    from semantic_polarity import (  # type: ignore
        DEFAULT_THRESHOLD as SEMANTIC_DEFAULT_THRESHOLD,
        SemanticPolarity,
        build_vocabulary,
    )
except ImportError:  # pragma: no cover - 取决于运行环境
    SEMANTIC_DEFAULT_THRESHOLD = 0.70
    SemanticPolarity = None
    build_vocabulary = None

# 情绪归属（v0.4.0 Phase 1，纯标准库）：target ∈ {self, other, world, mixed}、
# 静态层四条硬拦截、带 TTL 的 needs_comfort 状态机（见 occ_attribution.py）
try:
    from occ_attribution import (  # type: ignore
        MIXED_PENALTY_FACTOR,
        VA_BY_TARGET,
        ComfortState,
        is_tech_task,
        resolve_target,
        static_attribution,
    )
except ImportError:  # pragma: no cover - 单文件被拷走时退回无归属
    MIXED_PENALTY_FACTOR = 0.5
    VA_BY_TARGET = {}
    ComfortState = None
    is_tech_task = None
    resolve_target = None
    static_attribution = None


# ============================================================
# 1. 变量系统（单向依赖链：慢 → 快 → 即时）
# ============================================================

class EmotionState:
    """情感状态容器：Attachment（慢）→ Affection（快）→ Mood（即时）"""

    def __init__(self, attachment=50, affection=60):
        self.attachment = attachment      # 依恋度 0~100（慢变量，日级）
        self.affection = affection        # 好感度 -100~100（快变量，对话级）
        self.valence = -0.1 + (attachment / 100) * 0.3   # 效价 -1~1（初始=基线）
        self.arousal = 0.2                # 唤起度 0~1（即时）
        self.pending_events = []          # PendingEvent 时序队列
        self.last_u = 0.0                 # 上一回合反应强度（PID D 项用）

    # --- 基线 ---
    @property
    def valence_baseline(self):
        """效价自然基线：依恋越深，情绪底色越暖"""
        return -0.1 + (self.attachment / 100) * 0.3

    @property
    def arousal_baseline(self):
        return 0.2

    # --- 自适应阈值 ---
    @property
    def adaptive_threshold(self):
        """阈值随依恋度自适应：关系越深越容易触发正面情感"""
        return 0.3 * (1.5 - self.attachment / 100)

    # --- 衰减 ---
    def decay(self, dt_minutes=1.0):
        """情感指数衰减回基线（负面情感粘性更强）"""
        lam = 0.15 if self.valence >= 0 else 0.08   # 正 λ=0.15/min，负 λ=0.08/min
        mu = 0.20
        self.valence = self.valence_baseline + (self.valence - self.valence_baseline) * math.exp(-lam * dt_minutes)
        self.arousal = self.arousal_baseline + (self.arousal - self.arousal_baseline) * math.exp(-mu * dt_minutes)

    # --- VA 标签 ---
    def top_emotions(self, k=3):
        """按重叠评分 = 1/L2距离，取 top-k 情感标签（阈值 1.2 防中性误触发）"""
        scores = []
        for name, center in EMOTION_REGIONS.items():
            dist = math.sqrt((self.valence - center[0]) ** 2 + (self.arousal - center[1]) ** 2)
            score = 1.0 / dist if dist > 0 else 99.0
            if score >= 1.2:  # 距离 ≤ 0.83 才触发
                scores.append((name, score))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]

    # --- PendingEvent ---
    def add_pending(self, description, etype, intensity, expected_valence):
        """加入时序事件（Hope/Fear），支持跨回合情感追踪"""
        if len(self.pending_events) >= 5:  # 容量 ≤5
            self.pending_events.sort(key=lambda e: e["intensity"])
            self.pending_events.pop(0)
        self.pending_events.append({
            "description": description,
            "type": etype,
            "intensity": intensity,
            "expected_valence": expected_valence,
            "created_at": time.time(),
            "timeout": 3600.0,
        })

    def resolve_pending(self, actual_valence):
        """解析时序事件：符号相同→Satisfaction/FearsConfirmed；相反→Relief/Disappointment"""
        results = []
        now = time.time()
        remaining = []
        for e in self.pending_events:
            if now - e["created_at"] > e["timeout"]:
                results.append(("超时", e))
                continue
            same_sign = (actual_valence >= 0) == (e["expected_valence"] >= 0)
            if e["type"] == "hope":
                results.append(("Satisfaction" if same_sign else "Disappointment", e))
            else:
                results.append(("FearsConfirmed" if same_sign else "Relief", e))
        self.pending_events = remaining
        return results


# ============================================================
# 2. VA 区域表（情感空间）
# ============================================================

EMOTION_REGIONS = {
    "平静":             (0.05, 0.15),
    "Joy":               (0.45, 0.30),
    "Distress":          (-0.45, 0.20),
    "Admiration":        (0.40, 0.20),
    "Reproach":          (-0.30, 0.35),
    "Gratitude":         (0.55, 0.45),
    "Anger":             (-0.65, 0.45),
    "Relief":            (0.45, -0.10),
    "Disappointment":    (-0.40, 0.00),
    "Remorse":           (-0.55, 0.30),
    "Pride":             (0.30, 0.15),
    "Shame":             (-0.35, 0.20),
    "Satisfaction":      (0.50, 0.05),
    "FearsConfirmed":    (-0.60, 0.40),
    "Hope":              (0.20, 0.40),
    "Fear":              (-0.20, 0.50),
    "Love":              (0.35, 0.20),
}

# 行为映射表（模板——角色可换自己的动作库）
BEHAVIOR_LOW = {
    "平静": "神色平静", "Joy": "嘴角微扬", "Distress": "垂眼", "Admiration": "专注注视",
    "Reproach": "嘴角下撇", "Hope": "歪头、眼睛亮一下", "Fear": "略显不安",
    "Pride": "挺胸", "Shame": "目光躲闪", "Love": "温柔注视",
    "Gratitude": "微笑靠近", "Anger": "鼓脸、抱臂", "Relief": "松一口气",
    "Disappointment": "耳朵耷拉", "Remorse": "低头",
}
BEHAVIOR_HIGH = {
    "平静": "平静如常", "Joy": "笑容绽放、眼睛弯成月牙", "Distress": "缩成一团、眼眶湿润",
    "Admiration": "星星眼、身体前倾", "Reproach": "鼓脸、扭头",
    "Hope": "身体前倾、眼睛发亮", "Fear": "贴紧、眼神闪躲",
    "Pride": "昂首挺胸", "Shame": "把脸埋进手里",
    "Love": "整个人挂上去", "Gratitude": "眼眶微红、用力点头",
    "Anger": "跺脚、转身", "Relief": "整个人软下来",
    "Disappointment": "默默缩到角落", "Remorse": "小声抽噎、伸手想碰又缩回",
}


# ============================================================
# 3. 三层评价器（OCC）
# ============================================================

def appraise_event(state, desirability):
    """事件评价：关乎目标——合意性（Desirability）"""
    thr = state.adaptive_threshold
    if desirability >= thr:
        return ("Joy", 0.45, 0.30)          # V+, A+
    elif desirability <= -thr:
        return ("Distress", -0.45, 0.20)    # V-, A+
    return None


def appraise_action(state, praiseworthiness, actor="other"):
    """行动评价：关乎标准——可称赞性（Praiseworthiness）"""
    thr = state.adaptive_threshold
    if actor == "core":  # 核心关系对象加权
        praiseworthiness *= 2.0
    if praiseworthiness >= thr:
        return ("Admiration", 0.40, 0.20)
    elif praiseworthiness <= -thr:
        return ("Reproach", -0.30, 0.35)
    return None


def appraise_object(state, appealingness, is_core=False):
    """对象评价：关乎品味——吸引力（Appealingness）"""
    if is_core:
        appealingness = max(appealingness, 0.4)  # 核心对象保护下限
    thr = state.adaptive_threshold
    if appealingness >= thr:
        return ("Love", 0.35, 0.20)
    elif appealingness <= -thr:
        return ("Dislike", -0.25, 0.15)
    return None


# ============================================================
# 4. PID 反馈控制器（非对称：有升必须有降）
# ============================================================

# 单轮好感变化上限
_AFFECTION_MAX_DELTA = 2.0
# PID 增益
_KP, _KI, _KD = 3.0, 0.3, 5.0
# 负向放大系数（非对称反馈：凶一次比夸一次掉得多）
_NEG_AMP = 1.5
# 负向惩罚的 tanh 增益。越大，曲线越陡、越早逼近上限
_NEG_TANH_GAIN = 0.5
# 负向「满量程」= 极性 −1.0（首次，last_u=0）且落 Distress 档时的 magnitude：
#   1.5 × (Kp·1.0·0.4 + Kd·1.0·0.02) + |−0.45×1.5|×0.8×1.0 = 1.5 × 1.30 + 0.54 = 2.49
_NEG_FULL_SCALE = 2.49


def negative_penalty(polarity, d_term, valence_effect):
    """负向输入 → 单轮好感扣分幅度（0 ~ 2.0），tanh 软限幅。

    旧实现：线性 delta ×1.5 后硬 clamp 到 ±2.0。Distress 档的 VA 效应是常数（−0.54），
    不随强弱变化，于是 −0.60 就已经 1.98、直接撞墙 2.0，与重度恶语（−1.00）扣得一样重。
    新实现：
        magnitude = 1.5 × (P 项 + D 项) + |VA 效应| × |极性|     ← VA 效应按强弱加权，梯度不被压平
        扣分     = 2.0 × tanh(gain × magnitude / 满量程) / tanh(gain)
    归一化后 −1.0（首次）恰好扣满 −2.00，且任何输入都不超过上限。单轮实测：
        极性 −0.30 → −0.64    −0.60 → −1.26    −0.67（语义层）→ −1.40    −1.00 → −2.00
    """
    p_and_d = _KP * abs(polarity) * 0.4 + _KD * abs(d_term) * 0.02
    magnitude = _NEG_AMP * p_and_d + abs(valence_effect) * abs(polarity)
    ratio = min(1.0, magnitude / _NEG_FULL_SCALE)
    return _AFFECTION_MAX_DELTA * math.tanh(_NEG_TANH_GAIN * ratio) / math.tanh(_NEG_TANH_GAIN)


def pid_feedback(state, polarity, valence_effect, compassion=False, target="self"):
    """PID 简化式 + 非对称反馈（负向放大 ×1.5，tanh 软限幅到 −2.0）

    情绪归属 ``target``（v0.4.0 Phase 1，Neon 方案 §2.1 记账表）：
      self   指向琉璃受损/受赞 → 现行非对称奖惩（默认值，行为与旧版完全一致）
      other  主人自身受苦/倾诉 → 好感严格 ±0、依恋不动
      world  第三方/环境/技术故障 → 用户极性项 ±0（引擎自身情感标签项照旧）
      mixed  主人受苦 + 迁怒琉璃 → 负向半折、依恋不降（脆弱期豁免）
    """
    Kp, Ki, Kd = _KP, _KI, _KD
    u = polarity
    if target in ("other", "world"):
        u = 0.0                      # 负面不落在琉璃头上：用户极性项不进 PID
    # 积分项（演示简化：本回合不累积历史，实际场景可累计长期偏差）
    integral = 0.0
    d_term = u - state.last_u
    # 共情不罚：主人表露自身困境（难过/累了/压力大）时，引擎的负面情感
    # 是对主人的关心，不伤好感度；只有"对主人的反感"（生气/不满/厌恶）才扣。
    if compassion and valence_effect < 0:
        valence_effect = 0.0
    if target == "other":
        valence_effect = 0.0         # other：严格 ±0（堵「卖惨刷分」）
    delta = Kp * u * 0.4 + Ki * integral + Kd * d_term * 0.02 + valence_effect
    # 非对称：负向放大 1.5 倍 + tanh 软限幅（见 negative_penalty）
    if delta < 0:
        delta = -negative_penalty(u, d_term, valence_effect)
        if target == "mixed":
            delta *= MIXED_PENALTY_FACTOR     # 半折轻罚
    delta = max(-_AFFECTION_MAX_DELTA, min(_AFFECTION_MAX_DELTA, delta))
    if target == "other":
        delta = 0.0
    state.last_u = u
    state.affection = max(-100, min(100, state.affection + delta))
    # 依恋度双向漂移（慢变量）
    #   ↑ 好感度持续高位 → 缓慢上升
    #   ↓ 只在「真实负向」(u < -0.2 且不是共情场景) 且好感度低位时才下降，幅度减半
    #   中性/任务轮：依恋完全不动——依恋是日级关系基底，不该被每轮低好感抽血
    real_negative = u < -0.2 and not compassion and target == "self"
    if state.affection > 55:
        state.attachment = min(100, state.attachment + 0.05)
    elif state.affection < 45 and real_negative:
        state.attachment = max(0, state.attachment - 0.025)


# ============================================================
# 5. 行为仲裁器
# ============================================================

def arbitrate(state):
    """多情感冲突解决：强度排序 + 行为合成"""
    top = state.top_emotions(3)
    if not top:
        return "平静", "无特殊情感输出", 0.0
    strongest_name, strongest_score = top[0]
    # 强度分档
    if strongest_score > 0.6:
        behavior = BEHAVIOR_HIGH.get(strongest_name, strongest_name)
        intensity = "high"
    else:
        behavior = BEHAVIOR_LOW.get(strongest_name, strongest_name)
        intensity = "low"
    # 亲密度
    intimacy = 0.3 + 0.5 * abs(state.valence) + 0.2 * (state.attachment / 100)
    # 复合标签
    labels = "+".join(n for n, s in top)
    return labels, behavior, intimacy


# ============================================================
# 6. 极性分析（简易中文情感词表 + 否定处理）
# ============================================================

POSITIVE_PHRASES = ["真好", "太好了", "好棒", "好喜欢", "真棒", "厉害", "爱你", "想你",
                    "谢谢", "辛苦了", "乖", "可爱", "聪明", "漂亮", "帅", "谢谢您", "好厉害",
                    "不错", "真不错",
                    # 本体同步：口语正向表达（来自真实对话）
                    "贴心", "抱抱", "亲亲", "摸摸", "开心", "高兴", "宝贝", "宝宝", "宠",
                    "干得好", "可以啊", "靠谱", "给力", "牛", "成了", "成功", "搞定",
                    "好使", "好用", "有戏", "太对了", "多谢",
                    # V2 复审（正向召回）：含否定字的夸奖、叹服、托付类口语
                    "多亏",          # 多亏了你 / 多亏有你
                    "真有一套",      # 服了你了，真有一套
                    "我放心"]        # 你办事我放心（「别人我都不放心」不连续匹配，不受影响）
NEGATIVE_PHRASES = ["不好", "不对", "不行", "废物", "闭嘴", "滚蛋", "讨厌", "恨你",
                    "气死", "烦死", "别烦", "别吵", "不想理", "丢人", "不喜欢", "不理你", "滚",
                    # 本体同步：真实对话里的不满表达
                    "失望", "批评", "骂", "冷漠", "冷淡", "敷衍", "没用", "垃圾",
                    "嫌弃", "恶心", "丢脸", "烂", "有病", "讨厌你", "不像你", "变味",
                    "答非所问", "没听懂", "重说", "不靠谱", "又错", "又忘", "气人",
                    "不好用", "不如原来", "退步", "越来越差", "差劲",
                    # 主人的困境词本身是负极性（VA 走负 → 关心），但走共情不罚
                    "难过", "伤心", "难受", "委屈", "疲惫"]
# 2026-08-26 修复：亲昵/宠溺骂词（笨蛋/白痴/蠢货等）已移出负面表——
# 亲密关系中这类词多是甜蜜打闹，不是真凶；原表把它们判成负面，
# 会让好感度在熟悉的打闹里越聊越冷（现场修复：主人说"越聊越冷淡"）。
NEGATION_WORDS = ["不", "没", "别", "不许", "不要", "懒得", "不想"]
# 轻微不满（纠正/提醒）单独计权 0.4：不该和"废物"同档打满
MILD_NEGATIVE_WORDS = ["不是这样", "不该这样", "没做到", "我说了", "你经常", "还没好吗",
                       "咋不", "你是不是", "又来了"]
# 共情场景：主人表露自身困境 → 引擎的负面情感是对主人的关心，不伤好感度（共情不罚）。
# 与之相对的"对主人的反感"（生气/不满/厌恶）仍会扣好感度，保持"真凶就掉"的非对称。
COMPASSION_KEYWORDS = ["难过", "伤心", "累", "辛苦", "太忙", "忙不过来", "压力", "倒霉", "难受", "糟糕",
                       "头疼", "委屈", "疲惫", "心累", "哭", "困", "饿", "烦心事"]
# 任务语境中和表：技术故障语境下负面词指向"机器/代码"而不是"AI 这个人"，
# 命中 2 个以上技术词 → 视为中性任务轮，负面清零、正面减半。
TASK_NEUTRAL_WORDS = ["报错", "错误", "蓝屏", "卡死", "死机", "崩溃", "崩了", "坏了", "坏掉",
                      "失败", "不稳定", "有问题", "出问题", "不生效", "打不开", "连不上",
                      "重启", "固件", "驱动", "配置", "日志", "端口", "报错码",
                      "bug", "error", "fail", "exception", "traceback", "又蓝", "又卡"]
_TASK_NEUTRAL_HITS = 2          # 中和阈值：技术词密度 ≥2 才中和
_NEGATIVE_WEIGHT = 1.2          # 负向计权：同等条件下负面比正面重（非对称反馈的第一道）
_MILD_NEGATIVE_WEIGHT = 0.4

# 伪否定白名单：这些「否定词」只是构式的一部分，不表达否定语义。
# 不剔除会把「不愧是你」「没想到你这么靠谱」「别客气，帮大忙了」误杀成 0。
PSEUDO_NEGATIONS = ("不愧", "没想到", "别客气", "不用谢", "不得不说", "不错", "真不错", "没得说")

# 自贬模式：第一人称 + 负面自我评价，且句中没有指向 AI 的「你」→ 路由到 compassion
# （VA 走负、好感不罚）。否则「我真没用」会被「没用」判成对 AI 的攻击。
SELF_DEPRECATION_RE = re.compile(
    r"(我|自己)(真是|是真的|真的|真|好|太|就是|就是个|简直|感觉自己|觉得自己).{0,4}"
    r"(没用|废物|垃圾|笨|蠢|差劲|不行|糟糕|丢人|搞砸|失败|一无是处)"
)

# 高危中文反讽构式（阻止关键词层/语义层把反讽判成正向）
SARCASM_RE = re.compile(
    r"(可真是.{0,4}(谢谢|厉害|行|棒|聪明|贴心)|好一个.{1,6}|谢谢您嘞|算你狠|真是太.{1,4}了[吧啊呢]"
    # V2 复审：明褒实贬的固定构式（「厉害」/「辛苦了」/「感谢」被这些后件反转为挖苦）
    r"|越帮越忙|添乱|这都能(搞|弄|整)?错|整不会了|你开心就好|感谢(到|得)想(打人|骂人)|辛苦你了呢)"
)

# ---------------------------------------------------------------------------
# 调情式负面守卫（play-negative）——2026-12-04
#
# 盲区：亲密对话里「吓哭了」「伤心了」「杂口琉璃～」「哼不理你了」这类字面负面
# 实为撒娇调情，按字面记账会虚扣心情（现场事故：一晚 -18）。识别两类构式：
#   ① 卖萌括号自标注：句含「（并不存在的眼泪）/（假装生气）/（无实证哭）」类
#      自我拆台的括号 → 整句标 play；
#   ② 强化负面词与亲昵信号共存：「吓哭/伤心/呜呜/哼/生气了/不理你了/杂口」
#      与 喵、~、呶呶嘴、宝宝、主人称呼、表情码 同句 → play。
# 逃生门（不误吞真负面）：句含真实性标记（「真的」「来真的」「不是装的」…）
# 或强攻击词（「废物」「滚」「失望」…）时不按 play 处理，照旧扣分。
PLAY_META_RE = re.compile(
    r"[（(][^（）()]{0,14}"
    r"(并不存在|并不|假装|无实证|瞎哭|装哭|装的|装的啦|演的|演戏|逗你|开玩笑|才没有|才不是|假的)"
    r"[^（）()]{0,14}[）)]"
)
PLAY_NEGATIVE_RE = re.compile(r"吓哭|伤心|呜呜|哼|生气了|生气气|不理你|不理你了|杂口|讨厌你|怪你|揍你")
PLAY_AFFECTION_RE = re.compile(
    r"喵|~|～|呶呶|宝宝|主人|璃璃|亲亲|抱抱|贴贴|蹭蹭|捏捏|坏蛋|哼唧|哼(?![歌唱])"
    r"|[\U0001F300-\U0001FAFF\u2600-\u27BF]"       # emoji 表情码
)
# 真实性标记：出现即不按 play 处理（「吓哭了而且是真的」要照旧扣分）
PLAY_REAL_MARKER_RE = re.compile(
    r"真的|是真的|真吓|不是装|不是逗|不开玩笑|正经的|认真的|说真的|来真的|这次是真"
)
# 强攻击词逃生门：调情句不会带这些词，带了就不是玩闹
PLAY_ESCAPE_NEGATIVE_RE = re.compile(
    r"废物|垃圾|闭嘴|滚蛋|滚开|失望|骂我|有病|差劲|没救|烦死|恶心|心寒|糊弄|讨厌"
)


def _is_play_negative(text: str) -> bool:
    """调情式负面判定（见上方构式说明）。True → 整句按玩闹处理，极性归零。"""
    t = text or ""
    if PLAY_REAL_MARKER_RE.search(t) or PLAY_ESCAPE_NEGATIVE_RE.search(t):
        return False          # 真实负面共存时不误吞
    if PLAY_META_RE.search(t):
        return True           # ① 卖萌括号自标注 → 整句 play
    return bool(PLAY_NEGATIVE_RE.search(t) and PLAY_AFFECTION_RE.search(t))

# 高危单字的上下文守卫（等效「词边界」）
#   单字直接 `in` 匹配会误伤：「困难/困扰/贫困」→ 共情、「滚动条」→ 负面、
#   「牛肉面/牛油果/牛腩」→ 正面、「灿烂」→ 负面、「积累/累计/连累/拖累」→ 共情、
#   「哭笑不得」→ 共情、「元帅/统帅」→ 正面、「乖张」→ 正面。
# 其余词条仍走字面匹配（逐字复查过：中文没有空格，正则 \b 在这里不可靠）。
_PHRASE_GUARDS = {
    "牛": r"牛(?!肉|油|奶|排|仔|皮|逼|蛙|柳|腩|筋|骨|杂)",
    "乖": r"乖(?!张)",
    "宠": r"宠(?!物)",
    "帅": r"(?<![统元])帅",
    "滚": r"滚(?!动|筒|珠|轴|轮|屏|雪球)",
    "烂": r"(?<!灿)烂",
    "累": r"(?<!积)(?<!牵)(?<!拖)(?<!连)(?<!受)累",
    "困": r"(?<!贫)(?<!围)困(?!难|扰|惑|住|乏)",
    "哭": r"哭(?!笑不得|丧)",
}


# 否定词的作用域（否定「负面词」）：「这次总算没让我失望」是夸奖，不是批评。
#   仅当 否定词 与 负面词 之间只有连接成分（让/叫/使/人称/有点…）时才翻转：
#     没让我失望 ✓   没有让人失望 ✓   并不失望 ✓
#     你让我很失望 ✗（否定词不在作用域内）  并不好 ✗（「不好」自身以否定词开头）
#   「别」不计入：「别让我失望」是警告、「别丢人」是嗔怪，都不是夸奖。
_NEGATION_SCOPE_LINKERS = "让叫使令人我你他她它感觉得有到点太再也会"
_NEGATED_BY = ("不", "没")


def _is_negated_negative(text: str, start: int, phrase: str) -> bool:
    """负面词 phrase 在 text[start:] 处是否被前面的否定词否定（见上方作用域规则）。"""
    if phrase[0] in "不没别":
        return False
    window = text[max(0, start - 4):start]
    i = len(window)
    while i > 0 and window[i - 1] in _NEGATION_SCOPE_LINKERS:
        i -= 1
    return i > 0 and window[i - 1] in _NEGATED_BY


def _compile_phrase_table(phrases):
    """把词表编译成 (原文, 正则)；高危单字带上下文守卫，其余按字面转义。"""
    return [(p, re.compile(_PHRASE_GUARDS.get(p) or re.escape(p))) for p in phrases]


_POSITIVE_PATTERNS = _compile_phrase_table(POSITIVE_PHRASES)
_NEGATIVE_PATTERNS = _compile_phrase_table(NEGATIVE_PHRASES)
_COMPASSION_PATTERNS = _compile_phrase_table(COMPASSION_KEYWORDS)


def keyword_polarity(text):
    """第一层——关键词快速通道。返回 (极性分 -1~1, 诊断 dict)。

    诊断 dict: pos/neg 原始计数、task_hits 技术词命中数、neutralized 是否被任务语境中和。
    """
    t = (text or "").lower()
    pos = 0.0
    neg = 0.0
    for p, pattern in _POSITIVE_PATTERNS:
        m = pattern.search(t)
        if m is None:
            continue
        # 检查前面是否有否定词（"不错"是正面词，不受"不"否定影响）
        prefix = t[max(0, m.start() - 2):m.start()]
        # 否定词只作用于"好/棒/喜欢/想/理"等可被否定的词
        if any(n in prefix for n in NEGATION_WORDS) and p not in ("不错", "真不错"):
            neg += 1                      # "不想你" = 负面，不是「负数的正面」
        else:
            pos += 1
    for phrase, pattern in _NEGATIVE_PATTERNS:
        m = pattern.search(t)
        if m is None:
            continue
        if _is_negated_negative(t, m.start(), phrase):
            pos += 1                      # 「没让我失望」：负面被否定 → 记一笔正面
        else:
            neg += 1
    for n in MILD_NEGATIVE_WORDS:
        if n in t:
            neg += _MILD_NEGATIVE_WEIGHT
    task_hits = sum(1 for w in TASK_NEUTRAL_WORDS if w in t)
    neutralized = False
    if task_hits >= _TASK_NEUTRAL_HITS and neg > 0:
        # 任务语境中和：负面词说的是机器不是人 → 负面清零，正面减半
        neg = 0.0
        pos = pos // 2 if pos > 0 else pos
        neutralized = True
    if pos == 0 and neg == 0:
        return 0.0, {"pos": pos, "neg": neg, "task_hits": task_hits, "neutralized": neutralized}
    total = pos + neg
    if total <= 0:
        score = -1.0 if neg > 0 else 0.0
    else:
        # 分母下限 2.0：单个负面词不直接打满 -1.0，连骂叠加才逼近 -1.0
        score = (pos - neg * _NEGATIVE_WEIGHT) / max(2.0, total)
    return max(-1.0, min(1.0, score)), {"pos": pos, "neg": neg, "task_hits": task_hits,
                                         "neutralized": neutralized}


def polarity_of(text, semantic=None):
    """双层极性判定，返回 -1~1。等价于 analyze_polarity(text, semantic).polarity。

    semantic: None → 用全局默认语义层（可用则用，不可用自动降级）
              False → 强制纯关键词
              SemanticPolarity 实例 → 指定语义层
    """
    return analyze_polarity(text, semantic=semantic).polarity


class PolarityResult:
    """双层判定结果。

    polarity      极性分 -1~1
    layer         命中层：keyword / semantic / none
    hit           语义层命中详情（SemanticHit）或 None
    is_compassion 主人在表露自身困境（共情不罚）
    """

    def __init__(self, polarity, layer, hit, is_compassion, detail):
        self.polarity = polarity
        self.layer = layer
        self.hit = hit
        self.is_compassion = is_compassion
        self.detail = detail


def _is_self_deprecation(text: str) -> bool:
    """第一人称自贬（«我真没用»）且没有指向 AI 的第二人称攻击 → 走共情通道。"""
    return bool(SELF_DEPRECATION_RE.search(text or "")) and "你" not in (text or "")


def _has_real_negation(text: str) -> bool:
    """剔除伪否定（不愧/没想到/别客气…）后，是否还有真正的否定词。"""
    cleaned = text or ""
    for phrase in PSEUDO_NEGATIONS:
        cleaned = cleaned.replace(phrase, "")
    return any(n in cleaned for n in NEGATION_WORDS)


def _is_compassion_text(text: str) -> bool:
    """共情场景：自身困境词 / 自贬（『我真没用』不是对 AI 的攻击）。"""
    t = (text or "").lower()
    if _is_self_deprecation(t):
        return True
    return any(pattern.search(t) for _k, pattern in _COMPASSION_PATTERNS)


_CLAUSE_SPLIT_RE = re.compile(r"[，,。！？!?；;、\n]+")


def _ai_reproach_with_compassion(text: str, polarity: float, semantic=None) -> bool:
    """共情词与对 AI 的指责同句共存时，这句到底是不是真指责（2026-12-05 P0-3 补丁）。

    共情不罚只该保护「主人倾诉自己的难处」。「我好累，你还在敷衍我」「我难过死了，你就是个
    废物」这类句子里有指向 AI 的指责，负极性不能被同句的共情词吞掉——否则越骂越不扣分。

    判据（只在「负极性 + 含共情词 + 句中有『你』」时才进来；没有『你』就不可能指向 AI）：
      1. 某个子句含「你」，且把共情词摘掉后关键词层仍判负（≤ -0.5）→ 真指责（语义层会被
         共情词带偏成 compassion，词面反而可靠；按子句看是为了不把「我被领导骂了，你安慰
         安慰我」里的「骂」算到 AI 头上）；
      2. 语义层判 negative → 真指责（「你把我弄哭了」：词面只剩共情词，只有语义层看得出
         主语是「你」）；semantic=False / 不可用时跳过这一条。
      两条取并集。轻微纠正词（「你是不是嫌我烦」-0.24）不算。
    """
    t = text or ""
    if polarity >= 0 or "你" not in t:
        return False
    stripped = t.lower()
    for k in sorted(COMPASSION_KEYWORDS, key=len, reverse=True):   # 长词先摘，防「忙不过来」只摘掉一部分
        stripped = stripped.replace(k, " ")
    for clause in _CLAUSE_SPLIT_RE.split(stripped):
        if "你" in clause and keyword_polarity(clause)[0] <= -0.5:
            return True
    if semantic is False:
        return False
    layer = get_semantic_layer() if semantic is None else semantic
    hit = layer.score(t) if layer is not None else None
    return hit is not None and hit.label == "negative"


def analyze_polarity(text, semantic=None):
    """双层判定：① 关键词快速通道；② 语义层兜底（关键词零命中或仅命中共情/中和时）。

    短路规则只有一条：第一层给出非零极性就不进语义层（任务语境中和成 0 的除外）。
    所以「关键词层 0.00 → 语义层 −0.62」是正常路径，不是绕过短路：
    第一层认不出的句子（包括自贬句），由语义层估强度，再由自贬守卫决定是否记作共情。
    """
    text = text or ""
    score, detail = keyword_polarity(text)
    is_self_dep = _is_self_deprecation(text)
    is_compassion = _is_compassion_text(text)

    # 调情式负面守卫：撒娇句不许按字面记账（详见 PLAY_META_RE 上方注释）。
    # 极性归零（VA 不动、好感不罚）；真实负面共存时本守卫不触发。
    if _is_play_negative(text):
        detail["play_negative"] = True
        return PolarityResult(0.0, "none", None, False, detail)

    # 反讽构式拦截：关键词层或语义层都不许给出正向极性
    if SARCASM_RE.search(text):
        detail["sarcasm_blocked"] = True
        return PolarityResult(0.0, "none", None, False, detail)

    # 共情词与对 AI 的指责同句 → 不算共情场景：负极性照记、好感照扣（2026-12-05 P0-3）
    if is_compassion and score < 0 and not is_self_dep:
        if _ai_reproach_with_compassion(text, score, semantic):
            detail["compassion_revoked"] = True
            is_compassion = False

    if score != 0.0 or detail["neutralized"]:
        # 自贬句若第一层判负 → 重路由为共情（VA 走负，好感不罚）
        if is_self_dep and score < 0:
            return PolarityResult(score, "keyword", None, True, detail)
        return PolarityResult(
            score, "keyword" if score != 0.0 else "none", None, is_compassion, detail
        )

    # 第二层：语义层兜底（即使命中共情关键词但 score == 0，也放行语义层估强度）
    hit = None
    if semantic is not False:
        layer = get_semantic_layer() if semantic is None else semantic
        if layer is not None:
            hit = layer.score(text)

    if hit is not None:
        if hit.label == "positive" and _has_real_negation(text):
            return PolarityResult(0.0, "none", None, is_compassion, detail)
        if hit.label != "positive" and detail["task_hits"] >= _TASK_NEUTRAL_HITS:
            detail["neutralized"] = True
            return PolarityResult(0.0, "none", None, False, detail)
        # 自贬句语义层若误判 negative，也强制转 compassion，且不扣好感
        final_compassion = hit.is_compassion or is_compassion
        if final_compassion and hit.label == "negative" and not is_self_dep:
            # 关键词层零命中、语义层却判 negative 且句中有「你」→ 是指责不是倾诉
            if "你" in text:
                detail["compassion_revoked"] = True
                final_compassion = False
        return PolarityResult(hit.polarity, "semantic", hit, final_compassion, detail)

    # 仅命中共情关键词（«我好累»、«压力好大»）而语义层未命中：
    # 给默认负向共情极性，否则 keyword 层 0.0 + 短路会让 VA 纹丝不动（共情吞极性）
    if is_compassion:
        # 注意：这不是词表命中（原始关键词分是 0），是「只有共情词」时的默认极性
        detail["compassion_default"] = True
        return PolarityResult(-0.5, "keyword", None, True, detail)

    return PolarityResult(0.0, "none", None, False, detail)


# ------------------------------------------------------------------
# 语义层单例（懒加载；可配置开关）
#   环境变量 OCC_SEMANTIC=0            → 关闭语义层（纯关键词）
#   环境变量 OCC_SEMANTIC_THRESHOLD     → 覆盖相似度阈值（如 0.65，非法值回退默认）
#   环境变量 OCC_SEMANTIC_BACKEND       → auto（默认：有权重走 linear，否则 anchors）/ anchors / linear
# ------------------------------------------------------------------
_semantic_layer = None
_semantic_layer_initialized = False
_semantic_lock = threading.RLock()


def semantic_enabled():
    return os.environ.get("OCC_SEMANTIC", "1") not in ("0", "false", "off", "no")


def _env_threshold():
    """阈值的环境变量解析：非法字符串安全回退默认值，绝不抛异常拖垮主链。"""
    raw = os.environ.get("OCC_SEMANTIC_THRESHOLD")
    try:
        return float(raw) if raw is not None else SEMANTIC_DEFAULT_THRESHOLD
    except (TypeError, ValueError):
        print(f"[occ] OCC_SEMANTIC_THRESHOLD={raw!r} 非法，回退默认阈值 {SEMANTIC_DEFAULT_THRESHOLD}",
              file=sys.stderr)
        return SEMANTIC_DEFAULT_THRESHOLD


def _linear_head_available() -> bool:
    """线性头权重是否随仓库发布（没有就退回锚点层，新用户零配置也能跑）。"""
    try:
        from linear_polarity import DEFAULT_HEAD_PATH  # noqa: PLC0415
        return DEFAULT_HEAD_PATH.exists()
    except Exception:  # noqa: BLE001
        return False


def get_semantic_layer():
    """返回全局语义层单例（线程安全）；未安装 fastembed / 已关闭 → None（纯关键词）。"""
    global _semantic_layer, _semantic_layer_initialized
    with _semantic_lock:
        if _semantic_layer_initialized:
            if _semantic_layer is None or _semantic_layer.state == "unavailable":
                return None
            return _semantic_layer
        _semantic_layer_initialized = True
        if SemanticPolarity is None or build_vocabulary is None:
            print("[occ] 语义层模块不可用，纯关键词模式", file=sys.stderr)
            return None
        if not semantic_enabled():
            return None
        backend = (os.environ.get("OCC_SEMANTIC_BACKEND") or "auto").strip().lower()
        use_linear = backend == "linear" or (backend == "auto" and _linear_head_available())
        try:
            if use_linear:
                from linear_polarity import LinearPolarity  # noqa: PLC0415
                # 线性头的阈值是 softmax 置信度（0~1），默认用权重里标定好的值；
                # 只有用户显式设了 OCC_SEMANTIC_THRESHOLD 才覆盖。
                raw = os.environ.get("OCC_SEMANTIC_THRESHOLD")
                _semantic_layer = LinearPolarity(threshold=_env_threshold() if raw else None)
            else:
                _semantic_layer = SemanticPolarity(
                    build_vocabulary(include_anchors=True),
                    threshold=_env_threshold())
        except Exception as exc:  # noqa: BLE001 — 装配失败同样只降级，不冒泡
            print(f"[occ] 语义层装配失败（{exc}），纯关键词模式", file=sys.stderr)
            _semantic_layer = None
        return _semantic_layer


def reset_semantic_layer():
    """重置单例（配置变更/测试用）。"""
    global _semantic_layer, _semantic_layer_initialized
    with _semantic_lock:
        _semantic_layer = None
        _semantic_layer_initialized = False


# ============================================================
# 7. 主引擎
# ============================================================

class EmotionEngine:
    """OCC 情感引擎主类：一句话进来，情感状态 + 行为输出"""

    def __init__(self, character_name="AI", attachment=50, affection=60, semantic=None):
        """semantic: None → 用全局语义层（默认）；False → 纯关键词；实例 → 指定语义层。"""
        self.state = EmotionState(attachment, affection)
        self.character = character_name
        self.semantic = semantic
        self.last_polarity = None      # 上一轮的 PolarityResult（调试/可视化用）
        self.last_target = "world"     # 上一轮的情绪归属（调试/可视化用）
        self.comfort = ComfortState() if ComfortState is not None else None   # needs_comfort

    def process(self, user_text, target=None, advance_comfort=True):
        """处理用户输入，返回 (情感标签, 行为描述, 状态摘要)

        target        情绪归属 self|other|world|mixed；None → 静态层四条硬拦截兜底。
                      Tier-3 自评（如 occ-persistence 的 [[occ|…|归属]] 标记）由调用方解析后传入。
        advance_comfort  是否推进 needs_comfort 状态机（冒泡唤醒等非主人本人消息传 False）。
        """
        st = self.state

        # 1. 双层极性判定 → 事件评价输入
        #    ① 关键词快速通道 → ② 语义层（fastembed 向量相似度）兜底
        result = analyze_polarity(user_text, semantic=self.semantic)
        self.last_polarity = result
        polarity = result.polarity            # 给情感评价用（共情场景仍走负 → Distress）
        # 共情场景：主人表露自身困境（难过/累/顶不住…）→ 共情不罚——
        # 负面情绪是对主人的关心，不扣好感（下面第 5 步把 PID 输入钳到 ≥0）
        is_compassion = result.is_compassion

        # 1.5 情绪归属：self / other / world / mixed（见 occ_attribution.static_attribution）
        if target is None:
            target, category = static_attribution(
                user_text, polarity,
                play=bool(result.detail.get("play_negative")),
                compassion=is_compassion,
                reproach=bool(result.detail.get("compassion_revoked")),
            )
        else:
            category = ("pos" if polarity > 0 else "neg" if polarity < 0 else "neutral")
            if result.detail.get("play_negative"):
                target, category = "world", "play"
        self.last_target = target

        # 2. 三层评价（演示：按输入关键词触发不同评价类型）
        if any(k in user_text for k in ["期待", "希望", "答应", "说好"]):
            st.add_pending(user_text[:20], "hope", 0.6, 0.3)
            va = (0.20, 0.40)  # Hope
        elif any(k in user_text for k in ["怕", "担心", "会不会"]):
            st.add_pending(user_text[:20], "fear", 0.5, -0.3)
            va = (-0.20, 0.50)  # Fear
        else:
            ev = appraise_event(st, polarity)
            if ev:
                va = (ev[1], ev[2])
            elif abs(polarity) < 0.2:
                # 中性输入：不触发情感（回到基线即可）
                va = (st.valence_baseline - st.valence, 0.0)
            else:
                va = (polarity * 0.3, 0.2)

        # 3. 汇入 VA 空间（负向增量放大 1.5 倍，与 PID 非对称一致——凶比夸影响大）
        if va[0] < 0:
            va = (va[0] * 1.5, va[1] * 1.2)
        if is_compassion:
            # 共情场景是「心疼」不是「炸毛」：唤起度按 0.3 走（低唤起 → 落在 Distress 区）
            va = (va[0], va[1] * 0.3)
        st.valence = max(-1.0, min(1.0, st.valence + va[0]))
        st.arousal = max(0.0, min(1.0, st.arousal + va[1]))
        if target in VA_BY_TARGET:
            # 主人受苦 → 担忧区（V 略负、A 中低）；倾诉 + 迁怒 → 担忧 + 轻委屈
            worry_v, worry_a = VA_BY_TARGET[target]
            st.valence = max(-1.0, min(1.0, st.valence + 0.3 * (worry_v - st.valence)))
            st.arousal = max(0.0, min(1.0, st.arousal + 0.3 * (worry_a - st.arousal)))
        st.decay(0.5)  # 模拟 30 秒衰减

        # 4. 解析时序事件
        resolved = st.resolve_pending(st.valence)
        for kind, ev in resolved:
            if kind == "超时":
                pass
            elif ev["type"] == "hope":
                va2 = (0.3, -0.1) if kind == "Satisfaction" else (-0.4, 0.0)
                st.valence = max(-1.0, min(1.0, st.valence + va2[0]))
                st.arousal = max(0.0, min(1.0, st.arousal + va2[1]))

        # 5. PID 反馈（有升有降；共情场景不罚：极性输入钳到 ≥0；归属分叉见 pid_feedback）
        # 安慰成功奖励：needs_comfort 生效后的首次 pos ×1.2（30 分钟 CD、日上限 2 次）
        reward = 1.0
        if self.comfort is not None and advance_comfort:
            reward = self.comfort.on_turn_end(category, target, is_tech=is_tech_task(user_text))
        before = st.affection
        pid_feedback(st, max(polarity, 0.0) if is_compassion else polarity,
                     va[0] * 0.8, compassion=is_compassion, target=target)
        if reward > 1.0 and st.affection > before:
            st.affection = min(100.0, st.affection + (reward - 1.0) * (st.affection - before))

        # 6. 行为仲裁
        labels, behavior, intimacy = arbitrate(st)

        summary = (f"[{self.character}] 好感={st.affection:+.1f} 依恋={st.attachment:.1f} "
                   f"V={st.valence:+.2f} A={st.arousal:.2f} "
                  f"极性={_fmt_polarity(result)}")
        return labels, behavior, summary, intimacy


def _fmt_polarity(result):
    """把判定结果压成一行可读文本（演示/调试用）。"""
    if result.detail.get("sarcasm_blocked"):
        return " 0.00（反讽构式拦截）"
    if result.layer == "semantic" and result.hit is not None:
        tag = "共情" if result.is_compassion else "语义"
        return f"{result.polarity:+.2f}（{tag}层←『{result.hit.entry}』{result.hit.similarity:.2f}）"
    if result.layer == "keyword":
        if result.detail.get("neutralized"):
            return " 0.00（关键词层·任务语境中和）"
        if result.detail.get("compassion_default"):
            return f"{result.polarity:+.2f}（仅共情词·默认极性，非词表命中）"
        if result.is_compassion:
            return f"{result.polarity:+.2f}（关键词层·共情）"
        return f"{result.polarity:+.2f}（关键词层）"
    if result.detail.get("neutralized"):
        return " 0.00（关键词层·任务语境中和）"
    if result.is_compassion:
        return f"{result.polarity:+.2f}（关键词层·共情）"
    return " 0.00（未命中）"


# ============================================================
# 8. 交互与演示
# ============================================================

DEMO_LINES = [
    ("在吗，忙不忙", "打招呼"),
    ("这次多亏了你，不然我真搞不定", "夸奖"),
    ("明天几点开会", "中性闲聊"),
    ("期待你明天带我去玩！", "建立希望"),
    ("我有点担心事情会搞砸", "表达担忧"),
    ("哼，你真讨厌，我不想理你了", "生气/凶"),
    ("对不起，我说错话了", "道歉"),
    ("明天带你去玩，说好了！", "希望兑现"),
    ("最近天天加班，整个人快散架了", "表露困境（语义层共情）"),
    ("真是白信任你一回，彻底寒了心", "换个措辞的凶（语义层）"),
]

# --compare 用：同一句话分别走纯关键词 / 双层，直观看到语义层补上了什么。
# 全部取自 tests/ood_cases.json（与 ANCHORS 零原句重叠），不再拿锚点原句自测。
COMPARE_LINES = [
    "你真讨厌，我不想理你了",       # 关键词层直接命中
    "真是白信任你一回，彻底寒了心", # 关键词层 0 → 语义层负面
    "别在这儿应付差事了行不行",     # 关键词层命中「不行」→ 负面（快速通道）
    "跟你聊天真舒服",               # 关键词层 0 → 语义层正面
    "最近天天加班，整个人快散架了", # 关键词层 0 → 语义层共情（不罚好感）
    "我真是太笨了，这点小事都能搞砸", # 自贬句：关键词分 0 → 进语义层；弃权则落共情默认值，好感不罚
    "我可真是谢谢你了啊",           # 反讽构式拦截，不许加好感
    "Docker 容器一直 OOM 崩溃，这破镜像真坑",  # 技术语境：两层都不给极性
    "这个配置项一般写在哪",         # 两层都不触发（中性）
]


def run_compare():
    """双层判定对照表：关键词层 vs 关键词+语义层。"""
    print("=" * 72)
    print("双层极性判定对照 — ① 关键词层  vs  ② 关键词层 + 语义层（fastembed）")
    print("=" * 72)
    semantic = get_semantic_layer()
    print(f"语义层: {'已启用（首次判定时懒加载）' if semantic else 'unavailable（纯关键词）'}\n")
    print(f"{'输入':<26}{'① 关键词层':<18}{'② 双层':<34}")
    print("-" * 72)
    for text in COMPARE_LINES:
        kw = analyze_polarity(text, semantic=False)
        both = analyze_polarity(text, semantic=semantic)
        kw_s = f"{kw.polarity:+.2f}"
        if kw.detail.get("neutralized"):
            kw_s += "（中和）"
        elif kw.detail.get("compassion_default"):
            kw_s += "（共情默认值）"     # 不是词表命中：纯关键词模式下「只有共情词」的兜底极性
        print(f"{text:<24}{kw_s:<18}{_fmt_polarity(both):<34}")
    print("=" * 72)


def run_demo():
    print("=" * 60)
    print("OCC Emotion Engine — 自动演示")
    print("=" * 60)
    engine = EmotionEngine("AI-chan")
    sem = get_semantic_layer()
    print(f"语义层: {'已启用（懒加载）' if sem else 'unavailable（纯关键词模式）'}\n")
    for text, note in DEMO_LINES:
        labels, behavior, summary, intimacy = engine.process(text)
        print(f"\n【{note}】{text}")
        print(f"  → 情感: {labels}")
        print(f"  → 行为: {behavior}（亲密度 {intimacy:.2f}）")
        print(f"  → 状态: {summary}")
        time.sleep(0.3)
    print("\n" + "=" * 60)
    print("演示结束。观察要点：")
    print("1. 夸奖 → 好感上升；凶 → 好感下降（非对称反馈，降得更多）")
    print("2. 期待 → Hope；兑现 → Satisfaction；爽约 → Disappointment")
    print("3. 依恋度随长期互动漂移（慢变量）；中性/共情轮依恋不动")
    print("4. 换个措辞的凶、没说出口的累 → 关键词层认不出，语义层补上")
    print("=" * 60)


def run_interactive():
    print("OCC Emotion Engine — 交互模式（输入 q 退出）")
    print("试试：夸奖、凶、期待、担心、道歉……")
    engine = EmotionEngine("AI-chan")
    while True:
        try:
            text = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text.lower() in ("q", "quit", "exit"):
            break
        labels, behavior, summary, intimacy = engine.process(text)
        print(f"AI-chan > 情感: {labels} | 行为: {behavior} | 亲密度: {intimacy:.2f}")
        print(f"          {summary}")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        run_demo()
    elif "--compare" in sys.argv:
        run_compare()
    else:
        run_interactive()
