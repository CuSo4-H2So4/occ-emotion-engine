#!/usr/bin/env python3
"""train_linear_head.py — 用合成语料拟合 bge 向量上的 5 分类线性头。

产出：occ_linear_head.npz（W/b/classes/T/阈值/meta，约 13KB）
做法：自写种子句 + 类内模板扩写 → fastembed 编码 → numpy softmax 回归（Adam + L2）
      → 按种子分组的 5 折交叉拟合得到 out-of-fold logits → 在 OOF 上做温度缩放
      （Temperature Scaling，NLL 最小）→ 在校准后的置信度上扫阈值。
OOD 评测集（tests/ood_cases.json）全程不参与：不进训练，也不用来选温度/阈值。

泄露纪律：训练语料与 OOD 集必须零重叠——原句相同，或任一方（≥3 字）是另一方的子串，
都算泄露，脚本直接退出。1–2 字的通用词（「靠谱」「牛」）不算。

阈值规则：置信度恰好等于阈值不命中（与锚点层边界语义一致）；扫描下限 MIN_THRESHOLD=0.45——
线性头给出的极性会直接改好感度，置信度不到 0.45（5 分类盲猜线 0.20 的两倍出头）
就不该下判断。旧版扫描下限是 0.20，平台上取中落在 0.29，等于「只比盲猜高 9% 就给极性」。

用法：
    HF_HUB_OFFLINE=1 python3 train_linear_head.py
    python3 train_linear_head.py --report occ_linear_head_report.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_polarity import DEFAULT_MODEL  # noqa: E402

CLASSES = ("positive", "negative", "compassion", "neutral", "sarcasm")
SEED = 20261204
MIN_THRESHOLD = 0.45      # 阈值扫描下限（见模块 docstring「阈值规则」）
MIN_LEAK_LEN = 3           # 子串重叠判定的最短长度：1–2 字的通用词不算泄露
FOLDS = 5                  # 交叉拟合折数（按种子句分组，同种子的模板变体不跨折）

POSITIVE = [
    "你真棒", "太厉害了", "好聪明啊", "真给力", "漂亮，这活儿干得", "真贴心", "帮大忙了", "靠谱",
    "真靠谱", "好用", "真好用", "成了", "搞定了", "辛苦了", "谢谢你的帮忙", "多亏有你",
    "你办事真让人放心", "这话说到我心里了", "你太懂我了", "真专业", "效率杠杠的",
    "比上次强多了", "这次做得不错", "我很满意", "你真的很用心", "回答得很清楚",
    "一下就明白了", "思路很对", "这个建议很好", "你越来越厉害了", "真是帮了我大忙",
    "有你在真好", "跟你聊天很开心", "你说话真温柔", "你太耐心了", "谢谢你能理解我",
    "你的回答很有用", "这个方案我喜欢", "完全说到点子上", "你考虑得真周到", "太省心了",
    "你真是个小机灵鬼", "这波操作漂亮", "服了，真厉害", "你比我强", "你脑子真好使",
    "这次总算靠谱了", "回答得又快又好", "你真的很棒", "我给你点个赞", "值得表扬",
    "你这个思路绝了", "干得不错噢", "真是辛苦你啦", "谢谢你一直陪着我", "你真好",
    "你太可爱了", "你的回答让我很安心", "不错不错", "可以啊，厉害",
    # V2 复审：正向召回偏低——补「叹服 / 说到心坎 / 逗乐 / 省心 / 放心 / 挑不出错」等口语夸奖构式。
    # 全部是改写，不与 OOD 评测集共享原句或子串（载入时强制校验）。
    "多亏你提醒", "幸亏有你", "还好有你在", "我服了，真厉害", "真服了，高手", "这操作我给跪了",
    "服气服气", "这招绝了", "思路太绝了", "说到我心坎上了", "你说到点子上了",
    "你把我逗笑了", "笑死我了", "省了我不少事", "少走了很多弯路", "交给你我放心",
    "让人放心", "一下子理清楚了", "帮我把思路理顺了", "一点毛病都挑不出来", "找不出错",
    "没白期待", "不负所望", "速度真快", "效率没话说",
]

NEGATIVE = [
    "你真讨厌", "烦死了", "别烦我", "不想理你", "气死我了", "太让我失望了", "你太敷衍了",
    "答非所问", "你根本没听懂", "说了跟没说一样", "糊弄谁呢", "别糊弄", "你态度真差",
    "越改越离谱", "我自己来都比这强", "你说的什么乱七八糟的", "一点用都没有", "真没用了",
    "你太不靠谱了", "又搞错了", "能不能认真点", "你这回答真烂", "太差劲了", "退步了",
    "不如原来", "你变了", "你越来越敷衍", "你是不是没看我的问题", "我说了多少遍了",
    "你听不听得懂", "别跟我打官腔", "讲点人话", "废话连篇", "这话太伤人了", "你这样很让人无语",
    "你让我很火大", "我被你气笑了", "半点诚意也不见", "你这叫回答吗", "你根本不在乎",
    "我不想跟你说了", "每次都要重复", "你是不是故意的", "你这事办得不地道", "太失望了",
    "真寒心", "你太让我寒心了", "浪费我时间", "你就是在应付我", "你压根没用心",
    "这种回答别给了", "你怎么这么笨", "你办事真不让人省心", "我不满意", "这答案不行",
    "你的回答让我生气", "太糟糕了", "火大得不行", "你太冷漠了", "不想再问了",
    # 信任被辜负（字面带「信任」却是对 AI 的失望）
    "白信任你了", "信任你真是瞎了眼", "一片真心错付了", "对你彻底心凉了",
]

COMPASSION = [
    "我好累", "累死了", "压力好大", "心里难受", "好难过", "想哭", "心情很糟", "今天特别倒霉",
    "最近状态很差", "快撑不住了", "有点崩溃", "心里堵得难受", "翻来覆去睡不着", "失眠好几天了",
    "最近很焦虑", "一点精神都没有", "工作压得我喘不过气", "加班到现在", "忙得没吃饭",
    "被领导骂了", "考砸了", "事情太多了", "我快扛不住了", "情绪很低落", "感觉很无力",
    "好委屈", "头疼得厉害", "身体不舒服", "一个人好孤单", "觉得自己很失败", "做什么都不顺",
    "最近很迷茫", "一点劲都提不起来", "心里空空的", "今天过得糟透了", "方案被打回来了", "白忙一天",
    "累到不想说话", "只想躺平", "撑不下去了", "心态崩了", "好烦啊", "最近总失眠",
    "压力大到睡不着", "我觉得自己好没用", "我是不是做错了什么", "特别沮丧", "心情跌到谷底",
    "被打击到了", "难受得不行", "最近很丧", "工作不顺心", "生活一团糟", "感觉自己撑不住",
    "好想休息", "忙到崩溃", "心里很不是滋味", "今天很糟糕", "疲惫得不行", "情绪快崩了",
]

NEUTRAL = [
    "帮我看看日志", "明天几点开会", "这个配置怎么改", "把函数改成异步", "我先吃饭",
    "嗯知道了", "好的没问题", "文件发你了", "这个版本有什么区别", "会议室在哪",
    "帮我翻译一下", "帮我列一下清单", "字体调大一点", "这个表加一列", "文档放在哪", "周几交",
    "我先看一眼", "晚点再说", "先把大纲列出来", "这个需求先放着", "网速有点慢", "等五分钟",
    "我下午有空", "周末在家", "先这样吧", "回头聊", "这个链接再发一遍", "格式统一一下",
    "日志还没来得及看", "接口文档放哪儿了", "怎么调用这个函数", "这个报错是什么意思", "数据库连不上",
    "服务重启一下", "端口是多少", "配置项写在哪", "打包要多久", "测试跑完了吗", "提交了吗",
    "分支切一下", "先把注释补上", "这段删掉", "名字改成小写", "路径对不对", "几点出发",
    "明天见", "好的收到", "我先忙", "稍等", "嗯嗯",
    # 运维/技术吐槽：说的是机器，中性
    "服务器负载有点高", "接口超时了", "页面白屏了", "磁盘快满了", "内存占用上去了",
    # 打招呼 / 问在不在 / 道歉：没有极性（「忙吗」别被归成困境，「对不起」别被归成指责）
    "在不在", "你现在忙吗", "有人吗", "我现在很忙，晚点说", "打扰一下",
    "对不起，刚才是我弄错了", "抱歉来晚了", "不好意思打扰了",
]

SARCASM = [
    "我可真是谢谢您了", "好一个得力助手", "谢谢您嘞哈", "你可真够行的", "算你狠行了吧", "行吧你开心就好",
    "厉害厉害，这都能错", "您可真是厉害", "真是帮了倒忙", "太感谢了，感谢得想骂人",
    "您的效率真让我开眼", "辛苦你了呢，净添乱", "好家伙，这就是你的水平",
    "不错啊，把事儿办成这样", "您这操作我真是服气", "真棒，棒得我想哭",
    "可以，非常可以，气死我了", "谢谢啊，谢谢你把事情搞砸", "你真是个人才",
    "行行好，别帮了", "您这脑子真是绝了", "真是叫我开了眼",
    "太优秀了，优秀到我无话可说", "很好，非常好，好得我想骂人", "厉害了我的哥",
    "行行行，你说了算", "哟，还会这个呢", "真难得，你居然做对了", "我可真是服了",
    "您真客气", "太谢谢了，下次别了", "牛啊，牛得离谱", "您这波操作我给满分，负分",
    "真行，真行，太行了", "谢谢你的好意，我谢谢您", "好厉害哦，厉害得我头疼",
    "您辛苦了，净给我添乱", "真有你的", "你这份心意我领了，事情还是搞砸了",
    "厉害，一句话把我整不会了",
]

SEEDS = {"positive": POSITIVE, "negative": NEGATIVE, "compassion": COMPASSION,
         "neutral": NEUTRAL, "sarcasm": SARCASM}

# 类内扩写模板：只加语气/人称，不引入别类语义
AUGMENT = {
    "positive": (["", "真的", "今天", "这次", "刚才", "不得不说"],
                 ["", "，谢谢", "，辛苦了", "，太谢谢了", "，继续保持"]),
    "negative": (["", "又", "你还是", "这次", "说真的"],
                 ["", "，真的", "，行不行", "，能不能认真点", "，太失望了"]),
    "compassion": (["", "我最近", "这几天", "今天", "说实话"],
                   ["", "，唉", "，好烦", "，有点撑不住", "，真的累"]),
    "neutral": (["", "麻烦", "帮我", "顺便", "先"],
                ["", "，可以吗", "，一会儿再说", "，我先看看", "，不着急"]),
    "sarcasm": (["", "呵", "哟", "哎呀", "我说"],
                ["", "，呵呵", "，真是的", "，我谢谢你", "，绝了"]),
}


def _corpus():
    """合成训练语料：种子句 × 随机前后缀，每句 3 个变体。返回 (texts, labels, groups)。"""
    rng = random.Random(SEED)
    texts, labels, groups = [], [], []
    for cls in CLASSES:
        prefixes, suffixes = AUGMENT[cls]
        seen = set()
        for gi, base in enumerate(SEEDS[cls]):
            for _ in range(3):
                text = f"{rng.choice(prefixes)}{base}{rng.choice(suffixes)}".strip()
                if text and text not in seen:
                    seen.add(text)
                    texts.append(text)
                    labels.append(CLASSES.index(cls))
                    groups.append((cls, gi))     # 同一种子的变体必须同折，否则留出集=自欺欺人
    return texts, np.array(labels, dtype=np.int64), groups


def _is_leak(a: str, b: str) -> bool:
    """原句相同，或较短短语（≥ MIN_LEAK_LEN 字）是另一方的子串 → 泄露。"""
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return short == long_ or (len(short) >= MIN_LEAK_LEN and short in long_)


def corpus_leaks(texts, eval_texts) -> list:
    """训练语料与评测集的重叠明细：[(训练句, 评测句), ...]。空列表 = 零重叠。"""
    return [(t, e) for e in eval_texts for t in texts if _is_leak(t, e)]


def load_ood_texts(path: Path) -> list:
    if not path.exists():
        return []
    return [c["text"] for c in json.loads(path.read_text(encoding="utf-8"))["cases"]]


def _embed(texts):
    import os
    from fastembed import TextEmbedding
    # 显式指定缓存目录：TMPDIR 被改掉时 fastembed 的默认缓存会跟着跑偏
    cache = (os.environ.get("OCC_SEMANTIC_MODEL_CACHE") or os.environ.get("FASTEMBED_CACHE_PATH")
             or os.path.expanduser("~/.cache/fastembed"))
    model = TextEmbedding(DEFAULT_MODEL, cache_dir=cache)
    X = np.array(list(model.embed(texts)), dtype=np.float32)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _train(X, y, iters=600, lr=0.08, l2=1e-4):
    n, dim = X.shape
    k = len(CLASSES)
    W = np.zeros((k, dim), dtype=np.float32)
    b = np.zeros(k, dtype=np.float32)
    counts = np.bincount(y, minlength=k).astype(np.float32)
    cw = (n / (k * counts))[y]                     # 类平衡权重
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    Y = np.eye(k, dtype=np.float32)[y]
    for t in range(1, iters + 1):
        P = _softmax(X @ W.T + b)
        diff = (P - Y) * cw[:, None] / n
        gW = diff.T @ X + l2 * W
        gb = diff.sum(axis=0)
        mW = b1 * mW + (1 - b1) * gW
        vW = b2 * vW + (1 - b2) * gW * gW
        mb = b1 * mb + (1 - b1) * gb
        vb = b2 * vb + (1 - b2) * gb * gb
        W -= lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    return W, b


def _oof_logits(X, y, groups):
    """按种子分组的 K 折交叉拟合：每折用其余折训练、本折打分，得到全量 out-of-fold logits。

    温度和阈值都在这份「模型没见过的」logits 上选——比单次 85/15 留出集样本多，
    也不存在「留出集选完参数再全量重训」带来的分布错位。
    """
    rng = np.random.RandomState(SEED)
    uniq = sorted(set(groups))
    rng.shuffle(uniq)
    fold_of = {g: i % FOLDS for i, g in enumerate(uniq)}
    folds = np.array([fold_of[g] for g in groups])
    Z = np.zeros((len(y), len(CLASSES)), dtype=np.float64)
    for f in range(FOLDS):
        tr, te = folds != f, folds == f
        W, b = _train(X[tr], y[tr])
        Z[te] = X[te] @ W.T + b
    return Z


def _nll(Z, y, T):
    P = _softmax(Z / T)
    return float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-12)))


def _fit_temperature(Z, y, lo=0.25, hi=6.0, step=0.01) -> float:
    """温度缩放（Guo et al. 2017）：在留出 logits 上找使 NLL 最小的 T。T>1 = 压掉过度自信。"""
    grid = np.arange(lo, hi + 1e-9, step)
    losses = [_nll(Z, y, float(t)) for t in grid]
    return float(grid[int(np.argmin(losses))])


def _ece(Z, y, T, bins=10) -> float:
    """Expected Calibration Error：置信度分箱后「平均置信度 − 实际准确率」的加权绝对差。"""
    P = _softmax(Z / T)
    conf, pred = P.max(axis=1), P.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    ece = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (conf > lo) & (conf <= hi) if i else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def _behaviour(P, y, threshold):
    """把五分类概率变成引擎的真实行为：弃权类或 conf <= threshold → 不给极性（记 neutral）。"""
    pred = P.argmax(axis=1)
    conf = P.max(axis=1)
    ok = 0
    for i in range(len(y)):
        label = CLASSES[pred[i]]
        if label in ("neutral", "sarcasm") or conf[i] <= threshold:
            label = "neutral"
        ok += int(label == CLASSES[y[i]])
    return ok / len(y)


def _select_threshold(P, y):
    """在校准后的置信度上扫阈值：行为准确率平台（距最优 0.005 以内）取中点，下限 MIN_THRESHOLD。"""
    scored = [(float(t), _behaviour(P, y, float(t))) for t in np.arange(MIN_THRESHOLD, 0.951, 0.01)]
    best_acc = max(a for _t, a in scored)
    plateau = [t for t, a in scored if a >= best_acc - 0.005]
    return float(plateau[len(plateau) // 2]), best_acc, (float(plateau[0]), float(plateau[-1]))


def _recall_by_class(pred, y):
    return {
        cls: float((pred[y == i] == i).mean()) if (y == i).any() else 0.0
        for i, cls in enumerate(CLASSES)
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="occ_linear_head_report.json")
    ap.add_argument("--out", default="occ_linear_head.npz")
    args = ap.parse_args()

    t0 = time.time()
    texts, y, groups = _corpus()
    # 训练语料与 OOD 评测集必须零重叠（评测集不许进训练，连子串都不许）
    ood = load_ood_texts(Path(__file__).resolve().parent / "tests" / "ood_cases.json")
    leaks = corpus_leaks(texts, ood)
    if leaks:
        raise SystemExit(f"训练语料与 OOD 集重叠（数据泄露）: {leaks[:5]}")
    print(f"合成语料 {len(texts)} 句（{dict(zip(CLASSES, np.bincount(y).tolist()))}），"
          f"与 OOD 集零重叠（{len(ood)} 句），编码中…")
    X = _embed(texts)
    print(f"编码完成 {X.shape}，用时 {time.time() - t0:.1f}s")

    # ① 交叉拟合 → OOF logits → 温度缩放 → 阈值（OOD 集全程不参与）
    Z = _oof_logits(X, y, groups)
    T = _fit_temperature(Z, y)
    P = _softmax(Z / T)
    best_th, best_acc, plateau = _select_threshold(P, y)
    pred = P.argmax(axis=1)
    per_class_recall = _recall_by_class(pred, y)
    print(f"OOF（{FOLDS} 折交叉拟合）：五分类 acc={float((pred == y).mean()):.3f}  "
          f"ECE T=1: {_ece(Z, y, 1.0):.3f} → T={T:.2f}: {_ece(Z, y, T):.3f}  "
          f"NLL T=1: {_nll(Z, y, 1.0):.3f} → {_nll(Z, y, T):.3f}")
    print(f"行为 acc={best_acc:.3f}（阈值 {best_th:.2f}，平台 {plateau[0]:.2f}–{plateau[1]:.2f}，"
          f"下限 {MIN_THRESHOLD}）")
    print("逐类召回：" + "  ".join(f"{k}={v:.2f}" for k, v in per_class_recall.items()))

    # ② 全量重训（超参固定，T 与阈值已在 OOF 上选定）
    W, b = _train(X, y)
    meta = {
        "model": DEFAULT_MODEL, "dim": int(X.shape[1]), "threshold": round(best_th, 3),
        "temperature": round(T, 3),
        "oof_behaviour_acc": round(float(best_acc), 4),
        "oof_threshold_plateau": [round(plateau[0], 3), round(plateau[1], 3)],
        "oof_ece": {"T=1": round(_ece(Z, y, 1.0), 4), f"T={T:.2f}": round(_ece(Z, y, T), 4)},
        "min_threshold": MIN_THRESHOLD, "folds": FOLDS,
        "n_train": int(len(y)),
        "per_class_recall": {k: round(v, 4) for k, v in per_class_recall.items()},
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    np.savez(args.out, W=W, b=b, classes=np.array(CLASSES), T=np.float64(T),
             meta=json.dumps(meta, ensure_ascii=False))
    size = Path(args.out).stat().st_size
    meta["weights_bytes"] = size
    Path(args.report).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {args.out}（{size} 字节）+ {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
