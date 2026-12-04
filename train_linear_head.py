#!/usr/bin/env python3
"""train_linear_head.py — 用合成语料拟合 bge 向量上的 4 分类线性头。

产出：occ_linear_head.npz（W/b/classes/阈值/meta，约 8KB）
做法：自写种子句 + 类内模板扩写 → fastembed 编码 → numpy softmax 回归（Adam + L2）
      阈值只在合成留出集上选，OOD 评测集（tests/ood_cases.json）全程不参与。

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
from semantic_polarity import DEFAULT_MODEL, build_vocabulary  # noqa: E402

CLASSES = ("positive", "negative", "compassion", "neutral", "sarcasm")
SEED = 20261204

POSITIVE = [
    "你真棒", "太厉害了", "好聪明啊", "真给力", "干得漂亮", "真贴心", "帮大忙了", "靠谱",
    "真靠谱", "好用", "真好用", "成了", "搞定了", "辛苦了", "谢谢你的帮忙", "多亏有你",
    "你办事真让人放心", "这话说到我心里了", "你太懂我了", "真专业", "效率真高",
    "比上次强多了", "这次做得不错", "我很满意", "你真的很用心", "回答得很清楚",
    "一下就明白了", "思路很对", "这个建议很好", "你越来越厉害了", "真是帮了我大忙",
    "有你在真好", "跟你聊天很开心", "你说话真温柔", "你太耐心了", "谢谢你能理解我",
    "你的回答很有用", "这个方案我喜欢", "完全说到点子上", "你考虑得真周到", "太省心了",
    "你真是个小机灵鬼", "这波操作漂亮", "服了，真厉害", "你比我强", "你脑子真好使",
    "这次总算靠谱了", "回答得又快又好", "你真的很棒", "我给你点个赞", "值得表扬",
    "你这个思路绝了", "干得不错，继续", "真是辛苦你了", "谢谢你一直陪着我", "你真好",
    "你太可爱了", "你的回答让我很安心", "不错不错", "可以啊，厉害",
]

NEGATIVE = [
    "你真讨厌", "烦死了", "别烦我", "不想理你", "气死我了", "太让我失望了", "你太敷衍了",
    "答非所问", "你根本没听懂", "说了跟没说一样", "糊弄我", "别糊弄", "你态度真差",
    "越改越乱", "还不如我自己来", "你说的什么乱七八糟的", "一点用都没有", "真没用",
    "你太不靠谱了", "又搞错了", "能不能认真点", "你这回答真烂", "太差劲了", "退步了",
    "不如原来", "你变了", "你越来越敷衍", "你是不是没看我的问题", "我说了多少遍了",
    "你听不听得懂", "别打官腔", "说人话", "全是废话", "这话太伤人了", "你这样很让人无语",
    "你让我很火大", "我被你气笑了", "一点诚意都没有", "你这叫回答吗", "你根本不在乎",
    "我不想跟你说了", "每次都要重复", "你是不是故意的", "你这事办得不地道", "太失望了",
    "真寒心", "你太让我寒心了", "浪费我时间", "你就是在应付我", "你压根没用心",
    "这种回答别给了", "你怎么这么笨", "你办事真不让人省心", "我不满意", "这答案不行",
    "你的回答让我生气", "太糟糕了", "真让人火大", "你太冷漠了", "不想再问了",
]

COMPASSION = [
    "我好累", "累死了", "压力好大", "心里难受", "好难过", "想哭", "心情很糟", "今天特别倒霉",
    "最近状态很差", "快撑不住了", "有点崩溃", "心里堵得慌", "睡不着", "失眠好几天了",
    "最近很焦虑", "一点精神都没有", "工作压得我喘不过气", "加班到现在", "忙得没吃饭",
    "被领导骂了", "考试没考好", "事情太多了", "我快扛不住了", "情绪很低落", "感觉很无力",
    "好委屈", "头疼得厉害", "身体不舒服", "一个人好孤单", "觉得自己很失败", "什么都做不好",
    "最近很迷茫", "提不起劲", "心里空空的", "今天过得糟透了", "被退回来了", "白忙一天",
    "累到不想说话", "想躺平", "撑不下去了", "心态崩了", "好烦啊", "最近总失眠",
    "压力大到睡不着", "我觉得自己好没用", "我是不是做错了什么", "特别沮丧", "心情跌到谷底",
    "被打击到了", "难受得不行", "最近很丧", "工作不顺心", "生活一团糟", "感觉自己撑不住",
    "好想休息", "忙到崩溃", "心里很不是滋味", "今天很糟糕", "疲惫得不行", "情绪快崩了",
]

NEUTRAL = [
    "帮我看看日志", "明天几点开会", "这个配置怎么改", "把函数改成异步", "我先吃饭",
    "嗯知道了", "好的没问题", "文件发你了", "这个版本有什么区别", "会议室在哪",
    "帮我翻译一下", "列个清单", "字体调大一点", "这个表加一列", "文档在哪", "周几交",
    "我先看看", "晚点再说", "你先把大纲写出来", "这个需求先放着", "网络有点慢", "等五分钟",
    "我下午有空", "周末在家", "先这样吧", "回头聊", "这个链接再发一遍", "格式统一一下",
    "日志我还没看", "接口文档在哪", "怎么调用这个函数", "这个报错是什么意思", "数据库连不上",
    "服务重启一下", "端口是多少", "配置项写在哪", "打包要多久", "测试跑完了吗", "提交了吗",
    "分支切一下", "先把注释补上", "这段删掉", "名字改成小写", "路径对不对", "几点出发",
    "明天见", "好的收到", "我先忙", "稍等", "嗯嗯",
]

# 类内扩写模板：只加语气/人称，不引入别类语义
SARCASM = [
    "我可真是谢谢你了", "好一个贴心小助手", "谢谢您嘞", "你可真行", "算你狠", "行吧你开心就好",
    "厉害厉害，这都能错", "您可真厉害", "真是帮倒忙", "太感谢了，感谢到想打人",
    "您的效率真让我开眼", "辛苦你了呢，越帮越忙", "好家伙，这就是你的水平",
    "不错啊，把事儿办成这样", "您这操作我真是服气", "真棒，棒得我想哭",
    "可以，非常可以，气死我了", "谢谢啊，谢谢你把事情搞砸", "你真是个人才",
    "佩服佩服，服了你了", "您这脑子真是绝了", "真是让我大开眼界",
    "太优秀了，优秀到我无话可说", "很好，非常好，好得我想骂人", "厉害了我的哥",
    "行行行，你说了算", "哟，还会这个呢", "真难得，你居然做对了", "我可真是服了",
    "您真客气", "太谢谢了，下次别了", "牛啊，牛得离谱", "您这波操作我给满分，负分",
    "真行，真行，太行了", "谢谢你的好意，我谢谢您", "好厉害哦，厉害得我头疼",
    "您辛苦了，净给我添乱", "真有你的", "你这份心意我领了，事情还是搞砸了",
    "厉害，一句话把我整不会了",
]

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
    rng = random.Random(SEED)
    texts, labels, groups = [], [], []
    for cls in CLASSES:
        seeds = {"positive": POSITIVE, "negative": NEGATIVE,
                 "compassion": COMPASSION, "neutral": NEUTRAL, "sarcasm": SARCASM}[cls]
        prefixes, suffixes = AUGMENT[cls]
        seen = set()
        for gi, base in enumerate(seeds):
            for _ in range(3):
                text = f"{rng.choice(prefixes)}{base}{rng.choice(suffixes)}".strip()
                if text and text not in seen:
                    seen.add(text)
                    texts.append(text)
                    labels.append(CLASSES.index(cls))
                    groups.append((cls, gi))     # 同一种子的变体必须同侧，否则留出集=自欺欺人
    return texts, np.array(labels, dtype=np.int64), groups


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


def _behaviour(W, b, X, y, threshold):
    """把四分类概率变成引擎的真实行为：neutral 或低置信 → 不给极性。"""
    P = _softmax(X @ W.T + b)
    pred = P.argmax(axis=1)
    conf = P.max(axis=1)
    ok = 0
    for i in range(len(y)):
        label = CLASSES[pred[i]]
        if label in ("neutral", "sarcasm") or conf[i] < threshold:
            label = "neutral"
        ok += int(label == CLASSES[y[i]])
    return ok / len(y)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="occ_linear_head_report.json")
    ap.add_argument("--out", default="occ_linear_head.npz")
    args = ap.parse_args()

    t0 = time.time()
    texts, y, groups = _corpus()
    # 训练语料与 OOD 评测集必须零重叠（评测集不许进训练）
    ood_path = Path(__file__).resolve().parent / "tests" / "ood_cases.json"
    if ood_path.exists():
        ood = {c["text"] for c in json.loads(ood_path.read_text(encoding="utf-8"))["cases"]}
        leak = sorted(set(texts) & ood)
        if leak:
            raise SystemExit(f"训练语料与 OOD 集重叠（数据泄露）: {leak[:5]}")
    print(f"合成语料 {len(texts)} 句（{dict(zip(CLASSES, np.bincount(y).tolist()))}），编码中…")
    X = _embed(texts)
    print(f"编码完成 {X.shape}，用时 {time.time() - t0:.1f}s")

    # 按「种子句」分组切分：同一种子的模板变体不跨侧，留出集才有意义
    rng = np.random.RandomState(SEED)
    uniq = sorted(set(groups))
    rng.shuffle(uniq)
    held = set(uniq[:max(1, int(len(uniq) * 0.15))])
    va = np.array([i for i, g in enumerate(groups) if g in held])
    tr = np.array([i for i, g in enumerate(groups) if g not in held])
    W, b = _train(X[tr], y[tr])

    scored = [(float(th), _behaviour(W, b, X[va], y[va], float(th)))
              for th in np.arange(0.20, 0.961, 0.01)]
    best_acc = max(a for _t, a in scored)
    # 平台取中：合成留出集常常在整个阈值区间都满分，取平台中点比取下界稳（不下探到无脑给分）
    plateau = [t for t, a in scored if a >= best_acc - 0.005]
    best_th = float(plateau[len(plateau) // 2])
    val_pred = _softmax(X[va] @ W.T + b).argmax(axis=1)
    per_class_recall = {
        cls: float((val_pred[y[va] == i] == i).mean()) if (y[va] == i).any() else 0.0
        for i, cls in enumerate(CLASSES)
    }
    print(f"留出集：四分类 acc={float((val_pred == y[va]).mean()):.3f}  "
          f"行为 acc={best_acc:.3f}（阈值 {best_th:.2f}）")
    print("逐类召回：" + "  ".join(f"{k}={v:.2f}" for k, v in per_class_recall.items()))

    # 全量重训（超参固定，阈值已选定），避免浪费留出数据
    W, b = _train(X, y)
    meta = {
        "model": DEFAULT_MODEL, "dim": int(X.shape[1]), "threshold": round(best_th, 3),
        "val_behaviour_acc": round(float(best_acc), 4), "n_train": int(len(y)),
        "per_class_recall": {k: round(v, 4) for k, v in per_class_recall.items()},
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    np.savez(args.out, W=W, b=b, classes=np.array(CLASSES), meta=json.dumps(meta, ensure_ascii=False))
    size = Path(args.out).stat().st_size
    meta["weights_bytes"] = size
    Path(args.report).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {args.out}（{size} 字节）+ {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
