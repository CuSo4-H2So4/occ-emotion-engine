#!/usr/bin/env python3
"""ood_benchmark.py — 零泄露 OOD 评测（关键词层 vs 双层 vs 线性分类头）。

为什么单独建：README / COMPARE_LINES 以前直接拿 ANCHORS 原句测语义层
（「你让我很心寒」→ 1.00），那是自我相似度，不是泛化能力。本评测集是
150 句真实口语改写，与 ANCHORS 零原句重叠，与线性头的合成训练语料零重叠
（原句相同或互为子串都算泄露；两道校验在载入时强制执行）。

用法：
    python3 ood_benchmark.py                 # 双层（anchors 语义层）
    python3 ood_benchmark.py --backend keyword
    python3 ood_benchmark.py --backend linear
    python3 ood_benchmark.py --json          # 机器可读（不含逐句明细）

指标：
    acc            四分类（含 neutral）总体准确率
    P/R/F1         逐类 precision/recall/F1（macro 平均）
    FP_rate        中性/反讽/技术吐槽里被误判成正向的比例（最伤关系的那类错）
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

import occ_engine_demo as E  # noqa: E402
from semantic_polarity import ANCHORS  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "tests" / "ood_cases.json"
LABELS = ("positive", "negative", "compassion", "neutral")


def load_cases(path: Path = CASES_PATH) -> List[Dict[str, str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["cases"]


def anchor_overlaps(cases: List[Dict[str, str]]) -> List[tuple]:
    """返回与 ANCHORS 有重叠的用例（原句相同 / 互相包含都算泄露）。"""
    anchors = [a for cls in ANCHORS for a in ANCHORS[cls]]
    bad = []
    for case in cases:
        text = case["text"]
        for anchor in anchors:
            if text == anchor or text in anchor or anchor in text:
                bad.append((text, anchor))
                break
    return bad


def training_overlaps(cases: List[Dict[str, str]]) -> List[tuple]:
    """返回与线性头合成训练语料（train_linear_head.py）重叠的用例；空列表 = 零重叠。"""
    try:
        import train_linear_head as T  # noqa: PLC0415
    except ImportError:                # 没有 numpy 的环境跑不了训练脚本
        return []
    texts, _labels, _groups = T._corpus()
    return T.corpus_leaks(texts, [c["text"] for c in cases])


def predicted_label(result) -> str:
    if result.polarity > 0:
        return "positive"
    if result.polarity < 0:
        return "compassion" if result.is_compassion else "negative"
    return "neutral"


def evaluate(analyze, cases: List[Dict[str, str]]) -> Dict[str, Any]:
    rows = []
    for case in cases:
        t0 = time.perf_counter()
        result = analyze(case["text"])
        dt = (time.perf_counter() - t0) * 1000.0
        pred = predicted_label(result)
        rows.append({
            "text": case["text"], "tag": case["tag"], "expected": case["expected"],
            "predicted": pred, "polarity": round(result.polarity, 3),
            "compassion": bool(result.is_compassion), "layer": result.layer,
            "ms": dt,
        })

    acc = sum(r["predicted"] == r["expected"] for r in rows) / len(rows)
    per_class = {}
    for label in LABELS:
        tp = sum(r["expected"] == label and r["predicted"] == label for r in rows)
        fp = sum(r["expected"] != label and r["predicted"] == label for r in rows)
        fn = sum(r["expected"] == label and r["predicted"] != label for r in rows)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[label] = {"precision": prec, "recall": rec, "f1": f1,
                            "support": tp + fn}
    neutrals = [r for r in rows if r["expected"] == "neutral"]
    fp_rate = (sum(r["predicted"] == "positive" for r in neutrals) / len(neutrals)
               if neutrals else 0.0)
    per_tag = {}
    for tag in sorted({r["tag"] for r in rows}):
        sub = [r for r in rows if r["tag"] == tag]
        per_tag[tag] = {
            "n": len(sub),
            "acc": sum(r["predicted"] == r["expected"] for r in sub) / len(sub),
            "positive_fp": sum(r["predicted"] == "positive" and r["expected"] != "positive"
                               for r in sub) / len(sub),
        }
    lat = sorted(r["ms"] for r in rows)
    return {
        "n": len(rows),
        "accuracy": acc,
        "macro_f1": sum(per_class[l]["f1"] for l in LABELS) / len(LABELS),
        "per_class": per_class,
        "per_tag": per_tag,
        "neutral_fp_rate": fp_rate,
        "latency_ms": {"p50": statistics.median(lat), "p99": lat[int(len(lat) * 0.99) - 1]},
        "rows": rows,
    }


def _fmt(report: Dict[str, Any], title: str) -> str:
    out = [f"\n=== {title}（n={report['n']}）===",
           f"acc={report['accuracy']:.3f}  macro-F1={report['macro_f1']:.3f}  "
           f"中性误判为正={report['neutral_fp_rate']:.3f}  "
           f"p50={report['latency_ms']['p50']:.1f}ms p99={report['latency_ms']['p99']:.1f}ms",
           f"{'类':<12}{'P':>7}{'R':>7}{'F1':>7}{'n':>5}"]
    for label in LABELS:
        m = report["per_class"][label]
        out.append(f"{label:<12}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1']:>7.3f}{m['support']:>5}")
    out.append("分类别：")
    for tag, m in report["per_tag"].items():
        out.append(f"  {tag:<16} acc={m['acc']:.3f} 正判误报={m['positive_fp']:.3f} (n={m['n']})")
    return "\n".join(out)


def build_analyze(backend: str):
    if backend == "keyword":
        return lambda text: E.analyze_polarity(text, semantic=False)
    if backend == "linear":
        from linear_polarity import LinearPolarity
        layer = LinearPolarity()
        return lambda text: E.analyze_polarity(text, semantic=layer)
    if backend == "anchors":
        # 显式构造锚点层：不能走 get_semantic_layer()，那里默认 auto 会挑线性头
        from semantic_polarity import SemanticPolarity, build_vocabulary
        layer = SemanticPolarity(build_vocabulary())
    else:
        E.reset_semantic_layer()
        layer = E.get_semantic_layer()
    if layer is None:
        raise SystemExit("语义层不可用（需要 fastembed + 本地 bge 模型）")
    return lambda text: E.analyze_polarity(text, semantic=layer)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="anchors", choices=("anchors", "linear", "keyword"))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--show-errors", action="store_true")
    args = ap.parse_args(argv)

    cases = load_cases()
    overlaps = anchor_overlaps(cases)
    if overlaps:
        raise SystemExit(f"OOD 集与 ANCHORS 重叠（数据泄露）: {overlaps[:5]}")
    train_leaks = training_overlaps(cases)
    if train_leaks:
        raise SystemExit(f"OOD 集与线性头训练语料重叠（数据泄露）: {train_leaks[:5]}")
    analyze = build_analyze(args.backend)
    title = "关键词层（第一层）" if args.backend == "keyword" else f"双层判定 · 语义层={args.backend}"
    report = evaluate(analyze, cases)
    if args.json:
        print(json.dumps({k: v for k, v in report.items() if k != "rows"},
                         ensure_ascii=False, indent=2))
    else:
        print(_fmt(report, title))
        if args.show_errors:
            print("\n判错的句子：")
            for r in report["rows"]:
                if r["predicted"] != r["expected"]:
                    print(f"  [{r['tag']}] {r['text']} → {r['predicted']}({r['polarity']:+.2f}) "
                          f"期望 {r['expected']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
