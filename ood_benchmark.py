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
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

import occ_engine_demo as E  # noqa: E402
from semantic_polarity import ANCHORS  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "tests" / "ood_cases.json"
# v3 留出集（2026-12-05 重切）：v2 在 12-04 的修复中被反复做过错误分析，不再是干净留出集。
HOLDOUT_PATH = Path(__file__).resolve().parent / "tests" / "ood_holdout.json"
DATASETS = {"regression": CASES_PATH, "holdout": HOLDOUT_PATH}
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


_CLAUSE_SPLIT = re.compile(r"[，,。！？!?；;、\s]+")


def _clauses(text: str, min_len: int = 3) -> list:
    """按标点/空白切子句；短于 min_len 的碎片（「你」「好」）不参与重叠判定。"""
    return [c for c in _CLAUSE_SPLIT.split(text or "") if len(c) >= min_len]


def _clause_overlap(a_texts, b_texts, min_len: int = 3) -> list:
    """两组文本的子句级重叠：a 的子句 ⊂ b 的原句/子句，或反过来。返回 [(b 句, a 子句), ...]。"""
    bad, seen = [], set()
    for b in b_texts:
        b_clauses = _clauses(b, min_len)
        for a in a_texts:
            for ca in _clauses(a, min_len):
                if ca in b or any(cb in ca for cb in b_clauses):
                    if (b, ca) not in seen:          # 训练语料同一子句有几十个扩写变体，只记一次
                        seen.add((b, ca))
                        bad.append((b, ca))
                    break
    return bad


def strict_overlaps(cases: List[Dict[str, str]]) -> Dict[str, list]:
    """v3 留出集的三道泄露校验（全部子句级）。三个列表都为空才算零泄露。

    anchors    与 semantic_polarity.ANCHORS 的子句重叠（v2 只查原句，漏了 5 句子句重叠）
    training   与线性头训练语料的子句重叠：合成语料（种子 × 扩写前后缀）逐句切子句
    regression 与 v2 回归集的长子串重叠（留出集必须是没被看过的新句子）
    """
    texts = [c["text"] for c in cases]
    anchor_texts = [a for cls in ANCHORS for a in ANCHORS[cls]]
    out = {"anchors": _clause_overlap(anchor_texts, texts), "training": [], "regression": []}
    try:
        import train_linear_head as T  # noqa: PLC0415
        corpus, _labels, _groups = T._corpus()
        out["training"] = _clause_overlap(corpus, texts)
    except ImportError:                # 没有 numpy 的环境跑不了训练脚本
        out["training"] = []
    if CASES_PATH.exists():
        out["regression"] = _clause_overlap([c["text"] for c in load_cases(CASES_PATH)], texts,
                                            min_len=5)
    return out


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
    ap.add_argument("--dataset", default="regression", choices=tuple(DATASETS),
                    help="regression=v2 的 164 句（被看过，回归下限）；holdout=v3 的 164 句（干净留出集）")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--show-errors", action="store_true")
    args = ap.parse_args(argv)

    cases = load_cases(DATASETS[args.dataset])
    overlaps = anchor_overlaps(cases)
    if overlaps:
        raise SystemExit(f"OOD 集与 ANCHORS 重叠（数据泄露）: {overlaps[:5]}")
    train_leaks = training_overlaps(cases)
    if train_leaks:
        raise SystemExit(f"OOD 集与线性头训练语料重叠（数据泄露）: {train_leaks[:5]}")
    if args.dataset == "holdout":
        strict = strict_overlaps(cases)
        for name, leaks in strict.items():
            if leaks:
                raise SystemExit(f"留出集与 {name} 子句级重叠（数据泄露）: {leaks[:5]}")
    analyze = build_analyze(args.backend)
    title = f"数据集={args.dataset}"          # _fmt 会追加（n=…）
    title += " 关键词层（第一层）" if args.backend == "keyword" else f" 双层判定 · 语义层={args.backend}"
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
