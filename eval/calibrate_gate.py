"""
门控阈值校准脚本

对正/负样本各跑一次 retrieve_with_gate，导出分数分布，并给出建议阈值：

  python eval/calibrate_gate.py

判定约束:
  - 正样本误拒率 <= 5%
  - 在该约束下最大化负样本拒答召回率
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

RESULT_DIR = Path(_PROJECT_ROOT) / "eval" / "results"
MAX_FALSE_REFUSAL = 0.05


def _load(path: Path) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _percentiles(values: list) -> dict:
    if not values:
        return {"min": None, "p50": None, "p90": None, "max": None}
    ordered = sorted(values)
    n = len(ordered)

    def pick(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return round(ordered[idx], 4)

    return {
        "min": round(ordered[0], 4),
        "p50": pick(0.5),
        "p90": pick(0.9),
        "max": round(ordered[-1], 4),
    }


def _best_threshold(samples: list, key: str) -> dict:
    """单阈值扫描：samples = [(label, score)]"""
    candidates = sorted({score for _, score in samples})
    best = None
    for threshold in candidates:
        false_refusals = sum(
            1 for label, score in samples if label == "positive" and score < threshold
        )
        refusals = sum(1 for label, score in samples if label == "negative" and score < threshold)
        pos_total = sum(1 for label, _ in samples if label == "positive")
        neg_total = sum(1 for label, _ in samples if label == "negative")
        if pos_total == 0 or neg_total == 0:
            continue
        false_rate = false_refusals / pos_total
        if false_rate > MAX_FALSE_REFUSAL:
            continue
        recall = refusals / neg_total
        candidate = {
            "threshold": round(threshold, 4),
            "false_refusal_rate": round(false_rate, 4),
            "refusal_recall": round(recall, 4),
            "key": key,
        }
        if best is None or (candidate["refusal_recall"], -candidate["false_refusal_rate"]) > (
            best["refusal_recall"],
            -best["false_refusal_rate"],
        ):
            best = candidate
    return best or {"key": key, "message": "无满足约束的阈值（样本不足或分布重叠）"}


def _best_dense_rrf(samples: list) -> dict:
    """双阈值网格扫描（dense AND rrf）"""
    best = None
    for dense_t in [round(0.20 + i * 0.05, 2) for i in range(10)]:
        for rrf_t in [round(0.005 + i * 0.0025, 4) for i in range(11)]:
            false_refusals = 0
            pos_total = 0
            refusals = 0
            neg_total = 0
            for label, dense, rrf in samples:
                passed = dense >= dense_t and rrf >= rrf_t
                if label == "positive":
                    pos_total += 1
                    if not passed:
                        false_refusals += 1
                else:
                    neg_total += 1
                    if not passed:
                        refusals += 1
            if not pos_total or not neg_total:
                continue
            false_rate = false_refusals / pos_total
            if false_rate > MAX_FALSE_REFUSAL:
                continue
            recall = refusals / neg_total
            candidate = {
                "min_dense": dense_t,
                "min_rrf": rrf_t,
                "false_refusal_rate": round(false_rate, 4),
                "refusal_recall": round(recall, 4),
            }
            if best is None or (candidate["refusal_recall"], -candidate["false_refusal_rate"]) > (
                best["refusal_recall"],
                -best["false_refusal_rate"],
            ):
                best = candidate
    return best or {"message": "无满足约束的组合"}


def main() -> None:
    parser = argparse.ArgumentParser(description="门控阈值校准")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    from src.service.vector_store import VectorStoreManager

    vs = VectorStoreManager()
    if vs.vector_store is None:
        raise SystemExit("❌ 未找到可用索引，请先完成建库")

    positives = _load(Path(_PROJECT_ROOT) / "eval" / "golden_set.jsonl")
    negatives = _load(Path(_PROJECT_ROOT) / "eval" / "negative_set.jsonl")

    rows = []
    for label, items in (("positive", positives), ("negative", negatives)):
        for item in items:
            outcome = vs.retrieve_with_gate(item["question"])
            rows.append(
                {
                    "id": item["id"],
                    "label": label,
                    "question": item["question"],
                    "dense_top": outcome.dense_top,
                    "rrf_top": outcome.rrf_top,
                    "ce_top": outcome.ce_top,
                    "passed_now": outcome.passed,
                    "reason": outcome.reason,
                }
            )

    ce_samples = [(r["label"], r["ce_top"]) for r in rows if r["ce_top"] is not None]
    plain_samples = [
        (r["label"], r["dense_top"], r["rrf_top"]) for r in rows if r["ce_top"] is None
    ]

    suggestions = {
        "retrieval_min_ce_score": _best_threshold(ce_samples, "ce_top") if ce_samples else None,
        "dense_rrf": _best_dense_rrf(plain_samples) if plain_samples else None,
    }

    distributions = {
        "ce_top": {
            "positive": _percentiles(
                [r["ce_top"] for r in rows if r["label"] == "positive" and r["ce_top"] is not None]
            ),
            "negative": _percentiles(
                [r["ce_top"] for r in rows if r["label"] == "negative" and r["ce_top"] is not None]
            ),
        },
        "dense_top": {
            "positive": _percentiles([r["dense_top"] for r in rows if r["label"] == "positive"]),
            "negative": _percentiles([r["dense_top"] for r in rows if r["label"] == "negative"]),
        },
        "rrf_top": {
            "positive": _percentiles([r["rrf_top"] for r in rows if r["label"] == "positive"]),
            "negative": _percentiles([r["rrf_top"] for r in rows if r["label"] == "negative"]),
        },
    }

    result = {
        "generated_at": datetime.now().isoformat(),
        "constraint": {"max_false_refusal": MAX_FALSE_REFUSAL},
        "sample_count": {"positive": len(positives), "negative": len(negatives)},
        "distributions": distributions,
        "suggestions": suggestions,
        "rows": rows,
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    output = args.output or str(
        RESULT_DIR / f"gate_calibration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("===== 分数分布 =====")
    for key, dist in distributions.items():
        print(f"{key}: positive={dist['positive']} negative={dist['negative']}")
    print("\n===== 建议阈值 =====")
    print(json.dumps(suggestions, ensure_ascii=False, indent=2))
    print(f"\n结果已写入: {output}")


if __name__ == "__main__":
    main()
