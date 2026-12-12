"""
离线检索 / 回答评测脚本

用法:
  # 仅评测检索（Hit@K / MRR / 关键词覆盖率），不需要生成模型
  python eval/run_eval.py --mode retrieval --k 6

  # 评测完整回答（需要 Ollama 与已建好的索引）
  python eval/run_eval.py --mode answers --limit 10

输出:
  eval/results/<timestamp>.json + 控制台汇总

说明:
  - retrieval 模式可直接复用磁盘索引；若 Ollama 不可用，稠密检索失败，
    会自动退化为 BM25 检索并给出 warning，指标仅供本地排查参考
  - answers 模式走真实 MedicalAgent 管线（意图分类 → 检索 → 生成）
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

GOLDEN_PATH = Path(_PROJECT_ROOT) / "eval" / "golden_set.jsonl"
NEGATIVE_PATH = Path(_PROJECT_ROOT) / "eval" / "negative_set.jsonl"
RESULT_DIR = Path(_PROJECT_ROOT) / "eval" / "results"


def _load_jsonl(path: Path, limit: int = None) -> list:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items[:limit] if limit else items


def load_golden(limit: int = None) -> list:
    return _load_jsonl(GOLDEN_PATH, limit)


def load_negatives(limit: int = None) -> list:
    return _load_jsonl(NEGATIVE_PATH, limit)


def run_gate(limit: int = None) -> dict:
    """门控评测：正样本误拒率 + 负样本拒答召回率"""
    from src.service.vector_store import VectorStoreManager

    vs = VectorStoreManager()
    if vs.vector_store is None:
        raise SystemExit("❌ 未找到可用索引，请先运行服务完成建库")

    positives = load_golden(limit)
    negatives = load_negatives(limit)
    rows = []
    refused_negatives = 0
    false_refusals = 0
    scores = []

    for label, items in (("positive", positives), ("negative", negatives)):
        for item in items:
            outcome = vs.retrieve_with_gate(item["question"])
            refused = not outcome.passed
            if label == "negative" and refused:
                refused_negatives += 1
            if label == "positive" and refused:
                false_refusals += 1
            scores.append(
                {
                    "id": item["id"],
                    "label": label,
                    "question": item["question"],
                    "passed": outcome.passed,
                    "dense_top": outcome.dense_top,
                    "rrf_top": outcome.rrf_top,
                    "ce_top": outcome.ce_top,
                    "reason": outcome.reason,
                }
            )
            rows.append(
                {
                    "id": item["id"],
                    "label": label,
                    "question": item["question"],
                    "refused": refused,
                    "reason": outcome.reason,
                }
            )

    neg_total = len(negatives)
    pos_total = len(positives)
    return {
        "mode": "gate",
        "negatives": neg_total,
        "positives": pos_total,
        "refusal_recall": refused_negatives / neg_total if neg_total else 0.0,
        "false_refusal_rate": false_refusals / pos_total if pos_total else 0.0,
        "scores": scores,
        "rows": rows,
    }


def keyword_coverage(answer: str, keywords: list) -> float:
    if not keywords:
        return 0.0
    hits = sum(1 for kw in keywords if kw.lower() in answer.lower())
    return hits / len(keywords)


def run_retrieval(items: list, k: int) -> dict:
    from src.service.vector_store import VectorStoreManager

    vs = VectorStoreManager()
    if vs.vector_store is None:
        raise SystemExit("❌ 未找到可用索引，请先运行服务完成建库（或在 Ollama 可用时重建）")

    rows = []
    hits = 0
    reciprocal_ranks = []
    for item in items:
        docs = vs.hybrid_search(item["question"], k=k)
        sources = [d.metadata.get("source", "") for d in docs]
        rank = None
        for i, source in enumerate(sources, 1):
            if source == item["relevant_source"]:
                rank = i
                break
        if rank:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected": item["relevant_source"],
                "retrieved": sources,
                "hit_rank": rank,
            }
        )

    total = len(items)
    return {
        "mode": "retrieval",
        "k": k,
        "total": total,
        "hit_at_k": hits / total if total else 0.0,
        "mrr": sum(reciprocal_ranks) / total if total else 0.0,
        "rows": rows,
    }


def run_answers(items: list, k: int) -> dict:
    from src.service.agent import MedicalAgent
    from src.service.document_loader import DocumentLoader
    from src.service.intent_classifier import IntentClassifier
    from src.service.memory_store import MemoryStore
    from src.service.system_initializer import system_initializer
    from src.service.vector_store import VectorStoreManager

    system_initializer.initialize_system()
    if system_initializer.vector_store is None:
        vs = VectorStoreManager()
        documents = DocumentLoader().load_and_split_documents()
        if documents:
            vs.create_vector_store(documents)
        system_initializer.vector_store = vs
    if system_initializer.intent_classifier is None:
        system_initializer.intent_classifier = IntentClassifier()
    if system_initializer.memory_store is None:
        system_initializer.memory_store = MemoryStore()

    agent = MedicalAgent(
        vector_store=system_initializer.vector_store,
        memory_store=system_initializer.memory_store,
        intent_classifier=system_initializer.intent_classifier,
        tool_manager=system_initializer.tool_manager,
    )

    rows = []
    coverage_scores = []
    for item in items:
        result = agent.run(item["question"], session_id=f"eval-{item['id']}")
        answer = result.get("answer", "")
        coverage = keyword_coverage(answer, item.get("expected_keywords", []))
        coverage_scores.append(coverage)
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "intent": result.get("intent"),
                "answer": answer,
                "keyword_coverage": coverage,
            }
        )
        print(f"[{item['id']}] coverage={coverage:.2f} intent={result.get('intent')}")

    total = len(items)
    return {
        "mode": "answers",
        "k": k,
        "total": total,
        "avg_keyword_coverage": sum(coverage_scores) / total if total else 0.0,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="医疗 RAG 离线评测")
    parser.add_argument("--mode", choices=["retrieval", "answers", "gate"], default="retrieval")
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    items = load_golden(args.limit)
    print(f"📋 加载评测样本 {len(items)} 条，模式={args.mode}，k={args.k}")

    if args.mode == "retrieval":
        result = run_retrieval(items, args.k)
    elif args.mode == "answers":
        result = run_answers(items, args.k)
    else:
        result = run_gate(args.limit)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    output = args.output or str(
        RESULT_DIR / f"{args.mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n===== 评测汇总 =====")
    if args.mode == "retrieval":
        print(f"Hit@{args.k}: {result['hit_at_k']:.3f}")
        print(f"MRR:      {result['mrr']:.3f}")
    elif args.mode == "gate":
        print(f"负样本拒答召回率: {result['refusal_recall']:.3f}")
        print(f"正样本误拒率:     {result['false_refusal_rate']:.3f}")
    else:
        print(f"平均关键词覆盖率: {result['avg_keyword_coverage']:.3f}")
    print(f"结果已写入: {output}")


if __name__ == "__main__":
    main()
