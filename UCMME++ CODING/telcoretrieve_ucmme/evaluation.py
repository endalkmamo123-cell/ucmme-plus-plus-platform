"""Reproducible information-retrieval metrics and benchmark helpers."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .core import RAGPipeline, RAGResult


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("Each benchmark example must contain at least one relevant document id")
    if k < 1:
        raise ValueError("k must be positive")
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def mean_reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("Each benchmark example must contain at least one relevant document id")
    return next((1.0 / rank for rank, doc_id in enumerate(ranked_ids, 1) if doc_id in relevant), 0.0)


def evaluate_rankings(examples: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if not examples:
        raise ValueError("Cannot evaluate an empty benchmark")
    recall5: list[float] = []
    recall10: list[float] = []
    mrr: list[float] = []
    precision5: list[float] = []
    latencies: list[float] = []
    context_tokens: list[float] = []
    for example in examples:
        ranked = [str(value) for value in example["ranked_doc_ids"]]
        relevant = [str(value) for value in example["relevant_doc_ids"]]
        recall5.append(recall_at_k(ranked, relevant, 5))
        recall10.append(recall_at_k(ranked, relevant, 10))
        mrr.append(mean_reciprocal_rank(ranked, relevant))
        precision5.append(len(set(ranked[:5]) & set(relevant)) / min(5, len(ranked)) if ranked else 0.0)
        latencies.append(float(example.get("latency_ms", 0.0)))
        context_tokens.append(float(example.get("context_tokens", 0.0)))
    return {
        "examples": float(len(examples)),
        "recall@5": statistics.fmean(recall5),
        "recall@10": statistics.fmean(recall10),
        "mrr": statistics.fmean(mrr),
        "precision@5": statistics.fmean(precision5),
        "mean_latency_ms": statistics.fmean(latencies),
        "mean_context_tokens": statistics.fmean(context_tokens),
    }


def benchmark(
    pipeline: RAGPipeline,
    rows: Sequence[Mapping[str, Any]],
    use_compression: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    if not rows:
        raise ValueError("Benchmark dataset is empty")
    results: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        query = row.get("query", row.get("question"))
        relevant = row.get("relevant_doc_ids")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Benchmark row {index + 1} needs a non-empty query/question")
        if not isinstance(relevant, list) or not relevant:
            raise ValueError(f"Benchmark row {index + 1} needs a non-empty relevant_doc_ids list")
        result: RAGResult = pipeline.query(query, top_k=10, use_compression=use_compression)
        results.append({
            "query": query,
            "relevant_doc_ids": [str(value) for value in relevant],
            "ranked_doc_ids": list(dict.fromkeys(hit.citation_id for hit in result.hits)),
            "confidence": result.confidence["confidence"],
            "uncertainty": result.confidence["uncertainty"],
            "latency_ms": result.latency_ms,
            "context_tokens": result.token_count,
            "retrieval_attempts": result.retrieval_attempts,
        })
    return results, evaluate_rankings(results)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid benchmark JSONL on line {line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Benchmark row {line_number} must be a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"Benchmark dataset is empty: {path}")
    return rows


def write_results(path: str | Path, records: Sequence[Mapping[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".csv":
        if not records:
            raise ValueError("Cannot write an empty CSV result")
        fieldnames = list(dict.fromkeys(key for record in records for key in record))
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
    else:
        output.write_text(json.dumps(list(records), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
