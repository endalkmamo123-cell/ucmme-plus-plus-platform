"""Run a telecom RAG query or a JSONL retrieval benchmark."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import random
from pathlib import Path
from typing import Any

from .core import RAGPipeline, SentenceTransformerEmbedder, chunk_documents, load_documents
from .evaluation import benchmark, load_jsonl, write_results


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", required=True, help="A .txt/.md file, directory, or JSONL document file")
    parser.add_argument("--query", help="Question to retrieve evidence for")
    parser.add_argument("--benchmark", help="JSONL rows with query and relevant_doc_ids")
    parser.add_argument("--config", help="Optional JSON config with retrieval component settings")
    parser.add_argument("--output", help="Write query output or benchmark records (.json or .csv)")
    parser.add_argument("--dense-model", help="Optional sentence-transformers model name")
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--chunk-overlap", type=int, default=160)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if args.query and args.benchmark:
        raise SystemExit("Choose either --query or --benchmark, not both")
    if not args.query and not args.benchmark:
        raise SystemExit("Provide --query or --benchmark")
    if args.top_k < 1:
        raise SystemExit("--top-k must be positive")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    random.seed(args.seed)
    config: dict[str, Any] = {}
    if args.config:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Config must be a JSON object")
    documents = chunk_documents(
        load_documents(args.docs),
        chunk_size=args.chunk_size,
        overlap=args.chunk_overlap,
    )
    retrievers = config.get("retrievers", ["bm25", "metadata"])
    if not isinstance(retrievers, list):
        raise ValueError("Config 'retrievers' must be a JSON array")
    dense_model = args.dense_model or config.get("dense_model")
    embedder = SentenceTransformerEmbedder(dense_model) if "dense" in retrievers and dense_model else None
    pipeline = RAGPipeline(
        documents,
        dense_embedder=embedder,
        confidence_threshold=float(config.get("confidence_threshold", 0.7)),
        fusion_method=str(config.get("fusion_method", "rrf")),
        retrievers=retrievers,
        use_controller=bool(config.get("use_controller", True)),
        use_reranker=bool(config.get("use_reranker", True)),
        query_expansion=bool(config.get("query_expansion", False)),
    )

    if args.benchmark:
        records, metrics = benchmark(
            pipeline,
            load_jsonl(args.benchmark),
            use_compression=bool(config.get("use_compression", True)),
        )
        metadata = {
            "experiment_id": config.get("experiment_id", "custom"),
            "seed": args.seed,
            "retrievers": retrievers,
            "fusion_method": pipeline.fusion_method,
            "reranker": pipeline.use_reranker,
            "controller": pipeline.use_controller,
            "compression": bool(config.get("use_compression", True)),
            "query_expansion": pipeline.query_expansion,
            "dataset_version": config.get("dataset_version", "unspecified"),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dense_model": dense_model,
            "metrics": metrics,
        }
        if args.output:
            write_results(args.output, records)
            Path(args.output).with_suffix(".metrics.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(metadata, indent=2))
        return

    result = pipeline.query(
        args.query,
        top_k=args.top_k,
        use_compression=bool(config.get("use_compression", True)),
    )
    record = {
        "query": result.query,
        "query_type": result.analysis.query_type,
        "confidence": dict(result.confidence),
        "citation_validation": dict(result.citation_validation),
        "abstained": result.abstained,
        "retrieval_attempts": result.retrieval_attempts,
        "answer": result.answer,
        "evidence": [
            {"citation": hit.citation_id, "score": hit.score, "text": hit.document.text}
            for hit in result.hits
        ],
        "prompt": result.prompt,
        "latency_ms": result.latency_ms,
        "context_tokens": result.token_count,
    }
    if args.output:
        write_results(args.output, [record])
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
