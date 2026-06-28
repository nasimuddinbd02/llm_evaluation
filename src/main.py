"""
End-to-end demo: configure, ingest, retrieve.

Run from the project root:
    python -m src.main
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import RAGConfig
from src.ingestion import DataIngestion
from src.pipeline import RAGPipeline


def main() -> None:
    # ── 1. Configure ──────────────────────────────────────────────────────────
    config = RAGConfig(
        llm_model="gpt-4o-mini",
        judge_model="gpt-4o",
        chunk_size=500,
        top_k=4,
    )
    print(config)

    # ── 2. Ingest ─────────────────────────────────────────────────────────────
    ingestion = DataIngestion(config)

    # Option A: built-in sample knowledge base
    ingestion.ingest_defaults()

    # Option B: bring your own data (uncomment one):
    #
    # ingestion.ingest_from_dicts([
    #     {"title": "My Doc", "content": "Content goes here..."},
    # ])
    #
    # ingestion.ingest_from_json("my_documents.json")
    #
    # ingestion.ingest_from_csv("my_docs.csv", title_col="name", content_col="text")
    #
    # ingestion.ingest_from_text_dir("./my_documents/")

    # ── 3. Quick query test ───────────────────────────────────────────────────
    pipeline = RAGPipeline(config)
    result = pipeline.query("What is RAG and how does it work?")

    print(f"\nQuestion : {result['question']}")
    print(f"Answer   : {result['answer'][:300]}...")
    print("\nRun ragas/evaluation.py or deepeval/evaluation.py to evaluate.")


if __name__ == "__main__":
    main()
