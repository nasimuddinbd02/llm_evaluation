"""
Plug-and-play data ingestion for the RAG pipeline.

Supported input formats
-----------------------
1. Python list of dicts         ingest_from_dicts(docs)
2. JSON file                    ingest_from_json(path)
3. CSV file                     ingest_from_csv(path, title_col, content_col)
4. Directory of .txt files      ingest_from_text_dir(directory)
5. Built-in sample data         ingest_defaults()

All methods normalise input to the canonical document schema before indexing:
    [{"title": str, "content": str}, ...]

Run from project root:
    python -m src.ingestion
"""

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import RAGConfig
from src.retriever import VectorRetriever


class DataIngestion:
    """Loads documents from various sources and indexes them into ChromaDB."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.retriever = VectorRetriever(self.config)

    # ── Public API ────────────────────────────────────────────────────────────

    def ingest_from_dicts(self, documents: list[dict[str, str]]) -> int:
        """
        Ingest documents supplied as a Python list.

        Args:
            documents: [{"title": str, "content": str}, ...]

        Returns:
            Number of chunks stored in the vector store.
        """
        self._validate(documents)
        print(f"Ingesting {len(documents)} document(s) from in-memory list...")
        return self.retriever.load_documents(documents)

    def ingest_from_json(self, file_path: str) -> int:
        """
        Ingest documents from a JSON file.

        Expected JSON shape:
            [{"title": "...", "content": "..."}, ...]

        Args:
            file_path: Path to the JSON file.
        """
        print(f"Ingesting from JSON: {file_path}")
        with open(file_path, encoding="utf-8") as fh:
            documents = json.load(fh)
        if not isinstance(documents, list):
            raise ValueError("JSON file must contain a top-level list of documents.")
        self._validate(documents)
        return self.retriever.load_documents(documents)

    def ingest_from_csv(
        self,
        file_path: str,
        title_col: str = "title",
        content_col: str = "content",
    ) -> int:
        """
        Ingest documents from a CSV file.

        Args:
            file_path:   Path to the CSV file.
            title_col:   Column name for the document title   (default: "title").
            content_col: Column name for the document body    (default: "content").
        """
        print(f"Ingesting from CSV: {file_path}  "
              f"(title_col={title_col!r}, content_col={content_col!r})")
        documents = []
        with open(file_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if title_col not in row or content_col not in row:
                    raise ValueError(
                        f"CSV must have columns {title_col!r} and {content_col!r}. "
                        f"Found: {list(row.keys())}"
                    )
                documents.append({"title": row[title_col], "content": row[content_col]})
        print(f"Loaded {len(documents)} rows from CSV.")
        return self.retriever.load_documents(documents)

    def ingest_from_text_dir(self, directory: str, encoding: str = "utf-8") -> int:
        """
        Ingest every .txt file in a directory as a separate document.
        The file name (without extension) becomes the document title.

        Args:
            directory: Path to the directory containing .txt files.
            encoding:  File encoding (default: "utf-8").
        """
        print(f"Ingesting .txt files from: {directory}")
        documents = []
        for fname in sorted(os.listdir(directory)):
            if not fname.lower().endswith(".txt"):
                continue
            path = os.path.join(directory, fname)
            with open(path, encoding=encoding) as fh:
                content = fh.read()
            title = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ")
            documents.append({"title": title, "content": content})

        if not documents:
            raise FileNotFoundError(f"No .txt files found in {directory!r}.")
        print(f"Found {len(documents)} .txt file(s).")
        return self.retriever.load_documents(documents)

    def ingest_defaults(self) -> int:
        """
        Ingest the built-in sample knowledge base (data/sample_data.py).
        Useful for quick testing without any external data.
        """
        from data.sample_data import SAMPLE_DOCUMENTS
        print(f"Ingesting default sample data ({len(SAMPLE_DOCUMENTS)} documents)...")
        return self.retriever.load_documents(SAMPLE_DOCUMENTS)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _validate(documents: list) -> None:
        if not documents:
            raise ValueError("Document list is empty.")
        bad = [
            i for i, d in enumerate(documents)
            if "title" not in d or "content" not in d
        ]
        if bad:
            raise ValueError(
                f"Documents at indices {bad} are missing 'title' or 'content' keys."
            )


# ── Script entry point ────────────────────────────────────────────────────────

if __name__ == "__main__":
    ingestion = DataIngestion()
    ingestion.ingest_defaults()
