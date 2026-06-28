import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class RAGConfig:
    """
    Single configuration object for the entire RAG pipeline and evaluation suite.
    API keys are loaded from the .env file or the environment — never hardcoded.

    Priority for openai_api_key:
      1. Explicit argument passed to RAGConfig(openai_api_key=...)
      2. OPENAI_API_KEY in environment / .env file
    """

    # ── API ───────────────────────────────────────────────────────────────────
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )

    # ── Models ────────────────────────────────────────────────────────────────
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    judge_model: str = "gpt-4o"

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size: int = 500
    chunk_overlap: int = 50

    # ── Retrieval ─────────────────────────────────────────────────────────────
    top_k: int = 4
    collection_name: str = "rag_demo"

    # ── Paths ─────────────────────────────────────────────────────────────────
    chroma_persist_dir: str = "./chroma_db"
    results_dir: str = "./result"

    # ── Evaluation ────────────────────────────────────────────────────────────
    metric_threshold: float = 0.7

    def __post_init__(self) -> None:
        if not self.openai_api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. "
                "Add it to your .env file:  OPENAI_API_KEY=sk-..."
            )
        os.environ["OPENAI_API_KEY"] = self.openai_api_key

    def __repr__(self) -> str:
        masked = self.openai_api_key[:12] + "..." if self.openai_api_key else "NOT SET"
        return (
            f"RAGConfig("
            f"llm_model={self.llm_model!r}, "
            f"judge_model={self.judge_model!r}, "
            f"embedding_model={self.embedding_model!r}, "
            f"chunk_size={self.chunk_size}, "
            f"top_k={self.top_k}, "
            f"openai_api_key={masked!r})"
        )
