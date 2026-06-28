import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import RAGConfig
from src.generation import LLMGenerator
from src.retriever import VectorRetriever


class RAGPipeline:
    """
    Full RAG pipeline: composes VectorRetriever and LLMGenerator.

    This is the primary entry point for running queries and evaluations.
    For document ingestion use DataIngestion (src/ingestion.py) directly.
    """

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.retriever = VectorRetriever(self.config)
        self.generator = LLMGenerator(self.config)
        print(
            f"RAG Pipeline ready  |  llm={self.config.llm_model}  "
            f"embed={self.config.embedding_model}  top_k={self.config.top_k}"
        )

    def load_documents(self, documents: list[dict[str, str]]) -> int:
        """Delegate to VectorRetriever.load_documents()."""
        return self.retriever.load_documents(documents)

    def retrieve(self, query: str) -> list[str]:
        """Delegate to VectorRetriever.retrieve()."""
        return self.retriever.retrieve(query)

    def generate(self, question: str, contexts: list[str]) -> str:
        """Delegate to LLMGenerator.generate()."""
        return self.generator.generate(question, contexts)

    def query(self, question: str) -> dict[str, object]:
        """
        Run the full RAG pipeline for one question.

        Returns:
            {"question": str, "contexts": list[str], "answer": str}
        """
        contexts = self.retrieve(question)
        answer = self.generate(question, contexts)
        return {"question": question, "contexts": contexts, "answer": answer}
