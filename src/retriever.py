import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import RAGConfig


class VectorRetriever:
    """Handles document ingestion into ChromaDB and similarity-based retrieval."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.embeddings = OpenAIEmbeddings(model=self.config.embedding_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._vectorstore: Chroma | None = None
        self._retriever = None

    def load_documents(self, documents: list[dict[str, str]]) -> int:
        """
        Chunk, embed, and persist documents to ChromaDB.

        Args:
            documents: [{"title": str, "content": str}, ...]

        Returns:
            Number of chunks stored.
        """
        lc_docs = [
            Document(
                page_content=doc["content"].strip(),
                metadata={"title": doc.get("title", "")},
            )
            for doc in documents
        ]
        chunks = self.text_splitter.split_documents(lc_docs)
        print(f"Chunking: {len(lc_docs)} docs -> {len(chunks)} chunks")

        self._vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name=self.config.collection_name,
            persist_directory=self.config.chroma_persist_dir,
        )
        self._retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.config.top_k},
        )
        print(f"Vector store ready ({len(chunks)} chunks persisted)")
        return len(chunks)

    def retrieve(self, query: str) -> list[str]:
        """
        Return top-k context strings from ChromaDB.
        Loads from the persisted store if not already in memory.
        """
        if self._retriever is None:
            self._load_persisted_store()
        docs = self._retriever.invoke(query)
        return [doc.page_content for doc in docs]

    def _load_persisted_store(self) -> None:
        self._vectorstore = Chroma(
            collection_name=self.config.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.config.chroma_persist_dir,
        )
        self._retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.config.top_k},
        )
