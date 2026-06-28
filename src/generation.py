import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from src.config import RAGConfig

_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful AI assistant. Answer the question based ONLY on the provided context.
If the context doesn't contain enough information, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""
)


class LLMGenerator:
    """Generates answers from retrieved contexts using an LLM."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.llm = ChatOpenAI(model=self.config.llm_model, temperature=0)
        self._chain = _PROMPT | self.llm | StrOutputParser()

    def generate(self, question: str, contexts: list[str]) -> str:
        """
        Generate an answer grounded in the supplied contexts.

        Args:
            question: The user's question.
            contexts: Retrieved text chunks used as context.

        Returns:
            Generated answer string.
        """
        context_str = "\n\n---\n\n".join(contexts)
        return self._chain.invoke({"context": context_str, "question": question})
