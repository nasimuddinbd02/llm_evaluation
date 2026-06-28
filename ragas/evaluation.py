"""
RAGAS evaluation suite.

Supported ground-truth input formats
-------------------------------------
1. Python list of dicts     evaluator.evaluate(ground_truth)
2. JSON file                evaluator.evaluate_from_json(path)
3. CSV file                 evaluator.evaluate_from_csv(path, q_col, gt_col)
4. Built-in ground truth    evaluator.evaluate_defaults()

Ground-truth schema:
    [{"question": str, "ground_truth": str}, ...]

Run from project root:
    python ragas/evaluation.py
"""

import csv
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.embeddings.base import LangchainEmbeddingsWrapper
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    answer_similarity,
    context_precision,
    context_recall,
    faithfulness,
)

from src.config import RAGConfig
from src.pipeline import RAGPipeline

_METRICS = [
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
    answer_similarity,
]

_DISPLAY_COLS = [
    "question",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
    "answer_similarity",
]


class RagasEvaluator:
    """
    Evaluates a RAG pipeline using RAGAS metrics.

    Usage
    -----
    evaluator = RagasEvaluator(config)
    df = evaluator.evaluate_defaults()
    df = evaluator.evaluate(my_ground_truth)
    df = evaluator.evaluate_from_json("gt.json")
    df = evaluator.evaluate_from_csv("gt.csv")
    """

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.pipeline = RAGPipeline(self.config)
        self._results_path = os.path.join(
            self.config.results_dir, "ragas_evaluation_results.csv"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            self._llm = LangchainLLMWrapper(
                ChatOpenAI(model=self.config.judge_model, temperature=0)
            )
            self._embeddings = LangchainEmbeddingsWrapper(
                OpenAIEmbeddings(model=self.config.embedding_model)
            )

    # ── Public API ────────────────────────────────────────────────────────────

    def evaluate_defaults(self) -> pd.DataFrame:
        """Run evaluation using the built-in ground truth (data/ground_truth_data.py)."""
        from data.ground_truth_data import EVALUATION_QUESTIONS
        return self.evaluate(EVALUATION_QUESTIONS)

    def evaluate(self, ground_truth: list[dict[str, str]]) -> pd.DataFrame:
        """
        Run evaluation against a custom ground-truth list.

        Args:
            ground_truth: [{"question": str, "ground_truth": str}, ...]

        Returns:
            DataFrame with one row per question and one column per metric.
        """
        self._validate(ground_truth)
        records = self._collect_responses(ground_truth)
        dataset = self._build_dataset(records)
        return self._run_and_save(dataset)

    def evaluate_from_json(
        self,
        file_path: str,
        question_key: str = "question",
        ground_truth_key: str = "ground_truth",
    ) -> pd.DataFrame:
        """
        Load ground truth from a JSON file and run evaluation.

        Args:
            file_path:        Path to the JSON file.
            question_key:     Key for the question field    (default: "question").
            ground_truth_key: Key for the ground-truth field (default: "ground_truth").
        """
        print(f"Loading ground truth from JSON: {file_path}")
        with open(file_path, encoding="utf-8") as fh:
            raw = json.load(fh)
        ground_truth = self._remap_keys(raw, question_key, ground_truth_key)
        return self.evaluate(ground_truth)

    def evaluate_from_csv(
        self,
        file_path: str,
        question_col: str = "question",
        ground_truth_col: str = "ground_truth",
    ) -> pd.DataFrame:
        """
        Load ground truth from a CSV file and run evaluation.

        Args:
            file_path:        Path to the CSV file.
            question_col:     Column for the question      (default: "question").
            ground_truth_col: Column for the ground truth  (default: "ground_truth").
        """
        print(f"Loading ground truth from CSV: {file_path}")
        ground_truth = []
        with open(file_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if question_col not in row or ground_truth_col not in row:
                    raise ValueError(
                        f"CSV must have columns {question_col!r} and {ground_truth_col!r}. "
                        f"Found: {list(row.keys())}"
                    )
                ground_truth.append({
                    "question": row[question_col],
                    "ground_truth": row[ground_truth_col],
                })
        return self.evaluate(ground_truth)

    def display_results(self, df: pd.DataFrame | None = None) -> None:
        """Print a summary table. Loads from the saved CSV if df is not supplied."""
        if df is None:
            df = pd.read_csv(self._results_path)

        print("\n📊 RAGAS Results:\n")
        available = [c for c in _DISPLAY_COLS if c in df.columns]
        display_df = df[available].copy()
        if "question" in display_df.columns:
            display_df["question"] = display_df["question"].astype(str).str[:50] + "..."
        print(display_df.to_string(index=False))

        print("\n📈 Average Scores:")
        for col in available:
            if col != "question":
                print(f"   {col}: {df[col].mean():.4f}")

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _collect_responses(self, ground_truth: list[dict]) -> list[dict]:
        records = []
        total = len(ground_truth)
        for i, item in enumerate(ground_truth, 1):
            print(f"  [{i}/{total}] {item['question'][:60]}...")
            result = self.pipeline.query(item["question"])
            records.append({
                "question":     result["question"],
                "answer":       result["answer"],
                "contexts":     result["contexts"],
                "ground_truth": item["ground_truth"],
            })
        print(f"\nCollected {len(records)} responses.")
        return records

    def _build_dataset(self, records: list[dict]) -> Dataset:
        data = {
            "question":     [r["question"]     for r in records],
            "answer":       [r["answer"]       for r in records],
            "contexts":     [r["contexts"]     for r in records],
            "ground_truth": [r["ground_truth"] for r in records],
        }
        dataset = Dataset.from_dict(data)
        print(f"RAGAS Dataset: {dataset.column_names}, {len(dataset)} rows")
        return dataset

    def _run_and_save(self, dataset: Dataset) -> pd.DataFrame:
        print("\nRunning RAGAS evaluation...")
        results = evaluate(
            dataset=dataset,
            metrics=_METRICS,
            llm=self._llm,
            embeddings=self._embeddings,
        )
        df = results.to_pandas()
        os.makedirs(self.config.results_dir, exist_ok=True)
        df.to_csv(self._results_path, index=False)
        print(f"Results saved to '{self._results_path}'")
        return df

    @staticmethod
    def _validate(ground_truth: list) -> None:
        if not ground_truth:
            raise ValueError("Ground-truth list is empty.")
        bad = [
            i for i, g in enumerate(ground_truth)
            if "question" not in g or "ground_truth" not in g
        ]
        if bad:
            raise ValueError(
                f"Items at indices {bad} are missing 'question' or 'ground_truth'."
            )

    @staticmethod
    def _remap_keys(
        raw: list[dict],
        question_key: str,
        ground_truth_key: str,
    ) -> list[dict]:
        return [
            {"question": item[question_key], "ground_truth": item[ground_truth_key]}
            for item in raw
        ]


# ── Script entry point ────────────────────────────────────────────────────────

if __name__ == "__main__":
    evaluator = RagasEvaluator()
    df = evaluator.evaluate_defaults()
    evaluator.display_results(df)
