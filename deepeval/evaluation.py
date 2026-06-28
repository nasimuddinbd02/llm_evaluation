"""
DeepEval evaluation suite.

Supported ground-truth input formats
-------------------------------------
1. Python list of dicts     evaluator.evaluate(ground_truth)
2. JSON file                evaluator.evaluate_from_json(path)
3. CSV file                 evaluator.evaluate_from_csv(path, q_col, gt_col)
4. Built-in ground truth    evaluator.evaluate_defaults()

Ground-truth schema:
    [{"question": str, "ground_truth": str}, ...]

DeepEval metric equivalents to RAGAS
--------------------------------------
  RAGAS                | DeepEval
  ---------------------|----------------------------------
  faithfulness         | FaithfulnessMetric
  answer_relevancy     | AnswerRelevancyMetric
  context_precision    | ContextualPrecisionMetric
  context_recall       | ContextualRecallMetric
  answer_correctness   | GEval (Answer Correctness)
  answer_similarity    | GEval (Answer Similarity)

Run from project root:
    python deepeval/evaluation.py
"""

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from src.config import RAGConfig
from src.pipeline import RAGPipeline

_METRIC_NAMES = [
    "Faithfulness",
    "Answer Relevancy",
    "Contextual Precision",
    "Contextual Recall",
    "Answer Correctness",
    "Answer Similarity",
]


class DeepEvalEvaluator:
    """
    Evaluates a RAG pipeline using DeepEval metrics.

    Usage
    -----
    evaluator = DeepEvalEvaluator(config)
    df = evaluator.evaluate_defaults()
    df = evaluator.evaluate(my_ground_truth)
    df = evaluator.evaluate_from_json("gt.json")
    df = evaluator.evaluate_from_csv("gt.csv")
    """

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.pipeline = RAGPipeline(self.config)
        self._results_path = os.path.join(
            self.config.results_dir, "deepeval_evaluation_results.csv"
        )
        self._metrics = self._build_metrics()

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
        test_cases = self._build_test_cases(ground_truth)
        return self._run_and_save(test_cases)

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

        print("\n📊 DeepEval Results:\n")
        display_cols = ["question"] + [c for c in _METRIC_NAMES if c in df.columns]
        display_df = df[display_cols].copy()
        if "question" in display_df.columns:
            display_df["question"] = display_df["question"].astype(str).str[:50] + "..."
        print(display_df.to_string(index=False))

        print("\n📈 Average Scores:")
        for col in _METRIC_NAMES:
            if col in df.columns:
                print(f"   {col}: {df[col].mean():.4f}")

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_metrics(self) -> list:
        t = self.config.metric_threshold
        m = self.config.judge_model
        return [
            FaithfulnessMetric(threshold=t, model=m, include_reason=True),
            AnswerRelevancyMetric(threshold=t, model=m, include_reason=True),
            ContextualPrecisionMetric(threshold=t, model=m, include_reason=True),
            ContextualRecallMetric(threshold=t, model=m, include_reason=True),
            GEval(
                name="Answer Correctness",
                criteria=(
                    "Determine whether the actual output correctly and completely answers "
                    "the question based on the expected output. A correct answer should "
                    "cover all key facts present in the expected output without introducing "
                    "contradictions or hallucinations."
                ),
                evaluation_params=[
                    LLMTestCaseParams.INPUT,
                    LLMTestCaseParams.ACTUAL_OUTPUT,
                    LLMTestCaseParams.EXPECTED_OUTPUT,
                ],
                model=m,
                threshold=t,
            ),
            GEval(
                name="Answer Similarity",
                criteria=(
                    "Determine how semantically similar the actual output is to the expected "
                    "output. Score higher when both convey the same information even if worded "
                    "differently, and lower when they diverge in meaning or omit key details."
                ),
                evaluation_params=[
                    LLMTestCaseParams.ACTUAL_OUTPUT,
                    LLMTestCaseParams.EXPECTED_OUTPUT,
                ],
                model=m,
                threshold=t,
            ),
        ]

    def _build_test_cases(self, ground_truth: list[dict]) -> list[LLMTestCase]:
        test_cases = []
        total = len(ground_truth)
        for i, item in enumerate(ground_truth, 1):
            print(f"  [{i}/{total}] {item['question'][:60]}...")
            result = self.pipeline.query(item["question"])
            test_cases.append(
                LLMTestCase(
                    input=result["question"],
                    actual_output=result["answer"],
                    expected_output=item["ground_truth"],
                    retrieval_context=result["contexts"],
                )
            )
        print(f"\nBuilt {len(test_cases)} test cases.")
        return test_cases

    def _run_and_save(self, test_cases: list[LLMTestCase]) -> pd.DataFrame:
        print("\nRunning DeepEval evaluation...")
        results = evaluate(test_cases=test_cases, metrics=self._metrics)

        rows = []
        for test_result in results.test_results:
            row = {"question": test_result.input}
            for metric_data in test_result.metrics_data:
                score = metric_data.score
                row[metric_data.name] = round(score, 4) if score is not None else None
                row[f"{metric_data.name}_passed"] = metric_data.success
            rows.append(row)

        df = pd.DataFrame(rows)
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
    evaluator = DeepEvalEvaluator()
    df = evaluator.evaluate_defaults()
    evaluator.display_results(df)
