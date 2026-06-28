# LLM Evaluation Suite

A production-ready RAG (Retrieval-Augmented Generation) pipeline with dual evaluation frameworks — **RAGAS** and **DeepEval** — for measuring answer quality, faithfulness, and retrieval performance.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                      RAG Pipeline                       │
│                                                         │
│  Documents → Chunking → Embeddings → ChromaDB           │
│                                          │              │
│              Query → Retrieval ──────────┘              │
│                          │                              │
│                     LLM Generator                       │
│                          │                              │
│                        Answer                           │
└─────────────────────────────────────────────────────────┘
          │                              │
   ┌──────▼──────┐                ┌──────▼──────┐
   │    RAGAS    │                │  DeepEval   │
   │  Evaluator  │                │  Evaluator  │
   └─────────────┘                └─────────────┘
```

---

## Tools & Technologies

### Core Framework
| Tool | Version | Purpose |
|------|---------|---------|
| **Python** | 3.12+ | Runtime |
| **uv** | latest | Fast package management and virtual environments |

### LLM & Embeddings
| Tool | Version | Purpose |
|------|---------|---------|
| **OpenAI** | 2.44.0 | LLM inference (`gpt-4o-mini`) and embeddings (`text-embedding-3-small`) |
| **tiktoken** | 0.13.0 | Token counting for OpenAI models |
| **instructor** | 1.15.3 | Structured output parsing from LLMs |

### RAG Pipeline
| Tool | Version | Purpose |
|------|---------|---------|
| **LangChain** | 1.3.11 | Orchestration layer for the RAG pipeline |
| **langchain-openai** | 1.3.3 | OpenAI integrations (`ChatOpenAI`, `OpenAIEmbeddings`) |
| **langchain-chroma** | 1.1.0 | ChromaDB vector store integration |
| **langchain-text-splitters** | 1.1.2 | `RecursiveCharacterTextSplitter` for chunking |
| **ChromaDB** | 1.5.9 | Local persistent vector store for document embeddings |

### Evaluation Frameworks
| Tool | Version | Purpose |
|------|---------|---------|
| **RAGAS** | 0.4.3 | RAG-specific metrics: faithfulness, answer relevancy, context precision/recall |
| **DeepEval** | 4.0.7 | LLM test case evaluation with `GEval` for custom criteria |

### Data & Utilities
| Tool | Version | Purpose |
|------|---------|---------|
| **pandas** | 3.0.3 | Results DataFrames and CSV export |
| **datasets** | 5.0.0 | HuggingFace `Dataset` format required by RAGAS |
| **numpy** | 2.5.0 | Numerical operations |
| **pydantic** | 2.13.4 | Configuration validation |
| **python-dotenv** | 1.2.2 | `.env` file loading for API keys |
| **tqdm** | 4.68.3 | Progress bars |
| **httpx** | 0.28.1 | HTTP client |

---

## Project Structure

```
llm_evaluation/
├── src/
│   ├── config.py        # RAGConfig dataclass — all knobs in one place
│   ├── ingestion.py     # DataIngestion — loads docs from dicts, JSON, CSV, or .txt dir
│   ├── retriever.py     # VectorRetriever — chunks, embeds, and queries ChromaDB
│   ├── generation.py    # LLMGenerator — answer generation via LangChain + ChatOpenAI
│   ├── pipeline.py      # RAGPipeline — composes retriever + generator
│   └── main.py          # End-to-end demo script
│
├── ragas/
│   └── evaluation.py    # RagasEvaluator — 6-metric RAGAS evaluation suite
│
├── deepeval/
│   └── evaluation.py    # DeepEvalEvaluator — 6-metric DeepEval evaluation suite
│
├── data/
│   ├── sample_data.py       # Built-in AI/ML knowledge base (8 documents)
│   └── ground_truth_data.py # Built-in Q&A pairs for evaluation
│
├── chroma_db/           # Persisted ChromaDB vector store (auto-created)
├── result/              # Evaluation CSV outputs (auto-created)
├── pyproject.toml
└── requirements.txt
```

---

## Evaluation Metrics

Both frameworks measure the same six dimensions:

| Metric | RAGAS | DeepEval |
|--------|-------|---------|
| **Faithfulness** | `faithfulness` | `FaithfulnessMetric` |
| **Answer Relevancy** | `answer_relevancy` | `AnswerRelevancyMetric` |
| **Context Precision** | `context_precision` | `ContextualPrecisionMetric` |
| **Context Recall** | `context_recall` | `ContextualRecallMetric` |
| **Answer Correctness** | `answer_correctness` | `GEval` (custom criteria) |
| **Answer Similarity** | `answer_similarity` | `GEval` (custom criteria) |

Results are saved to `result/ragas_evaluation_results.csv` and `result/deepeval_evaluation_results.csv`.

---

## Setup

### 1. Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended) **or** pip
- An OpenAI API key

### 2. Install dependencies

**Using uv (recommended):**
```bash
uv sync
```

**Using pip:**
```bash
pip install -r requirements.txt
```

> **Note:** RAGAS 0.4.3 has a known import conflict with `langchain-community >= 0.4.x`.
> If you see an import error in `ragas/llms/base.py`, wrap the `ChatVertexAI` import in a
> `try/except` block as described in the comment at the top of `requirements.txt`.

### 3. Configure environment

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
```

The `RAGConfig` dataclass will raise a clear `EnvironmentError` at startup if the key is missing.

---

## Running the Application

### End-to-end demo

Ingest sample documents and run a test query:

```bash
python -m src.main
```

### Ingest custom documents

```python
from src.config import RAGConfig
from src.ingestion import DataIngestion

config = RAGConfig()
ingestion = DataIngestion(config)

# From a Python list
ingestion.ingest_from_dicts([
    {"title": "My Doc", "content": "Content goes here..."},
])

# From a JSON file  [{"title": "...", "content": "..."}, ...]
ingestion.ingest_from_json("my_documents.json")

# From a CSV file
ingestion.ingest_from_csv("my_docs.csv", title_col="name", content_col="text")

# From a directory of .txt files
ingestion.ingest_from_text_dir("./my_documents/")
```

### Query the pipeline

```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline()
result = pipeline.query("What is RAG and how does it work?")

print(result["question"])
print(result["answer"])
print(result["contexts"])  # list of retrieved chunks
```

---

## Running the Evaluation

### RAGAS evaluation

```bash
python ragas/evaluation.py
```

Or from Python:

```python
from ragas.evaluation import RagasEvaluator

evaluator = RagasEvaluator()

# Using built-in ground truth (data/ground_truth_data.py)
df = evaluator.evaluate_defaults()

# Using a custom list
df = evaluator.evaluate([
    {"question": "What is RAG?", "ground_truth": "RAG is ..."},
])

# Using external files
df = evaluator.evaluate_from_json("ground_truth.json")
df = evaluator.evaluate_from_csv("ground_truth.csv")

evaluator.display_results(df)
```

### DeepEval evaluation

```bash
python deepeval/evaluation.py
```

Or from Python:

```python
from deepeval.evaluation import DeepEvalEvaluator

evaluator = DeepEvalEvaluator()

# Using built-in ground truth
df = evaluator.evaluate_defaults()

# Using a custom list
df = evaluator.evaluate([
    {"question": "What is RAG?", "ground_truth": "RAG is ..."},
])

# Using external files
df = evaluator.evaluate_from_json("ground_truth.json")
df = evaluator.evaluate_from_csv("ground_truth.csv")

evaluator.display_results(df)
```

### Ground truth file schema

**JSON:**
```json
[
  {"question": "What is RAG?", "ground_truth": "RAG is ..."},
  {"question": "How does ChromaDB work?", "ground_truth": "ChromaDB is ..."}
]
```

**CSV:**
```csv
question,ground_truth
What is RAG?,RAG is ...
How does ChromaDB work?,ChromaDB is ...
```

---

## Configuration

All pipeline and evaluation settings live in `RAGConfig` ([src/config.py](src/config.py)):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `llm_model` | `gpt-4o-mini` | Model used to generate answers |
| `judge_model` | `gpt-4o` | Model used as evaluator/judge |
| `embedding_model` | `text-embedding-3-small` | Embedding model for retrieval |
| `chunk_size` | `500` | Characters per document chunk |
| `chunk_overlap` | `50` | Overlap between consecutive chunks |
| `top_k` | `4` | Number of chunks retrieved per query |
| `collection_name` | `rag_demo` | ChromaDB collection name |
| `chroma_persist_dir` | `./chroma_db` | Path to persist the vector store |
| `results_dir` | `./result` | Path to save evaluation CSV files |
| `metric_threshold` | `0.7` | Pass/fail threshold for DeepEval metrics |

```python
from src.config import RAGConfig

config = RAGConfig(
    llm_model="gpt-4o",
    judge_model="gpt-4o",
    chunk_size=1000,
    top_k=6,
    metric_threshold=0.8,
)
```
