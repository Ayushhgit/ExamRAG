<p align="center">
  <h1 align="center">ExamRAG</h1>
  <p align="center">
    <strong>AI-Powered Exam Intelligence System</strong>
  </p>
  <p align="center">
    Analyze past papers. Predict future questions. Study smarter.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/LangChain-v0.1-1C3C3C?logo=langchain&logoColor=white" alt="LangChain">
  <img src="https://img.shields.io/badge/Groq-Llama_3.1-F55036?logo=groq&logoColor=white" alt="Groq">
  <img src="https://img.shields.io/badge/FAISS-Vector_DB-0467DF" alt="FAISS">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

---

## What is ExamRAG?

ExamRAG is a **Retrieval-Augmented Generation** system built specifically for exam preparation. It ingests your past question papers and textbooks, builds a searchable knowledge base, and provides intelligent features like question prediction, mock exam generation, and interactive practice — all powered by LLMs.

**This is not a PDF chatbot.** It's a full intelligence pipeline that understands exam patterns.

---

## Features

### Core Intelligence Pipeline

| Stage | What it does |
|-------|-------------|
| **Question Extraction** | Parses PYQ PDFs and extracts individual questions with marks, year, and metadata |
| **Question Classification** | Labels each question by type (MCQ, numerical, theory, derivation, etc.) using rules + LLM fallback |
| **Topic Analysis** | Maps questions to semantic topics and subtopics, infers Bloom's taxonomy levels |
| **Pattern Detection** | Identifies repeating questions, trending topics, and gaps using DBSCAN clustering |

### 8 Advanced Features

| # | Feature | Description |
|---|---------|-------------|
| 1 | **Question Predictor** | Analyzes topic frequency, trends, and gaps to predict likely exam questions |
| 2 | **Mock Exam Generator** | Creates full exam papers matching real patterns — 3 templates (standard, mixed, comprehensive) |
| 3 | **Answer Key Generator** | LLM-generated model answers with step-by-step solutions and marks breakdown |
| 4 | **Visual Analytics** | Topic trend charts, question type distribution, difficulty heatmaps (ASCII + HTML/Chart.js) |
| 5 | **Smart Study Planner** | Priority-based study schedules with daily tasks, revision days, and weekly goals |
| 6 | **Concept Graph** | Knowledge graph with prerequisite dependencies, learning paths, and gap detection |
| 7 | **Marks Predictor** | Forecasts marks distribution by topic and question type, with exam strategy tips |
| 8 | **Practice Mode** | Interactive Q&A with LLM-based answer evaluation, progressive hints, and scoring |

### Production-Grade Retrieval

| Component | Implementation |
|-----------|---------------|
| **Hybrid Search** | FAISS (vector) + BM25 (keyword) with configurable alpha weighting |
| **Semantic Chunking** | Regex-based splitting (`Q\d+`) to preserve full question boundaries |
| **Cross-Encoder Reranking** | `ms-marco-MiniLM` for precision scoring of top candidates |
| **HyDE** | Hypothetical Document Embeddings for better query-document alignment |
| **OCR** | Automatic text extraction from scanned PDFs via RapidOCR |
| **Metadata Filtering** | Auto-filters by year, source type, and subject based on query intent |
| **Anti-Hallucination** | Strict prompting — the system admits "Insufficient Data" rather than fabricating |

---

## Quick Start

### Prerequisites

- Python 3.11+
- A [Groq API key](https://console.groq.com/) (free tier works)

### Installation

```bash
# Clone
git clone https://github.com/Ayushhgit/ExamRAG.git
cd ExamRAG

# Virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/Mac

# Dependencies
uv pip install -r requirements.txt
# OR
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_your_key_here
```

### Index Your Data

Place files in the `data/` directory:

```
data/
├── pyqs/                    # Past question papers
│   ├── ML_2022_QP.pdf
│   ├── ML_2023_QP.pdf
│   ├── ML_2024_QP.pdf
│   └── ML_2025_QP.pdf
└── books/                   # Course textbooks
    └── ML_BOOK.pdf
```

**Naming convention:** `Subject_Year_QP.pdf` for question papers.

```bash
python scripts/index_data.py
```

This handles OCR, metadata enrichment, semantic chunking, and FAISS indexing automatically.

### Run

```bash
python cli.py
```

```
╔══════════════════════════════════════════════════════════════════╗
║                           ExamRAG                                ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║   1. Predict Exam Questions                                      ║
║   2. Generate Mock Exam                                          ║
║   3. Generate Answer Key                                         ║
║   4. View Analytics Dashboard                                    ║
║   5. Create Study Plan                                           ║
║   6. Explore Concept Graph                                       ║
║   7. Predict Marks Distribution                                  ║
║   8. Practice Mode                                               ║
║   9. Ask a Question (RAG)                                        ║
║   0. Exit                                                        ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
```

### Example Queries (Option 9)

| Query | What happens |
|-------|-------------|
| `"Predict important questions for the 2026 exam"` | Triggers the prediction engine |
| `"What is the difference between Lasso and Ridge?"` | Hybrid search + concept explanation |
| `"Show me questions from 2023 about Regularization"` | Metadata-filtered retrieval |
| `"How does backpropagation work?"` | RAG-powered concept explanation |

---

## Architecture

```
ExamRAG/
│
├── app/
│   ├── ingestion/           # Data pipeline
│   │   ├── loaders.py         # PDF + OCR loading
│   │   ├── chunking.py        # Semantic chunking
│   │   ├── metadata.py        # Metadata extraction
│   │   └── indexing.py        # FAISS index builder
│   │
│   ├── retrieval/           # Search layer
│   │   └── hybrid.py         # FAISS + BM25 hybrid retriever
│   │
│   ├── retreival/           # Query processing
│   │   ├── embeddings.py      # HuggingFace embeddings
│   │   ├── vector_store.py    # FAISS store management
│   │   └── semantics.py       # Document retrieval
│   │
│   ├── intelligence/        # Core intelligence (16 modules)
│   │   ├── question_extractor.py     # Extract questions from PYQs
│   │   ├── question_classifier.py    # Classify by type + difficulty
│   │   ├── topic_extractor.py        # Topic mapping + Bloom's taxonomy
│   │   ├── predictor.py              # Question prediction engine
│   │   ├── pyq_analysis.py           # Legacy DBSCAN pattern detection
│   │   ├── mock_exam_generator.py    # Mock exam generation
│   │   ├── answer_generator.py       # Model answer generation
│   │   ├── analytics.py              # Visual analytics + charts
│   │   ├── study_planner.py          # Smart study scheduling
│   │   ├── concept_graph.py          # Knowledge graph + paths
│   │   ├── subject_config.py         # Multi-subject support
│   │   ├── marks_predictor.py        # Marks distribution prediction
│   │   ├── practice_mode.py          # Interactive practice Q&A
│   │   ├── graph.py                  # GraphRAG-lite
│   │   └── topic_frequency.py        # Topic statistics
│   │
│   ├── context/             # Context assembly
│   │   └── builder.py        # Token-budget-aware context builder
│   │
│   ├── llm/                 # LLM layer
│   │   └── chains.py         # Intent routing + response chains
│   │
│   └── routing/             # Query routing
│       └── router.py         # Intent classification
│
├── data/                    # Input PDFs
│   ├── pyqs/                  # Question papers
│   └── books/                 # Textbooks
│
├── vector_store/            # FAISS index (auto-generated)
├── scripts/                 # Utility scripts
│   └── index_data.py         # Data ingestion script
│
├── cli.py                   # Interactive CLI (recommended)
├── main.py                  # Single-query entry point
└── requirements.txt
```

---

## How It Works

```
                    ┌─────────────┐
                    │   PDF Input  │
                    │ (PYQs+Books) │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  Ingestion   │  OCR → Chunking → Metadata
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  FAISS Index │  Vector Store + BM25
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
      ┌───────▼──────┐ ┌──▼───┐ ┌──────▼──────┐
      │  Intelligence │ │ RAG  │ │   Hybrid    │
      │   Pipeline    │ │Query │ │   Search    │
      └───────┬──────┘ └──┬───┘ └──────┬──────┘
              │            │            │
   Extract → Classify     │     FAISS + BM25
   → Topics → Predict     │     → Rerank
              │            │            │
              └────────────┼────────────┘
                           │
                    ┌──────▼──────┐
                    │   LLM Layer  │  Groq (Llama 3.1)
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │   Response   │
                    └─────────────┘
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **LLM** | Llama 3.1 8B via [Groq](https://groq.com/) |
| **Embeddings** | `all-MiniLM-L6-v2` (HuggingFace) |
| **Vector DB** | FAISS (Meta) |
| **Keyword Search** | BM25 (rank-bm25) |
| **Reranking** | ms-marco-MiniLM cross-encoder |
| **Orchestration** | LangChain |
| **Data Models** | Pydantic v2 |
| **Graph** | NetworkX |
| **OCR** | RapidOCR-ONNX |
| **PDF Parsing** | PyMuPDF + PyPDF |

---

## Multi-Subject Support

ExamRAG comes with built-in configurations for 4 subjects:

| Subject | Topics | Key Areas |
|---------|--------|-----------|
| **Machine Learning** | 38 | Regression, SVM, Neural Networks, Clustering, Ensemble Methods |
| **DBMS** | 39 | SQL, Normalization, Transactions, Indexing, NoSQL |
| **Computer Networks** | 35 | TCP/IP, Routing, DNS, HTTP, Network Security |
| **Operating Systems** | 32 | Process Management, Memory, File Systems, Scheduling |

Custom subjects can be defined via `subject_config.py`.

---

## Feature Details

<details>
<summary><strong>Question Predictor</strong></summary>

Analyzes historical patterns to predict likely questions:
- **Conservative mode**: High-confidence predictions from consistent topics
- **Exploratory mode**: Includes gap topics and emerging trends
- **Mixed mode**: Balanced combination (default)

Each prediction includes: question text, topic, difficulty, confidence, reasoning, similar years, and study tips.

</details>

<details>
<summary><strong>Mock Exam Generator</strong></summary>

Three templates available:
- **Standard**: Traditional exam structure with sections
- **Mixed**: Combines multiple question types
- **Comprehensive**: Full-length paper matching real exam patterns

Features proper marks allocation, time distribution, and difficulty balancing.

</details>

<details>
<summary><strong>Practice Mode</strong></summary>

Interactive study sessions with:
- Random question selection (with optional topic filtering)
- Progressive hint system (up to 3 hints per question)
- LLM-based answer evaluation with detailed feedback
- Session scoring and performance summary

Commands: `hint` (get help), `skip` (next question), `quit` (end session)

</details>

<details>
<summary><strong>Visual Analytics</strong></summary>

- ASCII bar charts in terminal
- HTML export with interactive Chart.js visualizations
- Topic trends over years
- Question type distribution
- Difficulty heatmaps

</details>

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -m "Add new feature"`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License.

---

<p align="center">
  <strong>Built for students who want to study smarter, not harder.</strong>
</p>
