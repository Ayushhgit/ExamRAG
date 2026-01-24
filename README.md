# 🎓 Exam Intelligence RAG System

> **A production-grade Retrieval Augmented Generation (RAG) pipeline designed for exam preparation, pattern analysis, and question prediction.**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-v0.1-green)
![Groq](https://img.shields.io/badge/Groq-Llama3-orange)
![License](https://img.shields.io/badge/License-MIT-purple)

## 🚀 Features at a Glance

This is not just a PDF chatter. It is an **Intelligence Engine** built with state-of-the-art RAG techniques:

### 🧠 Advanced Intelligence
*   **GraphRAG-lite** 🕸️: Maps relationships between concepts (e.g., "SVM" <-> "Hyperplane") to answer complex evolution questions.
*   **Exam Pattern Analysis** 📊: Uses unsupervised clustering (DBSCAN) to detect repeated questions across years without human labeling.
*   **Predictive Engine** 🔮: Analyzes frequency trends to predict the most likely questions for your next exam.

### 🔍 Production-Grade Retrieval
*   **Hybrid Search** ⚖️: Combines **Vector Search** (FAISS) for semantic understanding with **BM25** (Keyword Search) for exact term matching.
*   **Cross-Encoder Reranking** 🥇: Uses `ms-marco-MiniLM` to deeply score the top candidates, ensuring high precision.
*   **HyDE (Hypothetical Document Embeddings)** 🧠: "Hallucinates" a hypothetical answer query to better match document embeddings.
*   **Semantic Chunking** ✂️: Smartly splits Question Papers by regex `(?=\nQ\d+)` to keep full questions intact.

### 🛡️ Guardrails & Parsing
*   **OCR Support** 👁️: Automatically extracts text from scanned/image-based PDFs using `RapidOCR`.
*   **Metadata Filtering** 🏷️: Automatically filters search by `{year: 2023}` or `{source: 'question_paper'}` based on your query.
*   **Anti-Hallucination** 🚫: Strict prompting ensures the AI admits "Insufficient Data" rather than inventing years.

---

## 🛠️ Installation

1.  **Clone the repository**
    ```bash
    git clone https://github.com/Ayushhgit/ExamRAG.git
    cd ExamRAG
    ```

2.  **Set up Virtual Environment**
    ```bash
    python -m venv .venv
    # Windows
    .venv\Scripts\activate
    # Linux/Mac
    source .venv/bin/activate
    ```

3.  **Install Dependencies**
    ```bash
    uv pip install -r requirements.txt
    # OR
    pip install -r requirements.txt
    ```

4.  **Environment Variables**
    Create a `.env` file:
    ```env
    GROQ_API_KEY=gsk_...
    ```

---

## 🏃‍♂️ Usage

### 1. Ingest Data (The Brain)
Place your PDFs in `data/pyqs` (for Question Papers) and `data/books` (for Textbooks).
**Naming Convention:** `Subject_Year_QP.pdf` (e.g., `ML_2023_QP.pdf`).

```bash
python scripts/index_data.py
```
*This handles OCR, Enrichment, and Semantic Chunking automatically.*

### 2. Run the Engine
Start the interactive CLI:
```bash
python main.py
```

### 3. Example Queries
*   *"Predict important questions for the 2026 exam."* (Triggers Pattern Analysis)
*   *"What is the difference between Lasso and Ridge?"* (Triggers Hybrid Search)
*   *"Show me questions from 2023 about Regularization."* (Triggers Metadata Filtering)

---

## 📂 Project Structure

```
├── app
│   ├── context      # Context Building & Prompting
│   ├── ingestion    # PDF Loading, OCR, Chunking
│   ├── intelligence # Pattern Analysis, GraphRAG
│   ├── llm          # Chains, Router, HyDE
│   ├── retrieval    # Hybrid Search, Reranking, Filtering
│   └── routing      # Query Router
├── data             # Your PDFs go here
├── scripts          # Ingestion scripts
├── vector_store     # FAISS Index
└── main.py          # Entry point
```

---

## 🤖 Tech Stack

*   **LLM**: Llama-3-8b (via Groq)
*   **Embeddings**: HuggingFace (`all-MiniLM-L6-v2`)
*   **Vector DB**: FAISS
*   **Orchestration**: LangChain
*   **Graph**: NetworkX
*   **OCR**: RapidOCR-ONNX

---

Made with ❤️ for efficient studying.
