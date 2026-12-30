# Agentic Hybrid-RAG Document Intelligence Engine

A full-stack document intelligence application powered by **LangGraph**, **FastAPI**, **Hybrid Retrieval (Dense MiniLM + BM25 + RRF)**, **Groq Cloud LLMs (Llama 3.3 70B primary with automatic fallback)**, and **React 19**.

---

## Key Features

- **LangGraph Agentic Pipeline (`agent_graph.py`)**:
  - **Query Routing**: Classifies incoming questions into `greeting`, `summary`, or `qa`.
  - **Hybrid Retrieval**: Combines dense embeddings (`all-MiniLM-L6-v2`) and sparse keyword matching (`BM25Okapi` with alphanumeric regex tokenization) using **Reciprocal Rank Fusion (`k=60`)**.
  - **Retrieval Grading**: Scores retrieved chunks for actual relevance before generation using structured JSON output.
  - **Query-Rewrite Loop**: Rewrites weak queries and re-retrieves (up to `max_rewrites=2`) before falling back to an honest grounded refusal when evidence is absent.
- **Llama 3.3 70B Primary + Cached Fallback**: Queries Groq dynamically with a 15-minute TTL cache, prioritizing `llama-3.3-70b-versatile` with fallback to `llama-3.1-8b-instant`, `gemma2-9b-it`, and `llama-3.2` models.
- **Multi-Document Bounded Store**: Keys indexed PDFs by UUID `doc_id` in an LRU-bounded cache (max 10 documents) so concurrent uploads do not overwrite each other.
- **Map-Reduce Executive Summaries**: Single-pass for concise PDFs; chunked map-reduce synthesis for longer PDFs instead of hard truncation.
- **Real RRF Match Scores & Page Citations**: Returns normalized RRF retrieval scores (no hardcoded values), agent execution `trace`, `rewrite_attempts`, and exact source page numbers.

---

## Architecture Overview

```mermaid
flowchart LR
    U["User Query"] --> R["route_query"]
    R -->|greeting| G["handle_greeting"]
    R -->|summary| S["handle_summary"]
    R -->|qa| H["retrieve_hybrid (MiniLM + BM25 + RRF)"]
    H --> GR["grade_retrieval (JSON relevance check)"]
    GR -->|Relevant chunks| GEN["generate_answer (Llama 3.3 70B + Citations)"]
    GR -->|Irrelevant & retries left| RW["rewrite_query"]
    RW --> H
    GR -->|Retries exhausted| REF["Grounded Refusal"]
```

---

## Tech Stack

- **Backend**: FastAPI, Uvicorn, LangGraph, `langchain-core`, `pypdf`, `sentence-transformers` (`all-MiniLM-L6-v2`), `rank-bm25`, `groq`, `numpy`
- **Frontend**: React 19, React Router DOM 7

---

## Getting Started

### 1. Backend Setup
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your GROQ_API_KEY (and optional ALLOWED_ORIGINS) in .env
uvicorn backend:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend Setup
```bash
cd frontend1
npm install
npm start
```

---

## API Reference

- `GET /` — Health check and active cached document count.
- `POST /upload-pdf` — Accepts PDF (max 25MB), extracts pages, indexes dense + BM25, generates summary, returns `{ doc_id, summary, text, total_chunks }`.
- `POST /ask-question` — Accepts `{ "doc_id": "...", "question": "..." }` (`pdf_text` optional for backward compatibility), runs the LangGraph workflow, returns `{ answer, confidence, route, rewrite_attempts, sources, trace }`.
