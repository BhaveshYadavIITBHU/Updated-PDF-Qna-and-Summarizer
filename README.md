# PDF Summarizer & Neural Q&A Engine (Hybrid RAG)

A production-grade, full-stack application for document intelligence. Upload any PDF document, receive an in-depth executive summary, and ask questions with precise page-level citations powered by a **Hybrid Retrieval-Augmented Generation (RAG)** pipeline and **Groq Cloud LLMs**.

---

## Key Features

- **Hybrid RAG Retrieval**: Combines dense vector semantics (`all-MiniLM-L6-v2`) and sparse keyword matching (`BM25Okapi`) with **Reciprocal Rank Fusion (RRF)** for optimal retrieval accuracy.
- **Ultra-Fast LLM Inference**: Powered by Groq's LPU engine with dynamic model discovery and automatic fallback (`Llama 3.1 8B`, `Llama 3.3 70B`, `Gemma 2 9B`).
- **Page-Level Grounded Citations**: Answers cite the exact page numbers from which source context was retrieved.
- **Automated Executive Summaries**: In-depth summaries covering document overview, core frameworks, key data points, and takeaways.
- **Modern React 19 Frontend**: Dark geometric interface with sharp styling, drag-and-drop ingestion, animated upload progress, and a real-time chat interface.
- **Decoupled Architecture**: High-performance FastAPI backend with CORS support and asynchronous document processing.

---

## Architecture Overview

```
+-------------------------------------------------------------+
|                     React 19 Frontend                       |
|           (Dropzone, Executive Summary, Chat Stream)        |
+------------------------------+------------------------------+
                               | REST API (HTTP)
                               v
+-------------------------------------------------------------+
|                      FastAPI Backend                        |
|                                                             |
|  1. Text Extraction (pypdf, page-aware)                     |
|  2. Sliding-Window Chunking (350 words, 70 overlap)         |
|  3. Dense Embeddings (sentence-transformers MiniLM-L6-v2)   |
|  4. Sparse Index (rank-bm25 BM25Okapi)                      |
|  5. Reciprocal Rank Fusion (RRF, k=60, top-3 retrieval)    |
|  6. Groq LLM API with Dynamic Model Discovery & Fallback    |
+-------------------------------------------------------------+
```

---

## Tech Stack

### Backend
- **Framework**: FastAPI, Uvicorn
- **PDF Extraction**: `pypdf`
- **Dense Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`), PyTorch
- **Sparse Retrieval**: `rank-bm25`
- **LLM Engine**: `groq` Python SDK
- **Configuration**: `python-dotenv`, `pydantic`

### Frontend
- **Framework**: React 19, React Router DOM 7
- **Styling**: Custom modern dark theme (CSS3)
- **HTTP Client**: Native Fetch API / Axios

---

## Getting Started

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm
- A Groq API Key (get one free at [console.groq.com](https://console.groq.com/))

---

### 1. Backend Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/BhaveshYadavIITBHU/Updated-PDF-Qna-and-Summarizer.git
   cd Updated-PDF-Qna-and-Summarizer
   ```

2. **Create and activate a virtual environment**:
   ```bash
   # Windows
   python -m venv .venv
   .\.venv\Scripts\activate

   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your API Key**:
   Copy the example environment file and add your Groq API key:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and configure:
   ```env
   GROQ_API_KEY=gsk_your_actual_groq_api_key_here
   ```

5. **Start the FastAPI backend**:
   ```bash
   uvicorn backend:app --host 0.0.0.0 --port 8000 --reload
   ```
   The backend will be running at `http://localhost:8000` (API documentation at `http://localhost:8000/docs`).

---

### 2. Frontend Setup

1. **Navigate to the frontend directory**:
   ```bash
   cd frontend1
   ```

2. **Install frontend dependencies**:
   ```bash
   npm install
   ```

3. **Launch the React application**:
   ```bash
   npm start
   ```
   The app will open automatically at `http://localhost:3000`.

---

## API Reference

### `GET /`
Health check and engine status.

### `POST /upload-pdf`
Uploads and indexes a PDF document.
- **Payload**: `multipart/form-data` with `file: <pdf_file>`
- **Response**:
  ```json
  {
    "summary": "Document executive summary...",
    "text": "Full extracted text with page tags...",
    "total_chunks": 18
  }
  ```

### `POST /ask-question`
Queries the indexed document using Hybrid RAG.
- **Payload**:
  ```json
  {
    "question": "What are the core findings?",
    "pdf_text": "..."
  }
  ```
- **Response**:
  ```json
  {
    "answer": "The core findings state that... \n\n📌 **Sources:** Page 3, Page 7",
    "confidence": 99.0
  }
  ```

---

## Security

- API keys are excluded from git tracking via `.gitignore`.
- Always keep your `.env` file secret and never commit credentials to public repositories.
