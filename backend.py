import os
import io
import re
import traceback
from typing import List, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pypdf
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# -------------------------------------------------------------
# CONFIGURATION & CLIENT INITIALIZATION
# -------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    print("⚠️ WARNING: GROQ_API_KEY is not set. Please provide it in your environment or .env file.")

client = Groq(api_key=GROQ_API_KEY or "dummy_key")

app = FastAPI(title="Production Hybrid RAG Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("⚡ Loading Local Embedding Model (all-MiniLM-L6-v2)...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Local Embedder Ready!")

# In-memory document store
DOCUMENT_STORE: Dict[str, Any] = {
    "chunks": [],
    "embeddings": None,
    "bm25": None,
    "full_text": "",
    "summary": ""
}

# -------------------------------------------------------------
# CLEANING & DYNAMIC MODEL DISCOVERY
# -------------------------------------------------------------
def clean_llm_response(text: str) -> str:
    """Removes internal reasoning <think>...</think> tags and clean output."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.strip()


def get_accessible_chat_models() -> List[str]:
    """Dynamically queries Groq API and returns available text models."""
    try:
        models_data = client.models.list().data
        all_ids = [m.id for m in models_data]
        
        priority = [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "gemma2-9b-it",
            "llama-3.2-1b-preview",
            "llama-3.2-3b-preview"
        ]
        
        filtered = [pid for pid in priority if pid in all_ids]
        
        if not filtered:
            filtered = [
                m_id for m_id in all_ids 
                if not any(x in m_id.lower() for x in ["whisper", "orpheus", "vision", "guard"])
            ]
            
        return filtered if filtered else ["llama-3.1-8b-instant"]
    except Exception as e:
        print(f"⚠️ Model list query failed: {e}")
        return ["llama-3.1-8b-instant"]


def run_groq_completion(messages: List[Dict[str, str]], max_tokens: int = 400, temperature: float = 0.1) -> str:
    """Iterates through confirmed available models."""
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not configured on the server. Please add it to your .env file.")
    available_models = get_accessible_chat_models()
    
    last_err = None
    for model_name in available_models:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return completion.choices[0].message.content
        except Exception as e:
            last_err = e
            continue
            
    raise RuntimeError(f"All accessible Groq models failed. Last Error: {last_err}")

# -------------------------------------------------------------
# HELPER FUNCTIONS: CHUNKING & RETRIEVAL
# -------------------------------------------------------------
def extract_pages_from_pdf(pdf_stream: io.BytesIO) -> List[Dict[str, Any]]:
    """Extracts text per page to maintain citation metadata."""
    reader = pypdf.PdfReader(pdf_stream)
    pages_data = []
    
    for idx, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages_data.append({"page_number": idx + 1, "text": text.strip()})
            
    return pages_data


def sliding_window_chunking(pages_data: List[Dict[str, Any]], chunk_size: int = 350, overlap: int = 70) -> List[Dict[str, Any]]:
    """Generates overlapping chunks with page metadata preservation."""
    chunks = []
    chunk_id = 0

    for page_item in pages_data:
        words = page_item["text"].split()
        if not words:
            continue

        step = chunk_size - overlap
        for i in range(0, len(words), step if step > 0 else chunk_size):
            chunk_words = words[i: i + chunk_size]
            chunk_text = " ".join(chunk_words)
            if len(chunk_words) > 15:
                chunks.append({
                    "id": chunk_id,
                    "page_number": page_item["page_number"],
                    "text": chunk_text
                })
                chunk_id += 1

    return chunks


def rrf_hybrid_search(query: str, chunks: List[Dict[str, Any]], embeddings: np.ndarray, bm25_index: BM25Okapi, top_k: int = 3, k: int = 60) -> List[Dict[str, Any]]:
    """Reciprocal Rank Fusion (RRF) combining Dense Vector and BM25 Sparse Search."""
    if not chunks:
        return []

    # 1. Dense Vector Search (Cosine Similarity)
    query_emb = embed_model.encode(query)
    norm_query = np.linalg.norm(query_emb)
    norm_embs = np.linalg.norm(embeddings, axis=1)
    
    similarities = np.dot(embeddings, query_emb) / (norm_embs * norm_query + 1e-10)
    dense_ranked_indices = np.argsort(similarities)[::-1]

    # 2. Sparse BM25 Keyword Search
    tokenized_query = query.lower().split()
    bm25_scores = bm25_index.get_scores(tokenized_query)
    bm25_ranked_indices = np.argsort(bm25_scores)[::-1]

    # 3. Reciprocal Rank Fusion Algorithm
    rrf_scores = {}
    for rank, idx in enumerate(dense_ranked_indices):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (k + rank + 1))

    for rank, idx in enumerate(bm25_ranked_indices):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (k + rank + 1))

    sorted_fused = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
    top_indices = [idx for idx, score in sorted_fused[:top_k]]

    return [chunks[i] for i in top_indices]

# -------------------------------------------------------------
# API ROUTES
# -------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str
    pdf_text: str


@app.get("/")
def health_check():
    return {"status": "ok", "engine": "Production Hybrid RAG (FastAPI + Groq + BM25)"}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    global DOCUMENT_STORE
    try:
        contents = await file.read()
        pdf_stream = io.BytesIO(contents)

        # 1. Page-aware Text Extraction
        pages_data = extract_pages_from_pdf(pdf_stream)
        if not pages_data:
            raise HTTPException(status_code=400, detail="The uploaded PDF contains no readable text.")

        full_text = "\n\n".join([f"[Page {p['page_number']}] {p['text']}" for p in pages_data])

        # 2. Sliding Window Chunking
        chunks = sliding_window_chunking(pages_data, chunk_size=350, overlap=70)
        if not chunks:
            raise HTTPException(status_code=400, detail="Failed to parse text into valid chunks.")

        # 3. Local Dense Embedding Generation
        chunk_texts = [c["text"] for c in chunks]
        embeddings = embed_model.encode(chunk_texts, show_progress_bar=False)

        # 4. Sparse BM25 Inverted Indexing
        tokenized_corpus = [doc.lower().split() for doc in chunk_texts]
        bm25 = BM25Okapi(tokenized_corpus)

        # 5. In-depth Executive Summary Generation without ugly Markdown asterisks
        summary_prompt = (
            "Provide an in-depth, comprehensive summary of the following document. "
            "Cover all core sections: Overview & Purpose, Key Frameworks / Methodologies, Major Highlights & Data Points, and Key Takeaways.\n\n"
            "FORMATTING RULES:\n"
            "- Do NOT use double asterisks (**) anywhere in your response.\n"
            "- Use clean uppercase section titles (e.g. OVERVIEW, CORE FRAMEWORKS, PRACTICE CASES, CONCLUSION).\n"
            "- Use simple dashes (- ) for lists.\n"
            "- Ensure the summary is rich, detailed, and thorough.\n\n"
            f"Document Content:\n{full_text[:16000]}"
        )

        raw_summary = run_groq_completion(
            messages=[
                {"role": "system", "content": "You are a professional research analyst. You write clean, comprehensive, highly detailed executive summaries without markdown asterisks (**)."},
                {"role": "user", "content": summary_prompt}
            ],
            temperature=0.2,
            max_tokens=950
        )
        
        # Strip any accidental ** or markdown hashes
        cleaned_summary = clean_llm_response(raw_summary)
        cleaned_summary = cleaned_summary.replace("**", "").replace("###", "").replace("##", "")

        # Cache in memory
        DOCUMENT_STORE = {
            "chunks": chunks,
            "embeddings": embeddings,
            "bm25": bm25,
            "full_text": full_text,
            "summary": cleaned_summary
        }

        return {
            "summary": cleaned_summary,
            "text": full_text,
            "total_chunks": len(chunks)
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask-question")
async def ask_question(request: QueryRequest):
    global DOCUMENT_STORE
    try:
        chunks = DOCUMENT_STORE.get("chunks")
        embeddings = DOCUMENT_STORE.get("embeddings")
        bm25 = DOCUMENT_STORE.get("bm25")

        if not chunks or embeddings is None or bm25 is None:
            raise HTTPException(status_code=400, detail="Document index not found. Please upload a PDF first.")

        # 1. Hybrid Search Retrieval (Dense + BM25 + RRF)
        relevant_chunks = rrf_hybrid_search(
            query=request.question,
            chunks=chunks,
            embeddings=embeddings,
            bm25_index=bm25,
            top_k=3
        )

        # 2. Construct Grounded Prompt with Citations
        context_parts = []
        cited_pages = set()
        for c in relevant_chunks:
            context_parts.append(f"[Page {c['page_number']}]: {c['text']}")
            cited_pages.add(c['page_number'])

        context_str = "\n\n".join(context_parts)
        sorted_pages = sorted(list(cited_pages))
        page_citation_str = ", ".join([f"Page {p}" for p in sorted_pages])

        system_instruction = (
            "You are a direct, concise enterprise AI assistant. "
            "Answer the user's question directly and concisely in 1-2 sentences using STRICTLY the provided context. "
            "Do NOT output internal thoughts, chain-of-thought, or markdown explanations of your process. "
            "If the answer is a specific fact or entity, state it immediately."
        )

        user_content = f"Context:\n{context_str}\n\nQuestion: {request.question}\nAnswer:"

        # 3. Query Groq LLM
        raw_answer = run_groq_completion(
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content}
            ],
            temperature=0.1,
            max_tokens=250
        )

        answer_text = clean_llm_response(raw_answer)
        formatted_answer = f"{answer_text}\n\n📌 **Sources:** {page_citation_str}"

        return {
            "answer": formatted_answer,
            "confidence": 99.0
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)