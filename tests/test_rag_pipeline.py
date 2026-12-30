import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def test_agent_graph_file_defines_required_nodes():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "agent_graph.py")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()

    for node in (
        "route_query",
        "retrieve_hybrid",
        "grade_retrieval",
        "rewrite_query",
        "generate_answer",
        "handle_summary",
    ):
        assert f'workflow.add_node("{node}"' in src


def test_backend_uses_llama_70b_primary_and_no_hardcoded_confidence():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "backend.py")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()

    idx_70b = src.index('"llama-3.3-70b-versatile"')
    idx_8b = src.index('"llama-3.1-8b-instant"')
    assert idx_70b < idx_8b
    assert '"confidence": 99.0' not in src
    assert "build_rag_graph" in src
    assert 'allow_origins=["*"]' not in src


def test_home_ui_uses_doc_id_and_updated_badge():
    path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "frontend1",
        "src",
        "components",
        "Home.js",
    )
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()

    assert "BART-CNN" not in src
    assert "doc_id: docId" in src
    assert "Llama 3.3 70B" in src


def test_tokenizer_strips_punctuation():
    # Mirror backend.tokenize regex
    tokens = re.findall(r"[a-z0-9]+", "Hybrid-RAG, BM25 (RRF k=60)!".lower())
    assert tokens == ["hybrid", "rag", "bm25", "rrf", "k", "60"]
