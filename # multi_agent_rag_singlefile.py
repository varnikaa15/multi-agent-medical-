# multi_agent_rag_singlefile.py
import os
import io
import json
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
import pdfplumber
from docx import Document
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ---------- Config ----------
VECTOR_DIR = Path("./vector_db")
INDEX_PATH = VECTOR_DIR / "faiss.index"
META_PATH = VECTOR_DIR / "metadata.json"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ---------- Utilities ----------
def load_pdf_text_fileobj(f) -> str:
    try:
        # pdfplumber accepts file-like (BytesIO)
        with pdfplumber.open(io.BytesIO(f.read())) as pdf:
            parts = [p.extract_text() or "" for p in pdf.pages]
        return "\n".join(parts)
    except Exception:
        return ""

def load_docx_fileobj(f) -> str:
    try:
        b = f.read()
        doc = Document(io.BytesIO(b))
        parts = [p.text for p in doc.paragraphs if p.text]
        return "\n".join(parts)
    except Exception:
        return ""

def load_text_fileobj(f) -> str:
    try:
        return f.read().decode("utf-8", errors="ignore")
    except Exception:
        return ""

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == length:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

# ---------- Embeddings ----------
class EmbeddingsModel:
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)
        # typical dims for all-MiniLM-L6-v2 is 384
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return embs.astype("float32")

    def embed_query(self, q: str) -> np.ndarray:
        emb = self.model.encode([q], show_progress_bar=False, convert_to_numpy=True)
        return emb.astype("float32")[0]

# ---------- FAISS Store ----------
class FaissStore:
    def __init__(self, dim: int, index_path: Path = INDEX_PATH, meta_path: Path = META_PATH):
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path
        self.index = faiss.IndexFlatL2(dim)
        self.metadatas: List[Dict[str, Any]] = []
        if self.index_path.exists() and self.meta_path.exists():
            try:
                self.index = faiss.read_index(str(self.index_path))
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    self.metadatas = json.load(f)
            except Exception:
                self.index = faiss.IndexFlatL2(dim)
                self.metadatas = []

    def add(self, embeddings: np.ndarray, metadatas: List[Dict[str, Any]]):
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        self.index.add(embeddings)
        self.metadatas.extend(metadatas)
        self._persist()

    def search(self, query_emb: np.ndarray, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        q = np.array([query_emb]).astype("float32")
        D, I = self.index.search(q, top_k)
        results: List[Tuple[Dict[str, Any], float]] = []
        for idx, dist in zip(I[0], D[0]):
            if idx < len(self.metadatas):
                results.append((self.metadatas[idx], float(dist)))
        return results

    def _persist(self):
        os.makedirs(self.index_path.parent, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadatas, f, ensure_ascii=False, indent=2)

# ---------- Retriever ----------
class Retriever:
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.emb = EmbeddingsModel(model_name)
        self.store = FaissStore(dim=self.emb.dim, index_path=INDEX_PATH, meta_path=META_PATH)

    def add_documents(self, texts: List[str], metadatas: List[Dict[str, Any]]):
        embs = self.emb.embed_documents(texts)
        self.store.add(embs, metadatas)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q_emb = self.emb.embed_query(query)
        results = self.store.search(q_emb, top_k=top_k)
        return [{"metadata": md, "distance": dist} for md, dist in results]

# ---------- Agents (simple, extractive placeholders) ----------
class RetrievalAgent:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def run(self, query: str, top_k: int = 5):
        return self.retriever.retrieve(query, top_k=top_k)

class ResearchAgent:
    def run(self, retrieved: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Simple extractive 'analysis' by concatenating top snippets
        texts = [r["metadata"].get("text", "") for r in retrieved[:5]]
        summary = "\n\n".join(texts)
        return {"summary": summary}

class VerificationAgent:
    def run(self, research_out: Dict[str, Any]) -> Dict[str, Any]:
        # Placeholder: always 'verified' (replace with LLM or external checks)
        return {"verified": True}

class SummaryAgent:
    def run(self, research_out: Dict[str, Any]) -> Dict[str, Any]:
        # Minimal final formatting
        s = research_out.get("summary", "")
        return {"final_summary": s}

class SupervisorAgent:
    def __init__(self, retriever: Retriever):
        self.retrieval = RetrievalAgent(retriever)
        self.research = ResearchAgent()
        self.verifier = VerificationAgent()
        self.summarizer = SummaryAgent()

    def run(self, query: str) -> Dict[str, Any]:
        retrieved = self.retrieval.run(query)
        research_out = self.research.run(retrieved)
        verified = self.verifier.run(research_out)
        summary = self.summarizer.run(research_out)
        return {"retrieved": retrieved, "research": research_out, "verified": verified, "summary": summary}

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Multi-Agent Research Assistant", layout="wide")
st.title("Multi-Agent Research Assistant (Single File)")

@st.cache_resource
def get_retriever():
    return Retriever()

retriever = get_retriever()

with st.sidebar:
    st.header("Index Documents")
    uploaded = st.file_uploader("Upload PDF/DOCX/TXT", accept_multiple_files=True)
    if uploaded and st.button("Index uploaded files"):
        all_texts = []
        metas = []
        total_chunks = 0
        for uf in uploaded:
            name = uf.name
            if name.lower().endswith(".pdf"):
                text = load_pdf_text_fileobj(uf)
            elif name.lower().endswith(".docx"):
                text = load_docx_fileobj(uf)
            else:
                text = load_text_fileobj(uf)
            chunks = chunk_text(text)
            for i, c in enumerate(chunks):
                all_texts.append(c)
                metas.append({"source": name, "chunk": i, "text": c})
            total_chunks += len(chunks)
        if all_texts:
            retriever.add_documents(all_texts, metas)
            st.success(f"Indexed {total_chunks} chunks from {len(uploaded)} file(s).")
        else:
            st.warning("No text extracted from the uploaded files.")

st.header("Ask a research question")
query = st.text_input("Question", "")
top_k = st.slider("Top-K retrieved", 1, 10, 5)
if st.button("Run") and query.strip():
    supervisor = SupervisorAgent(retriever)
    out = supervisor.run(query)
    st.subheader("Final Summary")
    st.write(out["summary"].get("final_summary", ""))
    st.subheader("Retrieved chunks (top results)")
    for r in out["retrieved"]:
        md = r["metadata"]
        st.markdown(f"**Source:** {md.get('source')} — chunk {md.get('chunk')} — distance {r['distance']:.4f}")
        st.write(md.get("text")[:1000])
        st.markdown("---")

st.sidebar.markdown("---")
st.sidebar.markdown("Index stored at `./vector_db/` (faiss index + metadata).")
st.sidebar.markdown("Requirements: sentence-transformers, faiss-cpu, pdfplumber, python-docx, streamlit.")

if st.button("Show index status"):
    st.sidebar.write(f"Index file exists: {INDEX_PATH.exists()}")
    st.sidebar.write(f"Metadata file exists: {META_PATH.exists()}")
    try:
        st.sidebar.write(f"Number of vectors in index: {int(retriever.store.index.ntotal)}")
    except Exception:
        st.sidebar.write("Index not initialized or empty.")