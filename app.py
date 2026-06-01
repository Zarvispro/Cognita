"""
Cognita — Flask app with persistent vector knowledge base.

Documents are embedded using TF-IDF and stored to disk, so knowledge
survives source removal and server restarts.
"""

import os
import json
import uuid
import textwrap
import pickle
import re
from pathlib import Path

# Load .env file if present (before any os.environ reads)
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from flask import Flask, render_template, request, jsonify, session

import pdfplumber
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or uuid.uuid4().hex

UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
KNOWLEDGE_DIR = Path(__file__).parent / "knowledge_db"
KNOWLEDGE_DIR.mkdir(exist_ok=True)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


# ═══════════════════════════════════════════════════════════════════════════
# Persistent Vector Knowledge Base
# ═══════════════════════════════════════════════════════════════════════════

class VectorKnowledgeBase:
    """
    TF-IDF based vector store that persists to disk.
    
    How it works:
    1. Documents are split into chunks (sentences/paragraphs)
    2. Each chunk is vectorized using TF-IDF
    3. On query, the question is vectorized and compared via cosine similarity
    4. Top-K most relevant chunks are returned
    5. Everything is saved to disk — knowledge survives source deletion & restarts
    """

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.chunks_file = db_path / "chunks.json"
        self.vectorizer_file = db_path / "vectorizer.pkl"
        self.matrix_file = db_path / "tfidf_matrix.pkl"
        self.sources_file = db_path / "sources.json"
        self.db_path.mkdir(parents=True, exist_ok=True)

        # Load existing data or start fresh
        self.chunks: list[dict] = []       # {"text": ..., "source": ..., "chunk_id": ...}
        self.sources: list[dict] = []      # {"name": ..., "chars": ..., "chunks": ..., "trained": bool}
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self._load()

    def _load(self):
        """Load persisted knowledge from disk."""
        try:
            if self.chunks_file.exists():
                self.chunks = json.loads(self.chunks_file.read_text())
            if self.sources_file.exists():
                self.sources = json.loads(self.sources_file.read_text())
            if self.vectorizer_file.exists():
                with open(self.vectorizer_file, "rb") as f:
                    self.vectorizer = pickle.load(f)
            if self.matrix_file.exists():
                with open(self.matrix_file, "rb") as f:
                    self.tfidf_matrix = pickle.load(f)
        except Exception as e:
            print(f"[KnowledgeBase] Error loading: {e}. Starting fresh.")
            self.chunks = []
            self.sources = []
            self.vectorizer = None
            self.tfidf_matrix = None

    def _save(self):
        """Persist everything to disk."""
        self.chunks_file.write_text(json.dumps(self.chunks, ensure_ascii=False))
        self.sources_file.write_text(json.dumps(self.sources, ensure_ascii=False))
        if self.vectorizer is not None:
            with open(self.vectorizer_file, "wb") as f:
                pickle.dump(self.vectorizer, f)
        if self.tfidf_matrix is not None:
            with open(self.matrix_file, "wb") as f:
                pickle.dump(self.tfidf_matrix, f)

    def _rebuild_index(self):
        """Rebuild TF-IDF matrix from all chunks."""
        if not self.chunks:
            self.vectorizer = None
            self.tfidf_matrix = None
            self._save()
            return

        texts = [c["text"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words="english",
            ngram_range=(1, 2),     # unigrams + bigrams for better matching
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        self._save()

    def add_source(self, source_name: str, text: str) -> dict:
        """
        Add a document to the staging area (not yet trained).
        Returns info about the added source.
        """
        chunks = self._chunk_text(text)
        source_id = uuid.uuid4().hex[:8]

        for i, chunk in enumerate(chunks):
            self.chunks.append({
                "text": chunk,
                "source": source_name,
                "source_id": source_id,
                "chunk_id": f"{source_id}_{i}",
            })

        self.sources.append({
            "name": source_name,
            "source_id": source_id,
            "chars": len(text),
            "chunks": len(chunks),
            "trained": False,
        })
        self._save()
        return {"name": source_name, "chars": len(text), "chunks": len(chunks)}

    def train(self) -> dict:
        """
        Train (rebuild) the TF-IDF index on all chunks.
        After training, knowledge is embedded and persisted — 
        sources can be removed but knowledge remains.
        """
        untrained = [s for s in self.sources if not s["trained"]]
        self._rebuild_index()

        # Mark all sources as trained
        for s in self.sources:
            s["trained"] = True
        self._save()

        return {
            "total_chunks": len(self.chunks),
            "newly_trained": len(untrained),
            "total_sources": len(self.sources),
        }

    def query(self, question: str, top_k: int = 5) -> list[dict]:
        """
        Find the most relevant chunks for a question.
        Returns list of {"text": ..., "source": ..., "score": ...}
        """
        if self.vectorizer is None or self.tfidf_matrix is None:
            return []

        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        top_indices = scores.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if scores[idx] > 0.05:  # minimum relevance threshold
                results.append({
                    "text": self.chunks[idx]["text"],
                    "source": self.chunks[idx]["source"],
                    "score": round(float(scores[idx]), 4),
                })
        return results

    def get_sources(self) -> list[dict]:
        return self.sources

    def remove_source(self, source_id: str):
        """Remove a source's metadata but keep its trained embeddings."""
        self.sources = [s for s in self.sources if s.get("source_id") != source_id]
        # NOTE: we do NOT remove chunks — that's the whole point!
        # The knowledge is embedded in the TF-IDF matrix and persists.
        self._save()

    def clear_all(self):
        """Nuclear option — wipe everything including trained knowledge."""
        self.chunks = []
        self.sources = []
        self.vectorizer = None
        self.tfidf_matrix = None
        # Delete files
        for f in [self.chunks_file, self.vectorizer_file, self.matrix_file, self.sources_file]:
            f.unlink(missing_ok=True)

    def _chunk_text(self, text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
        """Split text into overlapping chunks (~300 words each for better granularity)."""
        words = text.split()
        chunks, start = [], 0
        while start < len(words):
            end = start + chunk_size
            chunk = " ".join(words[start:end])
            if len(chunk.strip()) > 30:  # skip tiny fragments
                chunks.append(chunk)
            start += chunk_size - overlap
        return chunks


# Global knowledge base (shared across sessions for simplicity)
kb = VectorKnowledgeBase(KNOWLEDGE_DIR)


# ═══════════════════════════════════════════════════════════════════════════
# Supported LLM Providers
# ═══════════════════════════════════════════════════════════════════════════

PROVIDERS = {
    "openai": {
        "name": "OpenAI (GPT-4o / GPT-3.5)",
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"],
        "env_key": "OPENAI_API_KEY",
    },
    "anthropic": {
        "name": "Anthropic (Claude)",
        "models": ["claude-sonnet-4-20250514", "claude-haiku-4-5-20251001"],
        "env_key": "ANTHROPIC_API_KEY",
    },
    "google": {
        "name": "Google (Gemini)",
        "models": ["gemini-1.5-pro", "gemini-1.5-flash"],
        "env_key": "GOOGLE_API_KEY",
    },
    "local": {
        "name": "Local / Ollama",
        "models": ["llama3", "mistral", "phi3"],
        "env_key": "",
    },
}


# ═══════════════════════════════════════════════════════════════════════════
# Text Extraction
# ═══════════════════════════════════════════════════════════════════════════

def extract_pdf(path: str) -> str:
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
    return "\n\n".join(text_parts)


def extract_html_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def extract_url(url: str) -> str:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Cognita/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


# ═══════════════════════════════════════════════════════════════════════════
# LLM Dispatcher
# ═══════════════════════════════════════════════════════════════════════════

def call_llm(provider: str, model: str, system_prompt: str, user_msg: str, api_key: str = "") -> str:
    """Dispatch to chosen LLM or fall back to vector search."""

    if provider == "openai" and api_key:
        try:
            import openai
            client = openai.OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=1024,
            )
            return resp.choices[0].message.content
        except Exception as e:
            return f"[OpenAI Error] {e}"

    if provider == "anthropic" and api_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            resp = client.messages.create(
                model=model,
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": user_msg}],
            )
            return resp.content[0].text
        except Exception as e:
            return f"[Anthropic Error] {e}"

    if provider == "google" and api_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            m = genai.GenerativeModel(model)
            resp = m.generate_content(f"{system_prompt}\n\nUser: {user_msg}")
            return resp.text
        except Exception as e:
            return f"[Google Error] {e}"

    if provider == "local":
        try:
            import urllib.request
            body = json.dumps({
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                "stream": False,
            }).encode()
            req = urllib.request.Request(
                f"{OLLAMA_BASE_URL}/api/chat",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
            return data["message"]["content"]
        except Exception:
            pass  # Fall through to vector search

    # --- Fallback: vector-based search ---
    return _vector_search(user_msg)


def _vector_search(query: str) -> str:
    """Query the persistent vector knowledge base."""
    results = kb.query(query, top_k=5)
    if not results:
        return (
            "I couldn't find relevant information in the trained knowledge base.\n\n"
            "Make sure you've uploaded documents **and clicked Train** before asking questions."
        )

    # Build a focused answer from top results
    parts = []
    seen_sources = set()
    for i, r in enumerate(results, 1):
        source_tag = f" _(from {r['source']})_" if r["source"] not in seen_sources else ""
        seen_sources.add(r["source"])
        relevance = int(r["score"] * 100)
        parts.append(f"**{i}.** {r['text'].strip()}{source_tag}")

    answer = "\n\n".join(parts)
    return (
        f"{answer}\n\n"
        f"_ℹ️ Vector search ({len(results)} results) — "
        f"add an API key in Settings for full AI-powered answers._"
    )


# ═══════════════════════════════════════════════════════════════════════════
# Routes
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html", providers=PROVIDERS)


@app.route("/api/upload", methods=["POST"])
def upload_knowledge():
    """Ingest knowledge from file uploads or URL into the vector store."""
    results = []

    files = request.files.getlist("files")
    for f in files:
        if not f.filename:
            continue
        ext = Path(f.filename).suffix.lower()
        save_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
        f.save(str(save_path))

        try:
            if ext == ".pdf":
                text = extract_pdf(str(save_path))
            elif ext in (".html", ".htm"):
                text = extract_html_file(str(save_path))
            elif ext in (".txt", ".md"):
                text = save_path.read_text(encoding="utf-8", errors="ignore")
            else:
                results.append({"name": f.filename, "status": "error",
                                "message": f"Unsupported: {ext}"})
                continue

            info = kb.add_source(f.filename, text)
            results.append({
                "name": f.filename, "status": "ok",
                "message": f"{info['chars']:,} chars → {info['chunks']} chunks (pending training)",
            })
        except Exception as e:
            results.append({"name": f.filename, "status": "error", "message": str(e)})

    url = request.form.get("url", "").strip()
    if url:
        try:
            text = extract_url(url)
            info = kb.add_source(url, text)
            results.append({
                "name": url, "status": "ok",
                "message": f"{info['chars']:,} chars → {info['chunks']} chunks (pending training)",
            })
        except Exception as e:
            results.append({"name": url, "status": "error", "message": str(e)})

    sources = kb.get_sources()
    return jsonify({
        "results": results,
        "total_sources": len(sources),
        "untrained": sum(1 for s in sources if not s.get("trained")),
    })


@app.route("/api/train", methods=["POST"])
def train():
    """Train (embed) all pending sources into the vector index."""
    result = kb.train()
    return jsonify({
        "status": "ok",
        "message": (
            f"Trained {result['newly_trained']} new source(s). "
            f"Total: {result['total_chunks']} chunks from {result['total_sources']} sources."
        ),
        **result,
    })


@app.route("/api/sources", methods=["GET"])
def list_sources():
    sources = kb.get_sources()
    return jsonify({"sources": sources})


@app.route("/api/sources/clear", methods=["POST"])
def clear_sources():
    """Wipe everything — chunks, embeddings, sources."""
    kb.clear_all()
    return jsonify({"status": "ok"})


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_msg = data.get("message", "").strip()
    provider = data.get("provider", "openai")
    model = data.get("model", "gpt-4o")
    api_key = data.get("api_key", "")

    if not api_key:
        env_key_name = PROVIDERS.get(provider, {}).get("env_key", "")
        if env_key_name:
            api_key = os.environ.get(env_key_name, "")

    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    # Retrieve relevant chunks from vector store
    retrieved = kb.query(user_msg, top_k=5)

    if not retrieved:
        return jsonify({
            "reply": (
                "📭 **No trained knowledge available.**\n\n"
                "Upload documents in the sidebar and click **🧠 Train** to embed them. "
                "After training, knowledge persists even if you remove the original sources."
            )
        })

    # Build context from retrieved chunks
    context_parts = []
    for r in retrieved:
        context_parts.append(f"[Source: {r['source']} | Relevance: {r['score']}]\n{r['text']}")
    context = "\n\n".join(context_parts)

    system_prompt = textwrap.dedent(f"""\
        You are Cognita — an AI agent trained on a custom knowledge base.
        Answer the user's question based ONLY on the retrieved context below.
        Be concise, accurate, and cite the source when possible.
        If the context doesn't contain enough information, say so clearly.

        === RETRIEVED CONTEXT ===
        {context}
        === END CONTEXT ===
    """)

    reply = call_llm(provider, model, system_prompt, user_msg, api_key)
    return jsonify({"reply": reply})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
