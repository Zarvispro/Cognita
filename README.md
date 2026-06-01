# Cognita

**An AI agent that learns from your resources and answers questions about them.**

Teach Cognita about your project, your company, your product docs — anything. Upload PDFs, HTML files, paste URLs, hit **Train**, and it becomes an expert on your content. Knowledge persists even after you remove the original sources.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Flask](https://img.shields.io/badge/Flask-3.0-green) ![License](https://img.shields.io/badge/License-MIT-yellow)

## What It Does

1. **Feed it knowledge** — drag & drop PDFs, HTML, Markdown, text files, or paste any URL
2. **Train** — one click builds a vector index from your documents
3. **Ask anything** — Cognita retrieves the most relevant context and answers your questions
4. **Knowledge persists** — trained knowledge survives source removal and server restarts

## Use Cases

- **Project onboarding** — train it on your codebase docs, README, and wiki, then let new team members ask questions
- **Company knowledge base** — feed it HR policies, product specs, and process docs
- **Customer support agent** — train on your FAQ, help center, and product guides
- **Research assistant** — upload papers and reports, then query across all of them
- **Personal knowledge manager** — collect articles, notes, and bookmarks into one queryable brain

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Add API keys in .env for full LLM-powered answers
#    Works without keys using built-in vector search

# 3. Run
python app.py
```

Open **http://localhost:5000**

## How It Works

Cognita uses **Retrieval-Augmented Generation (RAG)** with a persistent vector store:

```
Upload → Extract text → Chunk into ~300-word segments
                              ↓
                    Train (TF-IDF vectorization)
                              ↓
                    Persist vectors to disk
                              ↓
            Query → Cosine similarity search → Top 5 chunks
                              ↓
                    LLM generates answer from context
                    (or vector search fallback if no API key)
```

## LLM Providers

| Provider | Models | Config |
|----------|--------|--------|
| OpenAI | gpt-4o, gpt-4o-mini, gpt-3.5-turbo | `OPENAI_API_KEY` in `.env` |
| Anthropic | Claude Sonnet, Claude Haiku | `ANTHROPIC_API_KEY` in `.env` |
| Google | Gemini 1.5 Pro, Gemini 1.5 Flash | `GOOGLE_API_KEY` in `.env` |
| Ollama (local) | llama3, mistral, phi3 | Runs on `localhost:11434` |

No API key? No problem — Cognita falls back to its built-in vector search engine, which returns the most relevant passages from trained knowledge.

## Project Structure

```
cognita/
├── app.py                 # Flask backend, vector store, LLM dispatch
├── .env                   # API keys (optional)
├── requirements.txt
├── knowledge_db/          # Persistent vector store (auto-created)
├── templates/
│   └── index.html         # Chat UI
└── static/
    ├── css/style.css      # Dark theme
    └── js/app.js          # Client-side logic
```

## License

MIT
