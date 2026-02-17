# RAG Movie Search Engine (Hoopla-style) — Keyword + Semantic + Hybrid + Multimodal

A practical movie search playground built step-by-step with:

* **Keyword retrieval** (inverted index, TF/IDF/TF-IDF, BM25)
* **Semantic retrieval** (SentenceTransformers embeddings + cosine similarity)
* **Chunked semantic retrieval** (sentence chunking + aggregation)
* **Hybrid retrieval**:

  * **Weighted fusion** (BM25 + semantic)
  * **Reciprocal Rank Fusion (RRF)**
* **LLM features (Gemini)**:

  * Query enhancement (**spell / rewrite / expand**)
  * Re-ranking (**individual / batch**)
* **Local re-ranking**:

  * Cross-encoder (`cross-encoder/ms-marco-TinyBERT-L2-v2`) (fast + no API)
* **Evaluation CLI**: Precision@k / Recall@k / F1
* **RAG generation CLI**: summarize / citations / conversational Q&A
* **Multimodal search**:

  * CLIP image → text movie search
  * Gemini image-based query rewriting

---

## Table of Contents

* [Project Layout](#project-layout)
* [Requirements](#requirements)
* [Installation](#installation)
* [Environment Variables (Gemini)](#environment-variables-gemini)
* [Data Files](#data-files)
* [Caching & Rebuilds](#caching--rebuilds)
* [Keyword Search CLI](#keyword-search-cli)
* [Semantic Search CLI](#semantic-search-cli)
* [Hybrid Search CLI](#hybrid-search-cli)
* [Evaluation CLI](#evaluation-cli)
* [Augmented Generation (RAG) CLI](#augmented-generation-rag-cli)
* [Image Query Rewrite (Gemini) CLI](#image-query-rewrite-gemini-cli)
* [Multimodal (CLIP) Search CLI](#multimodal-clip-search-cli)
* [Git Hygiene](#git-hygiene)
* [Troubleshooting](#troubleshooting)

---

## Project Layout

```
.
├── cli/
│   ├── keyword_search_cli.py
│   ├── semantic_search_cli.py
│   ├── hybrid_search_cli.py
│   ├── evaluation_cli.py
│   ├── augmented_generation_cli.py
│   ├── describe_image_cli.py
│   ├── multimodal_search_cli.py
│   └── lib/
│       ├── search_utils.py
│       ├── keyword_search.py
│       ├── semantic_search.py
│       ├── hybrid_search.py
│       └── multimodal_search.py
├── data/
│   ├── movies.json
│   ├── stopwords.txt
│   ├── golden_dataset.json
│   └── paddington.jpeg
├── cache/                 # generated artifacts (ignore in git)
├── pyproject.toml
└── uv.lock
```

---

## Requirements

* **Python 3.10+** (needed for `match/case`)
* **uv** package manager (recommended; used throughout)
* Internet access on first run to download ML models

Optional (but required for LLM features):

* **Gemini API key** (query enhancement, reranking, RAG, image query rewrite)

---

## Installation

From project root:

```bash
uv sync
```

If you need to add deps manually (normally not needed if `pyproject.toml` is correct):

```bash
uv add sentence-transformers python-dotenv google-genai pillow numpy
```

---

## Environment Variables (Gemini)

Create a `.env` file in the project root:

```env
GEMINI_API_KEY="your_api_key_here"
```

Important:

* **Do not commit** `.env` (add it to `.gitignore`)
* If you see `429 RESOURCE_EXHAUSTED`, you hit Gemini free-tier rate limits

---

## Data Files

Required:

* `data/movies.json` — movie dataset used across search pipelines
* `data/stopwords.txt` — stopwords used by the keyword pipeline
* `data/golden_dataset.json` — evaluation test cases (queries + relevant titles)

Paddington sample image:

```bash
mkdir -p data
curl -L -o data/paddington.jpeg "https://storage.googleapis.com/qvault-webapp-dynamic-assets/course_assets/0LmrJI7-194x260.jpeg"
```

---

## Caching & Rebuilds

This project caches index + embeddings under `cache/`:

* inverted index / docmap / term frequencies / doc lengths (`*.pkl`)
* embeddings (`*.npy`)
* chunk metadata (`*.json`)

If you change tokenization/chunking/embedding logic and want a clean rebuild:

```bash
rm -rf cache/*
```

---

## Keyword Search CLI

### Build inverted index

Builds and saves index/docmap/tf/doc-lengths into `cache/`:

```bash
uv run cli/keyword_search_cli.py build
```

### Keyword search

```bash
uv run cli/keyword_search_cli.py search "great bear"
```

### TF / IDF / TF-IDF

```bash
uv run cli/keyword_search_cli.py tf 4651 merida
uv run cli/keyword_search_cli.py idf merida
uv run cli/keyword_search_cli.py tfidf 4651 merida
```

### BM25 helpers

BM25 IDF:

```bash
uv run cli/keyword_search_cli.py bm25idf merida
```

BM25 TF (supports optional k1 and b):

```bash
uv run cli/keyword_search_cli.py bm25tf 4651 merida
uv run cli/keyword_search_cli.py bm25tf 4651 merida 1.5 0.75
```

### Full BM25 search

```bash
uv run cli/keyword_search_cli.py bm25search "family movie about bears"
```

Example output:

```
1. (15) The Adventures of Mowgli - Score: 7.79
2. (11342) Gakuen Alice - Score: 7.42
...
```

---

## Semantic Search CLI

### Verify model

```bash
uv run cli/semantic_search_cli.py verify
```

### Build/load embeddings (cached)

```bash
uv run cli/semantic_search_cli.py verify_embeddings
```

### Semantic search

```bash
uv run cli/semantic_search_cli.py search "space adventure" --limit 5
```

### Chunking utilities

Word chunking:

```bash
uv run cli/semantic_search_cli.py chunk "Some long text here..." --chunk-size 200 --overlap 20
```

Sentence semantic chunking:

```bash
uv run cli/semantic_search_cli.py semantic_chunk "First sentence. Second sentence. Third sentence." --max-chunk-size 2 --overlap 1
```

### Chunked embeddings + chunked search

```bash
uv run cli/semantic_search_cli.py embed_chunks
uv run cli/semantic_search_cli.py search_chunked "bear wilderness survival" --limit 5
```

---

## Hybrid Search CLI

Hybrid search combines:

* BM25 keyword results (InvertedIndex)
* semantic chunk results (ChunkedSemanticSearch)

### Normalize (min-max)

```bash
uv run cli/hybrid_search_cli.py normalize 0.5 2.3 1.2 0.5 0.1
```

### Weighted hybrid search

```bash
uv run cli/hybrid_search_cli.py weighted-search "paddington bear london" --alpha 0.5 --limit 5
```

Example output:

```
1. Paddington
   Hybrid Score: 1.000
   BM25: 1.000, Semantic: 1.000
   Deep in the rainforests of Peru...
```

### RRF hybrid search

```bash
uv run cli/hybrid_search_cli.py rrf-search "dinosaur park" -k 60 --limit 5
```

Outputs include:

* RRF score
* BM25 rank + Semantic rank
* description snippet

---

### Query enhancement (Gemini)

Enhancement modes:

* `spell`
* `rewrite`
* `expand`

Examples:

```bash
uv run cli/hybrid_search_cli.py rrf-search "famly moive abot bairs" --enhance spell --limit 5
uv run cli/hybrid_search_cli.py rrf-search "movie about bear in london with marmalade" --enhance rewrite --limit 5
uv run cli/hybrid_search_cli.py rrf-search "scary bear movie" --enhance expand --limit 5
```

The CLI prints:

```
Enhanced query (spell): '...' -> '...'
```

---

### Re-ranking

`--rerank-method` options:

* `individual` (Gemini call per doc → slow, rate-limit sensitive)
* `batch` (single Gemini call returning ranked IDs → fast)
* `cross_encoder` (local model → no API calls)

Examples:

```bash
uv run cli/hybrid_search_cli.py rrf-search "family movie about bears in the woods" --rerank-method batch --limit 3
uv run cli/hybrid_search_cli.py rrf-search "dinosaur" --rerank-method cross_encoder --limit 5
```

Note on speed:

* Gemini free tier often limits to ~**5 requests/minute** per model, so `individual` can feel slow.
* Prefer `batch` or `cross_encoder` for quick iteration.

---

## Evaluation CLI

Evaluates RRF search against `data/golden_dataset.json`:

```bash
uv run cli/evaluation_cli.py --limit 5
```

Prints per query:

* Precision@k
* Recall@k
* F1 Score
* Retrieved titles
* Relevant titles (golden dataset)

---

## Augmented Generation (RAG) CLI

### RAG: search + generate answer

```bash
uv run cli/augmented_generation_cli.py rag "dinosaur park movie"
```

### Summarize results with Gemini

```bash
uv run cli/augmented_generation_cli.py summarize "dinosaur park movie" --limit 5
```

### Citations-aware answer

```bash
uv run cli/augmented_generation_cli.py citations "best bear movies for kids" --limit 5
```

### Conversational Q&A

```bash
uv run cli/augmented_generation_cli.py question "What should I watch if I liked Jurassic Park?" --limit 5
```

---

## Image Query Rewrite (Gemini) CLI

Rewrite a search query using an image + text query:

```bash
uv run cli/describe_image_cli.py --image data/paddington.jpeg --query "bear movie"
```

Prints:

* rewritten query
* total tokens (if returned)

---

## Multimodal (CLIP) Search CLI

Uses CLIP to embed an image and compares it against embeddings of movie texts.

### Verify image embedding

```bash
uv run cli/multimodal_search_cli.py verify_image_embedding data/paddington.jpeg
```

### Image search

```bash
uv run cli/multimodal_search_cli.py image_search data/paddington.jpeg
```

Output example:

```
1. Paddington (similarity: 0.722)
   Deep in the rainforests of Peru...

2. ...
```

---

## Git Hygiene

Recommended `.gitignore` entries:

```gitignore
.env
cache/
*.npy
*.pkl
.idea/
.DS_Store
__pycache__/
.venv/
```

Suggested commits:

* `cli/`
* `data/` (including `movies.json` if under GitHub limits)
* `pyproject.toml`, `uv.lock`, `README.md`

Never commit:

* `.env`
* `cache/`
* IDE/system files (`.idea/`, `.DS_Store`)

---

## Troubleshooting

### `SyntaxError: invalid syntax` at `match`

You are on Python < 3.10. Check:

```bash
python3 --version
```

### Gemini `429 RESOURCE_EXHAUSTED`

You hit rate limits. Fix options:

* Prefer `--rerank-method batch`
* Prefer `--rerank-method cross_encoder` (no API usage)
* If you must use `individual`, increase the delay/throttle if your CLI supports it

### Model download warnings

First run downloads SentenceTransformers/CrossEncoder models. Later runs load from cache.

### Embeddings not updating after code changes

Clear cache and rebuild:

```bash
rm -rf cache/*
```

Then rerun your relevant build/verify commands.
