import os
import re
import json
import numpy as np
from sentence_transformers import SentenceTransformer

from .search_utils import load_movies, CACHE_DIR

SCORE_PRECISION = 4


def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


def semantic_chunk_text(text: str, max_chunk_size: int = 4, overlap: int = 0) -> list[str]:
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= max_chunk_size:
        raise ValueError("overlap must be less than max_chunk_size")

    stripped = (text or "").strip()
    if stripped == "":
        return []

    raw_sentences = re.split(r"(?<=[.!?])\s+", stripped)

    if len(raw_sentences) == 1 and not raw_sentences[0].rstrip().endswith((".", "!", "?")):
        raw_sentences = [stripped]

    sentences: list[str] = []
    for s in raw_sentences:
        s2 = s.strip()
        if s2:
            sentences.append(s2)

    if not sentences:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(sentences):
        end = start + max_chunk_size
        chunk = " ".join(sentences[start:end]).strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(sentences):
            break
        start = end - overlap

    return chunks



class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)

        self.embeddings = None
        self.documents = None
        self.document_map: dict[int, dict] = {}

        self.embeddings_path = os.path.join(CACHE_DIR, "movie_embeddings.npy")

    def generate_embedding(self, text: str):
        if text is None or text.strip() == "":
            raise ValueError("Input text cannot be empty or whitespace.")

        embedding = self.model.encode([text])[0]
        return embedding

    def build_embeddings(self, documents: list[dict]):
        self.documents = documents
        self.document_map = {}

        for doc in documents:
            doc_id = int(doc["id"])
            self.document_map[doc_id] = doc

        movie_texts = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.embeddings = self.model.encode(movie_texts, show_progress_bar=True)

        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(self.embeddings_path, self.embeddings)

        return self.embeddings

    def load_or_create_embeddings(self, documents: list[dict]):
        self.documents = documents
        self.document_map = {}

        for doc in documents:
            doc_id = int(doc["id"])
            self.document_map[doc_id] = doc

        if os.path.exists(self.embeddings_path):
            self.embeddings = np.load(self.embeddings_path)
            if len(self.embeddings) == len(documents):
                return self.embeddings

        return self.build_embeddings(documents)

    def search(self, query: str, limit: int = 5) -> list[dict]:
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")

        query_embedding = self.generate_embedding(query)

        scored = []
        for i, doc_vec in enumerate(self.embeddings):
            doc = self.documents[i]
            score = cosine_similarity(query_embedding, doc_vec)
            scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, doc in scored[:limit]:
            results.append(
                {
                    "score": float(score),
                    "title": doc["title"],
                    "description": doc["description"],
                }
            )
        return results


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name="all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

        self.chunk_embeddings_path = os.path.join(CACHE_DIR, "chunk_embeddings.npy")
        self.chunk_metadata_path = os.path.join(CACHE_DIR, "chunk_metadata.json")

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
        for doc in documents:
            self.document_map[int(doc["id"])] = doc

        all_chunks: list[str] = []
        chunk_metadata: list[dict] = []

        for movie_idx, doc in enumerate(documents):
            desc = (doc.get("description") or "").strip()
            if not desc:
                continue

            chunks = semantic_chunk_text(desc, max_chunk_size=4, overlap=1)
            total_chunks = len(chunks)

            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                chunk_metadata.append(
                    {
                        "movie_idx": movie_idx,
                        "chunk_idx": chunk_idx,
                        "total_chunks": total_chunks,
                    }
                )

        self.chunk_embeddings = self.model.encode(all_chunks)
        self.chunk_metadata = chunk_metadata

        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(self.chunk_embeddings_path, self.chunk_embeddings)

        with open(self.chunk_metadata_path, "w", encoding="utf-8") as f:
            json.dump({"chunks": chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2)

        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
        for doc in documents:
            self.document_map[int(doc["id"])] = doc

        if os.path.exists(self.chunk_embeddings_path) and os.path.exists(self.chunk_metadata_path):
            self.chunk_embeddings = np.load(self.chunk_embeddings_path)

            with open(self.chunk_metadata_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.chunk_metadata = data.get("chunks", [])

            return self.chunk_embeddings

        return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10) -> list[dict]:
        if self.chunk_embeddings is None or self.chunk_metadata is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_chunk_embeddings` first.")

        query_embedding = self.generate_embedding(query)

        chunk_scores: list[dict] = []
        for global_chunk_idx, chunk_vec in enumerate(self.chunk_embeddings):
            meta = self.chunk_metadata[global_chunk_idx]
            score = cosine_similarity(query_embedding, chunk_vec)
            chunk_scores.append(
                {
                    "chunk_idx": meta["chunk_idx"],
                    "movie_idx": meta["movie_idx"],
                    "score": float(score),
                }
            )

        movie_best: dict[int, dict] = {}
        for cs in chunk_scores:
            mi = cs["movie_idx"]
            if mi not in movie_best or cs["score"] > movie_best[mi]["score"]:
                movie_best[mi] = cs

        ranked = sorted(movie_best.items(), key=lambda x: x[1]["score"], reverse=True)[:limit]

        results: list[dict] = []
        for movie_idx, best in ranked:
            doc = self.documents[movie_idx]
            doc_id = int(doc["id"])
            title = doc.get("title", "")
            description = (doc.get("description") or "")
            results.append(
                {
                    "id": doc_id,
                    "title": title,
                    "document": description[:100],
                    "score": round(best["score"], SCORE_PRECISION),
                    "metadata": {
                        "chunk_idx": best["chunk_idx"],
                        "movie_idx": movie_idx,
                    },
                }
            )

        return results


def verify_model() -> None:
    ss = SemanticSearch()
    print(f"Model loaded: {ss.model}")
    print(f"Max sequence length: {ss.model.max_seq_length}")


def embed_text(text: str) -> None:
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def verify_embeddings() -> None:
    ss = SemanticSearch()
    documents = load_movies()
    embeddings = ss.load_or_create_embeddings(documents)

    print(f"Number of docs:   {len(documents)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")


def embed_query_text(query: str) -> None:
    ss = SemanticSearch()
    embedding = ss.generate_embedding(query)

    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")
