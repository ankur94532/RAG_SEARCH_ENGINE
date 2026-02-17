import os

from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch
from .search_utils import CACHE_DIR


def hybrid_score(bm25_score, semantic_score, alpha=0.5):
    return alpha * bm25_score + (1 - alpha) * semantic_score


def rrf_score(rank, k=60):
    return 1 / (k + rank)


def normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []

    mn = min(scores)
    mx = max(scores)

    if mn == mx:
        return [1.0 for _ in scores]

    return [(s - mn) / (mx - mn) for s in scores]


class HybridSearch:
    def __init__(self, documents):
        self.documents = documents

        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()

        index_path = getattr(self.idx, "index_path", os.path.join(CACHE_DIR, "index.pkl"))
        if not os.path.exists(index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query, limit):
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query, alpha, limit=5):
        big_limit = max(1, limit) * 500

        bm25_results = self._bm25_search(query, big_limit)
        semantic_results = self.semantic_search.search_chunks(query, limit=big_limit)

        bm25_doc_ids = [doc_id for (doc_id, _) in bm25_results]
        bm25_scores = [score for (_, score) in bm25_results]
        bm25_norm = normalize(bm25_scores)
        bm25_norm_map = {doc_id: score for doc_id, score in zip(bm25_doc_ids, bm25_norm)}

        sem_doc_ids = [int(r["id"]) for r in semantic_results]
        sem_scores = [float(r["score"]) for r in semantic_results]
        sem_norm = normalize(sem_scores)
        sem_norm_map = {doc_id: score for doc_id, score in zip(sem_doc_ids, sem_norm)}

        doc_map = {int(d["id"]): d for d in self.documents}
        all_doc_ids = set(bm25_norm_map.keys()) | set(sem_norm_map.keys())

        combined = []
        for doc_id in all_doc_ids:
            doc = doc_map.get(doc_id)
            if not doc:
                continue

            k_score = bm25_norm_map.get(doc_id, 0.0)
            s_score = sem_norm_map.get(doc_id, 0.0)
            h_score = hybrid_score(k_score, s_score, alpha=alpha)

            combined.append(
                {
                    "id": doc_id,
                    "title": doc.get("title", ""),
                    "description": (doc.get("description") or ""),
                    "bm25": float(k_score),
                    "semantic": float(s_score),
                    "hybrid": float(h_score),
                }
            )

        combined.sort(key=lambda x: x["hybrid"], reverse=True)
        return combined

    def rrf_search(self, query, k, limit=10):
        big_limit = max(1, limit) * 500

        bm25_results = self._bm25_search(query, big_limit)
        semantic_results = self.semantic_search.search_chunks(query, limit=big_limit)

        doc_map = {int(d["id"]): d for d in self.documents}

        combined: dict[int, dict] = {}

        for rank, (doc_id, _) in enumerate(bm25_results, start=1):
            doc_id = int(doc_id)
            doc = doc_map.get(doc_id)
            if not doc:
                continue

            if doc_id not in combined:
                combined[doc_id] = {
                    "id": doc_id,
                    "title": doc.get("title", ""),
                    "description": (doc.get("description") or ""),
                    "bm25_rank": None,
                    "semantic_rank": None,
                    "rrf": 0.0,
                }

            combined[doc_id]["bm25_rank"] = rank
            combined[doc_id]["rrf"] += rrf_score(rank, k=k)

        for rank, res in enumerate(semantic_results, start=1):
            doc_id = int(res["id"])
            doc = doc_map.get(doc_id)
            if not doc:
                continue

            if doc_id not in combined:
                combined[doc_id] = {
                    "id": doc_id,
                    "title": doc.get("title", ""),
                    "description": (doc.get("description") or ""),
                    "bm25_rank": None,
                    "semantic_rank": None,
                    "rrf": 0.0,
                }

            combined[doc_id]["semantic_rank"] = rank
            combined[doc_id]["rrf"] += rrf_score(rank, k=k)

        results = list(combined.values())
        results.sort(key=lambda x: x["rrf"], reverse=True)
        return results
