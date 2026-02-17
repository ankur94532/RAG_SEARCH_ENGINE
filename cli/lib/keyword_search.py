from .search_utils import DEFAULT_SEARCH_LIMIT, load_movies, CACHE_DIR, BM25_B
import string
import pickle
import os
from pathlib import Path
from collections import Counter
import math
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

BM25_K1 = 1.5


class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = {}
        self.docmap: dict[int, dict] = {}
        self.term_frequencies: dict[int, Counter] = {}

        self.doc_lengths: dict[int, int] = {}
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")

        self._stopwords_list = load_stopwords()
        self._stopwords_set = set(w.strip() for w in self._stopwords_list if w and w.strip())

    def __add_document(self, doc_id: int, text: str) -> None:
        text = preprocess_text(text)
        tokens = remove_stopwords(tokenize(text), self._stopwords_set)
        tokens = [stemmer.stem(t) for t in tokens]

        self.doc_lengths[doc_id] = len(tokens)

        tf_counter = self.term_frequencies.setdefault(doc_id, Counter())
        for tok in tokens:
            self.index.setdefault(tok, set()).add(doc_id)
            tf_counter[tok] += 1

    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def get_documents(self, term: str) -> list[int]:
        term = preprocess_text(term)
        toks = remove_stopwords(tokenize(term), self._stopwords_set)
        if not toks:
            return []
        tok = stemmer.stem(toks[0])
        return sorted(self.index.get(tok, set()))

    def get_tf(self, doc_id: int, term: str) -> int:
        term = preprocess_text(term)
        toks = remove_stopwords(tokenize(term), self._stopwords_set)

        if len(toks) > 1:
            raise ValueError("Expected a single token term for get_tf().")
        if len(toks) == 0:
            return 0

        tok = stemmer.stem(toks[0])
        counter = self.term_frequencies.get(doc_id)
        if counter is None:
            return 0
        return int(counter.get(tok, 0))

    def get_bm25_idf(self, term: str) -> float:
        term = preprocess_text(term)
        toks = tokenize(term)
        if len(toks) != 1:
            raise ValueError("Expected a single token term for get_bm25_idf().")

        toks = remove_stopwords(toks, self._stopwords_set)
        if len(toks) == 0:
            df = 0
        else:
            tok = stemmer.stem(toks[0])
            df = len(self.index.get(tok, set()))

        N = len(self.docmap)
        return math.log((N - df + 0.5) / (df + 0.5) + 1)

    def get_bm25_tf(self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
        tf = self.get_tf(doc_id, term)
        if tf <= 0:
            return 0.0

        dl = self.doc_lengths.get(doc_id, 0)
        avgdl = self.__get_avg_doc_length()

        if avgdl > 0:
            norm = (1 - b) + b * (dl / avgdl)
        else:
            norm = 1.0

        denom = tf + k1 * norm
        return (tf * (k1 + 1)) / denom

    def bm25(self, doc_id: int, term: str) -> float:
        bm25_tf = self.get_bm25_tf(doc_id, term)
        bm25_idf = self.get_bm25_idf(term)
        return bm25_tf * bm25_idf

    def bm25_search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[tuple[int, float]]:
        query = preprocess_text(query)
        query_tokens = remove_stopwords(tokenize(query), self._stopwords_set)
        query_tokens = [stemmer.stem(t) for t in query_tokens]

        scores: dict[int, float] = {}

        candidate_docs: set[int] = set()
        for tok in query_tokens:
            candidate_docs.update(self.index.get(tok, set()))

        for doc_id in candidate_docs:
            total = 0.0
            for tok in query_tokens:
                total += self.bm25(doc_id, tok)
            scores[doc_id] = total

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:limit]

    def build(self) -> None:
        movies = load_movies()
        for m in movies:
            doc_id = int(m["id"])
            self.docmap[doc_id] = m
            text = f"{m['title']} {m['description']}"
            self.__add_document(doc_id, text)

    def save(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)

        with open(os.path.join(CACHE_DIR, "index.pkl"), "wb") as f:
            pickle.dump(self.index, f)

        with open(os.path.join(CACHE_DIR, "docmap.pkl"), "wb") as f:
            pickle.dump(self.docmap, f)

        with open(os.path.join(CACHE_DIR, "term_frequencies.pkl"), "wb") as f:
            pickle.dump(self.term_frequencies, f)

        with open(self.doc_lengths_path, "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self) -> None:
        idx_path = os.path.join(CACHE_DIR, "index.pkl")
        docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        tf_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")

        if (
            not os.path.exists(idx_path)
            or not os.path.exists(docmap_path)
            or not os.path.exists(tf_path)
            or not os.path.exists(self.doc_lengths_path)
        ):
            raise FileNotFoundError("Index files not found. Run the build command first.")

        with open(idx_path, "rb") as f:
            self.index = pickle.load(f)

        with open(docmap_path, "rb") as f:
            self.docmap = pickle.load(f)

        with open(tf_path, "rb") as f:
            self.term_frequencies = pickle.load(f)

        with open(self.doc_lengths_path, "rb") as f:
            self.doc_lengths = pickle.load(f)


def bm25_idf_command(term: str) -> float:
    inv = InvertedIndex()
    inv.load()
    return inv.get_bm25_idf(term)


def bm25_tf_command(doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
    inv = InvertedIndex()
    inv.load()
    return inv.get_bm25_tf(doc_id, term, k1=k1, b=b)


def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    inv = InvertedIndex()
    try:
        inv.load()
    except FileNotFoundError:
        print("Error: index not found. Run `build` first.")
        raise SystemExit(1)

    query = preprocess_text(query)
    query_tokens = remove_stopwords(tokenize(query), inv._stopwords_set)
    query_tokens = [stemmer.stem(t) for t in query_tokens]

    results: list[dict] = []
    seen: set[int] = set()

    for tok in query_tokens:
        doc_ids = inv.get_documents(tok)
        for doc_id in doc_ids:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            results.append(inv.docmap[doc_id])
            if len(results) >= limit:
                return results

    return results


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


def tokenize(text: str) -> list[str]:
    return [t for t in text.split() if t]


def load_stopwords() -> list[str]:
    candidates = [
        Path("data/stopwords.txt"),
        Path(__file__).resolve().parent / "data" / "stopwords.txt",
        Path(__file__).resolve().parent.parent / "data" / "stopwords.txt",
    ]
    for p in candidates:
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return f.read().splitlines()
    raise FileNotFoundError("Could not find data/stopwords.txt")


def remove_stopwords(tokens: list[str], stopwords) -> list[str]:
    stop = stopwords if isinstance(stopwords, set) else set(
        w.strip() for w in stopwords if w and w.strip()
    )
    return [t for t in tokens if t not in stop]
