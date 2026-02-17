#!/usr/bin/env python3

import argparse
import re
import time
import os
import json

from lib.hybrid_search import HybridSearch

# Global throttle to avoid free-tier 5 req/min limit (≈ 12s between calls).
GEMINI_MIN_INTERVAL_SECONDS = float(os.environ.get("GEMINI_MIN_INTERVAL_SECONDS", "13"))
_last_gemini_call_ts = 0.0


def _throttle_gemini() -> None:
    global _last_gemini_call_ts
    now = time.monotonic()
    wait = (_last_gemini_call_ts + GEMINI_MIN_INTERVAL_SECONDS) - now
    if wait > 0:
        time.sleep(wait)
    _last_gemini_call_ts = time.monotonic()


def min_max_normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []

    mn = min(scores)
    mx = max(scores)

    if mn == mx:
        return [1.0 for _ in scores]

    return [(s - mn) / (mx - mn) for s in scores]


def _get_gemini_client():
    from dotenv import load_dotenv
    from google import genai

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError('Missing GEMINI_API_KEY. Put it in .env as: GEMINI_API_KEY="..."')

    return genai.Client(api_key=api_key)


def _clean_llm_query(text: str, fallback: str) -> str:
    s = (text or "").strip()
    if not s:
        return fallback

    s = s.strip().strip('"').strip("'").strip()

    for line in s.splitlines():
        line = line.strip().strip('"').strip("'").strip()
        if line:
            return line

    return fallback


def _parse_llm_score(text: str) -> float:
    s = (text or "").strip()
    if not s:
        return 0.0

    s = s.splitlines()[0].strip().strip('"').strip("'").strip()

    try:
        score = float(s)
    except Exception:
        return 0.0

    # clamp to 0..10 just in case
    if score < 0:
        score = 0.0
    if score > 10:
        score = 10.0
    return score


def _extract_retry_seconds(err_text: str):
    """
    Tries to parse Gemini error text like:
    - "Please retry in 31.006492814s."
    - "retryDelay': '31s'"
    Returns float seconds or None.
    """
    if not err_text:
        return None

    m = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", err_text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            pass

    m = re.search(r"retryDelay[^0-9]*([0-9]+)s", err_text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            pass

    return None


def gemini_generate_text(client, prompt: str, model: str = "gemini-2.5-flash", max_retries: int = 6) -> str:
    """
    Calls Gemini with automatic handling of 429 RESOURCE_EXHAUSTED.
    Uses a global throttle to avoid hitting the free-tier RPM limit.
    If a retry delay is provided by the error message, we sleep that long and retry.
    """
    for attempt in range(max_retries):
        try:
            _throttle_gemini()
            resp = client.models.generate_content(model=model, contents=prompt)
            return (getattr(resp, "text", "") or "").strip()
        except Exception as e:
            msg = str(e)

            # 429 / quota exceeded
            if "RESOURCE_EXHAUSTED" in msg or "429" in msg:
                delay = _extract_retry_seconds(msg)
                if delay is None:
                    # fallback exponential backoff (5, 10, 20, 40, 60...)
                    delay = min(60.0, 5.0 * (2 ** attempt))
                time.sleep(delay)
                continue

            raise

    return ""


def _extract_json_list(text: str) -> list:
    """
    The prompt asks for ONLY a JSON list, but models sometimes add whitespace or extra lines.
    This tries:
      1) json.loads(text)
      2) extract first [...] substring and json.loads it
    Returns list or raises ValueError.
    """
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Empty LLM response")

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    m = re.search(r"\[[\s\S]*\]", raw)
    if not m:
        raise ValueError("Could not find JSON list in LLM response")

    parsed = json.loads(m.group(0))
    if not isinstance(parsed, list):
        raise ValueError("LLM response JSON was not a list")

    return parsed


def enhance_query_spell(query: str) -> str:
    client = _get_gemini_client()

    prompt = f"""Fix any spelling errors in this movie search query.

Only correct obvious typos. Don't change correctly spelled words.

Query: "{query}"

If no errors, return the original query.
Corrected:"""

    text = gemini_generate_text(client, prompt)
    return _clean_llm_query(text, query)


def enhance_query_rewrite(query: str) -> str:
    client = _get_gemini_client()

    prompt = f"""Rewrite this movie search query to be more specific and searchable.

Original: "{query}"

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep it concise (under 10 words)
- It should be a google style search query that's very specific
- Don't use boolean logic

Examples:

- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

Rewritten query:"""

    text = gemini_generate_text(client, prompt)
    return _clean_llm_query(text, query)


def enhance_query_expand(query: str) -> str:
    client = _get_gemini_client()

    prompt = f"""Expand this movie search query with related terms.

Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
This will be appended to the original query.

Examples:

- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
- "action movie with bear" -> "action thriller bear chase fight adventure"
- "comedy with bear" -> "comedy funny bear humor lighthearted"

Query: "{query}"
"""

    text = gemini_generate_text(client, prompt)

    expansions = _clean_llm_query(text, "").strip()
    if not expansions:
        return query
    if expansions.lower() == query.strip().lower():
        return query

    return f"{query} {expansions}".strip()


def rerank_individual(query: str, results: list[dict]) -> list[dict]:
    """
    Adds 'rerank_score' to each result dict by calling Gemini once per doc.
    Throttling happens globally inside gemini_generate_text.
    """
    client = _get_gemini_client()

    reranked = []
    for doc in results:
        doc_text = (doc.get("document") or doc.get("description") or "")[:100]

        prompt = f"""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {doc.get("title", "")} - {doc_text}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Give me ONLY the number in your response, no other text or explanation.

Score:"""

        text = gemini_generate_text(client, prompt)
        score = _parse_llm_score(text)

        doc["rerank_score"] = float(score)
        reranked.append(doc)

    reranked.sort(key=lambda d: (d.get("rerank_score", 0.0), d.get("rrf", 0.0)), reverse=True)
    return reranked


def rerank_batch(query: str, results: list[dict]) -> list[dict]:
    """
    Calls Gemini once with the whole candidate set and expects a JSON list of IDs.
    Adds 'rerank_rank' to each result dict (1 = best).
    """
    client = _get_gemini_client()

    lines = []
    for d in results:
        doc_id = d.get("id")
        title = d.get("title", "")
        doc_text = (d.get("document") or d.get("description") or "")[:100]
        lines.append(f"- {doc_id}: {title} — {doc_text}")
    doc_list_str = "\n".join(lines)

    prompt = f"""Rank these movies by relevance to the search query.

Query: "{query}"

Movies:
{doc_list_str}

Return ONLY the IDs in order of relevance (best match first). Return a valid JSON list, nothing else. For example:

[75, 12, 34, 2, 1]
"""

    text = gemini_generate_text(client, prompt)
    ranked_ids = _extract_json_list(text)

    id_to_rank: dict[int, int] = {}
    rank = 1
    for x in ranked_ids:
        try:
            doc_id = int(x)
        except Exception:
            continue
        if doc_id not in id_to_rank:
            id_to_rank[doc_id] = rank
            rank += 1

    default_rank_start = len(results) + 1
    for i, d in enumerate(results):
        doc_id = d.get("id")
        if isinstance(doc_id, int) and doc_id in id_to_rank:
            d["rerank_rank"] = id_to_rank[doc_id]
        else:
            d["rerank_rank"] = default_rank_start + i

    results.sort(key=lambda d: (d.get("rerank_rank", 10**9), -float(d.get("rrf", 0.0))))
    return results


def rerank_cross_encoder(query: str, results: list[dict]) -> list[dict]:
    """
    Reranks using a local cross-encoder model (no API calls).
    Adds 'cross_encoder_score' to each result dict.
    """
    from sentence_transformers import CrossEncoder

    pairs = []
    for doc in results:
        pairs.append([query, f"{doc.get('title', '')} - {doc.get('document', '')}"])

    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
    scores = cross_encoder.predict(pairs)

    for doc, s in zip(results, scores):
        doc["cross_encoder_score"] = float(s)

    results.sort(key=lambda d: d.get("cross_encoder_score", float("-inf")), reverse=True)
    return results


def _debug_enabled() -> bool:
    v = os.environ.get("DEBUG", "")
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def _dbg(msg: str) -> None:
    if _debug_enabled():
        print(f"[DEBUG] {msg}")


def _format_results_debug(results: list[dict], max_items: int = 5) -> str:
    items = []
    for r in results[:max_items]:
        title = r.get("title", "")
        doc_id = r.get("id", "")
        rrf = r.get("rrf", None)
        bm25_rank = r.get("bm25_rank", None)
        sem_rank = r.get("semantic_rank", None)

        extra = []
        if rrf is not None:
            extra.append(f"rrf={rrf:.4f}" if isinstance(rrf, (float, int)) else f"rrf={rrf}")
        if bm25_rank is not None:
            extra.append(f"bm25_rank={bm25_rank}")
        if sem_rank is not None:
            extra.append(f"semantic_rank={sem_rank}")

        if "rerank_score" in r:
            extra.append(f"rerank_score={r.get('rerank_score', 0.0):.3f}")
        if "rerank_rank" in r:
            extra.append(f"rerank_rank={r.get('rerank_rank')}")
        if "cross_encoder_score" in r:
            extra.append(f"cross_encoder_score={r.get('cross_encoder_score', 0.0):.3f}")

        suffix = f" ({', '.join(extra)})" if extra else ""
        items.append(f"{doc_id}: {title}{suffix}")

    more = "" if len(results) <= max_items else f" ... (+{len(results)-max_items} more)"
    return "; ".join(items) + more


def evaluate_results_with_llm(query: str, results: list[dict]) -> list[int]:
    """
    Uses Gemini to score each result 0-3 for relevance.
    Returns list of ints in same order as results.
    """
    client = _get_gemini_client()

    formatted_results = []
    for r in results:
        title = r.get("title", "")
        doc_id = r.get("id", "")
        doc_text = (r.get("document") or r.get("description") or "")[:120]
        formatted_results.append(f"{doc_id}: {title} - {doc_text}")

    prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{chr(10).join(formatted_results)}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers out than 0, 1, 2, or 3.

Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

[2, 0, 3, 2, 0, 1]"""

    text = gemini_generate_text(client, prompt)
    scores = _extract_json_list(text)

    # sanitize + coerce to ints in [0..3]
    out: list[int] = []
    for s in scores:
        try:
            v = int(s)
        except Exception:
            v = 0
        if v not in (0, 1, 2, 3):
            v = 0
        out.append(v)

    # ensure length matches (pad/truncate)
    if len(out) < len(results):
        out.extend([0] * (len(results) - len(out)))
    if len(out) > len(results):
        out = out[: len(results)]

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize a list of scores using min-max normalization")
    normalize_parser.add_argument("scores", type=float, nargs="*", help="Scores to normalize")

    weighted_parser = subparsers.add_parser("weighted-search", help="Weighted hybrid search (BM25 + semantic)")
    weighted_parser.add_argument("query", type=str, help="Search query")
    weighted_parser.add_argument("--alpha", type=float, default=0.5, help="Weight for BM25 (0..1)")
    weighted_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")

    rrf_parser = subparsers.add_parser("rrf-search", help="Hybrid search using Reciprocal Rank Fusion (RRF)")
    rrf_parser.add_argument("query", type=str, help="Search query")
    rrf_parser.add_argument("-k", type=int, default=60, help="RRF k parameter")
    rrf_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")
    rrf_parser.add_argument(
        "--enhance",
        type=str,
        choices=["spell", "rewrite", "expand"],
        help="Query enhancement method",
    )
    rrf_parser.add_argument(
        "--rerank-method",
        type=str,
        choices=["individual", "batch", "cross_encoder"],
        help="Reranking method",
    )
    rrf_parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Use an LLM to rate the final results 0-3 for relevance",
    )

    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalized = min_max_normalize(args.scores)
            if not normalized:
                return
            for score in normalized:
                print(f"* {score:.4f}")

        case "weighted-search":
            from lib.search_utils import load_movies

            documents = load_movies()
            hs = HybridSearch(documents)

            results = hs.weighted_search(args.query, alpha=args.alpha, limit=args.limit)[: args.limit]

            for i, r in enumerate(results, 1):
                title = r["title"]
                desc = (r["description"] or "")[:100]
                print(f"{i}. {title}")
                print(f"   Hybrid Score: {r['hybrid']:.3f}")
                print(f"   BM25: {r['bm25']:.3f}, Semantic: {r['semantic']:.3f}")
                print(f"   {desc}...")

        case "rrf-search":
            from lib.search_utils import load_movies

            original = args.query
            query = original

            _dbg(f"Original query: '{original}'")

            if args.enhance == "spell":
                enhanced = enhance_query_spell(original)
                _dbg(f"Enhanced query (spell): '{original}' -> '{enhanced}'")
                print(f"Enhanced query (spell): '{original}' -> '{enhanced}'\n")
                query = enhanced
            elif args.enhance == "rewrite":
                enhanced = enhance_query_rewrite(original)
                _dbg(f"Enhanced query (rewrite): '{original}' -> '{enhanced}'")
                print(f"Enhanced query (rewrite): '{original}' -> '{enhanced}'\n")
                query = enhanced
            elif args.enhance == "expand":
                enhanced = enhance_query_expand(original)
                _dbg(f"Enhanced query (expand): '{original}' -> '{enhanced}'")
                print(f"Enhanced query (expand): '{original}' -> '{enhanced}'\n")
                query = enhanced

            _dbg(f"Query after enhancements: '{query}'")

            documents = load_movies()
            hs = HybridSearch(documents)

            fetch_limit = args.limit
            if args.rerank_method in ("individual", "batch", "cross_encoder"):
                fetch_limit = args.limit * 5

            results = hs.rrf_search(query, k=args.k, limit=fetch_limit)[:fetch_limit]

            _dbg(f"Results after RRF search (top {min(len(results), 5)} shown): {_format_results_debug(results, 5)}")

            if args.rerank_method == "individual":
                _dbg(f"Starting re-ranking: method=individual, candidates={len(results)}")
                print(f"Reranking top {fetch_limit} results using individual method...\n")
                results = rerank_individual(query, results)
                results = results[: args.limit]
                _dbg(f"Final results after re-ranking (individual): {_format_results_debug(results, 5)}")

            elif args.rerank_method == "batch":
                _dbg(f"Starting re-ranking: method=batch, candidates={len(results)}")
                print(f"Reranking top {args.limit} results using batch method...\n")
                results = rerank_batch(query, results)
                results = results[: args.limit]
                _dbg(f"Final results after re-ranking (batch): {_format_results_debug(results, 5)}")

            elif args.rerank_method == "cross_encoder":
                _dbg(f"Starting re-ranking: method=cross_encoder, candidates={len(results)}")
                print(f"Reranking top {fetch_limit} results using cross_encoder method...\n")
                results = rerank_cross_encoder(query, results)
                results = results[: args.limit]
                _dbg(f"Final results after re-ranking (cross_encoder): {_format_results_debug(results, 5)}")

            else:
                _dbg("No reranking method provided; using raw RRF results as final results.")

            print(f"Reciprocal Rank Fusion Results for '{query}' (k={args.k}):\n")

            for i, r in enumerate(results[: args.limit], 1):
                title = r.get("title", "")
                desc = (r.get("document") or r.get("description") or "")[:100]
                bm25_rank = r.get("bm25_rank") if r.get("bm25_rank") is not None else 0
                sem_rank = r.get("semantic_rank") if r.get("semantic_rank") is not None else 0

                print(f"{i}. {title}")

                if args.rerank_method == "individual":
                    print(f"   Rerank Score: {r.get('rerank_score', 0.0):.3f}/10")

                if args.rerank_method == "batch":
                    print(f"   Rerank Rank: {int(r.get('rerank_rank', 0))}")

                if args.rerank_method == "cross_encoder":
                    print(f"   Cross Encoder Score: {r.get('cross_encoder_score', 0.0):.3f}")

                print(f"   RRF Score: {r.get('rrf', 0.0):.3f}")
                print(f"   BM25 Rank: {bm25_rank}, Semantic Rank: {sem_rank}")
                print(f"   {desc}...\n")

            # --- Evaluation stage ---
            if args.evaluate:
                _dbg(f"Starting evaluation with LLM for {len(results[:args.limit])} results")
                eval_scores = evaluate_results_with_llm(query, results[: args.limit])

                for i, (r, sc) in enumerate(zip(results[: args.limit], eval_scores), 1):
                    title = r.get("title", "")
                    print(f"{i}. {title}: {sc}/3")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
