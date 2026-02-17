#!/usr/bin/env python3

import argparse
import os
import time
import re

from lib.hybrid_search import HybridSearch

GEMINI_MIN_INTERVAL_SECONDS = float(os.environ.get("GEMINI_MIN_INTERVAL_SECONDS", "13"))
_last_gemini_call_ts = 0.0


def _throttle_gemini() -> None:
    global _last_gemini_call_ts
    now = time.monotonic()
    wait = (_last_gemini_call_ts + GEMINI_MIN_INTERVAL_SECONDS) - now
    if wait > 0:
        time.sleep(wait)
    _last_gemini_call_ts = time.monotonic()


def _get_gemini_client():
    from dotenv import load_dotenv
    from google import genai

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError('Missing GEMINI_API_KEY. Put it in .env as: GEMINI_API_KEY="..."')
    return genai.Client(api_key=api_key)


def _extract_retry_seconds(err_text: str):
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
    for attempt in range(max_retries):
        try:
            _throttle_gemini()
            resp = client.models.generate_content(model=model, contents=prompt)
            return (getattr(resp, "text", "") or "").strip()
        except Exception as e:
            msg = str(e)
            if "RESOURCE_EXHAUSTED" in msg or "429" in msg:
                delay = _extract_retry_seconds(msg)
                if delay is None:
                    delay = min(60.0, 5.0 * (2 ** attempt))
                time.sleep(delay)
                continue
            raise
    return ""


def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser("rag", help="Perform RAG (search + generate answer)")
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize_parser = subparsers.add_parser("summarize", help="Summarize search results for a query")
    summarize_parser.add_argument("query", type=str, help="Search query to summarize")
    summarize_parser.add_argument("--limit", type=int, default=5, help="Number of search results to summarize")

    citations_parser = subparsers.add_parser("citations", help="Answer with citations based on retrieved documents")
    citations_parser.add_argument("query", type=str, help="Search query to answer with citations")
    citations_parser.add_argument("--limit", type=int, default=5, help="Number of search results to use")

    question_parser = subparsers.add_parser("question", help="Conversational Q&A based on retrieved documents")
    question_parser.add_argument("question", type=str, help="User question")
    question_parser.add_argument("--limit", type=int, default=5, help="Number of search results to use")

    args = parser.parse_args()

    match args.command:
        case "rag":
            from lib.search_utils import load_movies

            query = args.query
            documents = load_movies()
            hs = HybridSearch(documents)
            results = hs.rrf_search(query, k=60, limit=5)[:5]

            print("Search Results:")
            for r in results:
                print(f"  - {r.get('title', '')}")

            docs_lines = []
            for i, r in enumerate(results, 1):
                title = r.get("title", "")
                doc_text = (r.get("document") or r.get("description") or "").strip()
                docs_lines.append(f"{i}. {title}: {doc_text}")
            docs = "\n".join(docs_lines)

            prompt = f"""Answer the question or provide information based on the provided documents. This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Query: {query}

Documents:
{docs}

Provide a comprehensive answer that addresses the query:"""

            client = _get_gemini_client()
            answer = gemini_generate_text(client, prompt)

            print("\nRAG Response:")
            print(answer)

        case "summarize":
            from lib.search_utils import load_movies

            query = args.query
            limit = args.limit

            documents = load_movies()
            hs = HybridSearch(documents)
            results = hs.rrf_search(query, k=60, limit=limit)[:limit]

            print("Search Results:")
            for r in results:
                print(f"  - {r.get('title', '')}")

            lines = []
            for i, r in enumerate(results, 1):
                title = r.get("title", "")
                doc_text = (r.get("document") or r.get("description") or "").strip()
                lines.append(f"{i}. {title}: {doc_text}")
            results_text = "\n".join(lines)

            prompt = f"""
Provide information useful to this query by synthesizing information from multiple search results in detail.
The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
This should be tailored to Hoopla users. Hoopla is a movie streaming service.
Query: {query}
Search Results:
{results_text}
Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
""".strip()

            client = _get_gemini_client()
            summary = gemini_generate_text(client, prompt)

            print("\nLLM Summary:")
            print(summary)

        case "citations":
            from lib.search_utils import load_movies

            query = args.query
            limit = args.limit

            movies = load_movies()
            hs = HybridSearch(movies)
            results = hs.rrf_search(query, k=60, limit=limit)[:limit]

            print("Search Results:")
            for r in results:
                print(f"  - {r.get('title', '')}")

            doc_lines = []
            for i, r in enumerate(results, 1):
                title = r.get("title", "")
                doc_text = (r.get("document") or r.get("description") or "").strip()
                doc_lines.append(f"[{i}] {title}: {doc_text}")
            documents_block = "\n".join(doc_lines)

            prompt = f"""Answer the question or provide information based on the provided documents.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

Query: {query}

Documents:
{documents_block}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources using [1], [2], etc. format when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the documents, say "I don't have enough information"
- Be direct and informative

Answer:"""

            client = _get_gemini_client()
            answer = gemini_generate_text(client, prompt)

            print("\nLLM Answer:")
            print(answer)

        case "question":
            from lib.search_utils import load_movies

            question = args.question
            limit = args.limit

            movies = load_movies()
            hs = HybridSearch(movies)
            results = hs.rrf_search(question, k=60, limit=limit)[:limit]

            print("Search Results:")
            for r in results:
                print(f"  - {r.get('title', '')}")

            ctx_lines = []
            for i, r in enumerate(results, 1):
                title = r.get("title", "")
                doc_text = (r.get("document") or r.get("description") or "").strip()
                ctx_lines.append(f"{i}. {title}: {doc_text}")
            context = "\n".join(ctx_lines)

            prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Question: {question}

Documents:
{context}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""

            client = _get_gemini_client()
            answer = gemini_generate_text(client, prompt)

            print("\nAnswer:")
            print(answer)

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
