#!/usr/bin/env python3

import argparse
import re
from lib.semantic_search import (
    verify_model,
    embed_text,
    verify_embeddings,
    embed_query_text,
    SemanticSearch,
    ChunkedSemanticSearch,
)
from lib.search_utils import load_movies


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 0) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")

    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))

        if end >= len(words):
            break

        start = end - overlap

    return chunks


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



def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify the embedding model loads correctly")

    embed_parser = subparsers.add_parser("embed_text", help="Generate an embedding for the given text")
    embed_parser.add_argument("text", type=str, help="Text to embed")

    subparsers.add_parser("verify_embeddings", help="Build/load embeddings and print their shape")

    embedq_parser = subparsers.add_parser("embedquery", help="Generate an embedding for a search query")
    embedq_parser.add_argument("query", type=str, help="Query to embed")

    search_parser = subparsers.add_parser("search", help="Semantic search over movies using embeddings")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")

    chunk_parser = subparsers.add_parser("chunk", help="Chunk text into groups of words")
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument("--chunk-size", type=int, default=200, help="Number of words per chunk")
    chunk_parser.add_argument("--overlap", type=int, default=0, help="Number of overlapping words between chunks")

    semantic_chunk_parser = subparsers.add_parser("semantic_chunk", help="Chunk text into groups of sentences")
    semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk")
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, default=4, help="Max sentences per chunk")
    semantic_chunk_parser.add_argument("--overlap", type=int, default=0, help="Overlapping sentences between chunks")

    embed_chunks_parser = subparsers.add_parser("embed_chunks", help="Build/load chunk embeddings for movie descriptions")

    search_chunked_parser = subparsers.add_parser("search_chunked", help="Search movies using chunked embeddings")
    search_chunked_parser.add_argument("query", type=str, help="Search query")
    search_chunked_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()

        case "embed_text":
            embed_text(args.text)

        case "verify_embeddings":
            verify_embeddings()

        case "embedquery":
            embed_query_text(args.query)

        case "search":
            ss = SemanticSearch()
            documents = load_movies()
            ss.load_or_create_embeddings(documents)

            results = ss.search(args.query, args.limit)
            for i, res in enumerate(results, 1):
                print(f"{i}. {res['title']} (score: {res['score']:.4f})")
                print(f"   {res['description']}\n")

        case "chunk":
            chunks = chunk_text(args.text, args.chunk_size, args.overlap)
            print(f"Chunking {len(args.text)} characters")
            for i, c in enumerate(chunks, 1):
                print(f"{i}. {c}")

        case "semantic_chunk":
            chunks = semantic_chunk_text(args.text, args.max_chunk_size, args.overlap)
            print(f"Semantically chunking {len(args.text)} characters")
            for i, c in enumerate(chunks, 1):
                print(f"{i}. {c}")

        case "embed_chunks":
            documents = load_movies()
            css = ChunkedSemanticSearch()
            embeddings = css.load_or_create_chunk_embeddings(documents)
            print(f"Generated {len(embeddings)} chunked embeddings")

        case "search_chunked":
            documents = load_movies()
            css = ChunkedSemanticSearch()
            css.load_or_create_chunk_embeddings(documents)

            results = css.search_chunks(args.query, limit=args.limit)
            for i, res in enumerate(results, 1):
                print(f"\n{i}. {res['title']} (score: {res['score']:.4f})")
                print(f"   {res['document']}...")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
