#!/usr/bin/env python3

import argparse
import math
from lib.keyword_search import (
    search_command,
    InvertedIndex,
    bm25_idf_command,
    bm25_tf_command,
    BM25_K1,
)
from lib.search_utils import BM25_B, DEFAULT_SEARCH_LIMIT


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("build", help="Build and cache the inverted index")

    search_parser = subparsers.add_parser("search", help="Search movies using keyword index")
    search_parser.add_argument("query", type=str, help="Search query")

    tf_parser = subparsers.add_parser("tf", help="Get term frequency for a document and term")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term (single token)")

    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency for a term")
    idf_parser.add_argument("term", type=str, help="Term (single token)")

    tfidf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF score for a document and term")
    tfidf_parser.add_argument("doc_id", type=int, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Term (single token)")

    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    bm25_tf_parser = subparsers.add_parser(
        "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter")

    bm25search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Number of results to return")

    args = parser.parse_args()

    match args.command:
        case "build":
            inv = InvertedIndex()
            inv.build()
            inv.save()
            print("Built index and saved to cache/ (including term frequencies and doc lengths).")

        case "search":
            print("Searching for:", args.query)
            results = search_command(args.query)
            for res in results:
                print(f"{res['id']}: {res['title']}")

        case "tf":
            inv = InvertedIndex()
            try:
                inv.load()
            except FileNotFoundError:
                print("Error: index not found. Run `build` first.")
                raise SystemExit(1)
            tf = inv.get_tf(args.doc_id, args.term)
            print(tf)

        case "idf":
            inv = InvertedIndex()
            try:
                inv.load()
            except FileNotFoundError:
                print("Error: index not found. Run `build` first.")
                raise SystemExit(1)
            total_doc_count = len(inv.docmap)
            term_match_doc_count = len(inv.get_documents(args.term))
            idf = math.log((total_doc_count + 1) / (term_match_doc_count + 1))
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")

        case "tfidf":
            inv = InvertedIndex()
            try:
                inv.load()
            except FileNotFoundError:
                print("Error: index not found. Run `build` first.")
                raise SystemExit(1)
            tf = inv.get_tf(args.doc_id, args.term)
            total_doc_count = len(inv.docmap)
            term_match_doc_count = len(inv.get_documents(args.term))
            idf = math.log((total_doc_count + 1) / (term_match_doc_count + 1))
            tf_idf = tf * idf
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")

        case "bm25idf":
            try:
                bm25idf = bm25_idf_command(args.term)
            except FileNotFoundError:
                print("Error: index not found. Run `build` first.")
                raise SystemExit(1)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")

        case "bm25tf":
            try:
                bm25tf = bm25_tf_command(args.doc_id, args.term, k1=args.k1, b=args.b)
            except FileNotFoundError:
                print("Error: index not found. Run `build` first.")
                raise SystemExit(1)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25tf:.2f}")

        case "bm25search":
            inv = InvertedIndex()
            try:
                inv.load()
            except FileNotFoundError:
                print("Error: index not found. Run `build` first.")
                raise SystemExit(1)

            ranked = inv.bm25_search(args.query, args.limit)
            for i, (doc_id, score) in enumerate(ranked, 1):
                title = inv.docmap[doc_id]["title"]
                print(f"{i}. ({doc_id}) {title} - Score: {score:.2f}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
