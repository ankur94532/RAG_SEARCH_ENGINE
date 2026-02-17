#!/usr/bin/env python3

import argparse

from lib.multimodal_search import verify_image_embedding, image_search_command


def main():
    parser = argparse.ArgumentParser(description="Multimodal Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_parser = subparsers.add_parser(
        "verify_image_embedding", help="Generate an embedding for an image and print its shape"
    )
    verify_parser.add_argument("image", type=str, help="Path to the image file")

    image_search_parser = subparsers.add_parser(
        "image_search", help="Search movies using an image (image->text similarity)"
    )
    image_search_parser.add_argument("image", type=str, help="Path to the image file")

    args = parser.parse_args()

    match args.command:
        case "verify_image_embedding":
            verify_image_embedding(args.image)

        case "image_search":
            results = image_search_command(args.image)

            for i, r in enumerate(results, 1):
                title = r.get("title", "")
                sim = float(r.get("similarity", 0.0))
                desc = (r.get("description", "") or "")[:100]
                print(f"{i}. {title} (similarity: {sim:.3f})")
                print(f"   {desc}...\n")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
