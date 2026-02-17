import os
from dotenv import load_dotenv
from google import genai


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError('Missing GEMINI_API_KEY. Put it in .env as: GEMINI_API_KEY="..."')

    print(f"Using key {api_key[:6]}...")

    client = genai.Client(api_key=api_key)

    prompt = "Why is Boot.dev such a great place to learn about RAG? Use one paragraph maximum."
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    print(response.text)

    usage = getattr(response, "usage_metadata", None)
    prompt_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
    response_tokens = getattr(usage, "candidates_token_count", None) if usage else None
    if response_tokens is None:
        response_tokens = getattr(usage, "response_token_count", 0) if usage else 0

    print(f"Prompt Tokens: {prompt_tokens}")
    print(f"Response Tokens: {response_tokens}")


if __name__ == "__main__":
    main()
