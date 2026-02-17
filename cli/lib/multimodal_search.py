from PIL import Image
from sentence_transformers import SentenceTransformer
import numpy as np

from .search_utils import load_movies


def cosine_similarity(vec1, vec2) -> float:
    v1 = np.array(vec1)
    v2 = np.array(vec2)

    denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0:
        return 0.0
    return float(np.dot(v1, v2) / denom)


class MultimodalSearch:
    def __init__(self, documents: list[dict], model_name: str = "clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)
        self.documents = documents

        self.texts = [f"{doc['title']}: {doc['description']}" for doc in documents]

        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True) if self.texts else np.array([])

    def embed_image(self, image_path: str):
        img = Image.open(image_path).convert("RGB")
        embeddings = self.model.encode([img])
        return embeddings[0]

    def search_with_image(self, image_path: str) -> list[dict]:
        if not self.documents or self.text_embeddings is None or len(self.text_embeddings) == 0:
            return []

        img_emb = self.embed_image(image_path)

        scored = []
        for doc, txt_emb in zip(self.documents, self.text_embeddings):
            sim = cosine_similarity(img_emb, txt_emb)
            scored.append(
                {
                    "id": doc.get("id"),
                    "title": doc.get("title", ""),
                    "description": doc.get("description", ""),
                    "similarity": sim,
                }
            )

        scored.sort(key=lambda d: d["similarity"], reverse=True)
        return scored[:5]


def verify_image_embedding(image_path: str) -> None:
    mm = MultimodalSearch(documents=[])
    embedding = mm.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")


def image_search_command(image_path: str) -> list[dict]:
    documents = load_movies()
    mm = MultimodalSearch(documents)
    return mm.search_with_image(image_path)
