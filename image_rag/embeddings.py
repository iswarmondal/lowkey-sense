"""
Image embedding backends: Nomic API (no GPU) and local CLIP (CPU).
Vectors are L2-normalized for cosine similarity via FAISS IndexFlatIP.
"""
from __future__ import annotations

import io
import os
from abc import ABC, abstractmethod
from typing import List

import numpy as np

# Normalize for cosine similarity (IndexFlatIP)
def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n <= 0:
        return v
    return (v / n).astype(np.float32)


class ImageEmbedder(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int:
        pass

    @abstractmethod
    def embed_image(self, image: np.ndarray) -> np.ndarray:
        """Embed single image (H,W,3) RGB uint8. Returns normalized float32 vector."""
        pass

    def embed_images(self, images: List[np.ndarray]) -> np.ndarray:
        """Embed batch; default implementation calls embed_image in a loop."""
        return np.stack([self.embed_image(img) for img in images], axis=0)


class NomicEmbedder(ImageEmbedder):
    """Nomic Atlas image embedding API (nomic-embed-vision-v1.5). 768 dims."""
    API_URL = "https://api-atlas.nomic.ai/v1/embedding/image"
    DIMENSION = 768

    def __init__(self, api_key: str | None = None):
        self._api_key = (api_key or os.environ.get("NOMIC_API_KEY", "")).strip()
        if not self._api_key:
            raise ValueError("NOMIC_API_KEY is required for NomicEmbedder")

    @property
    def dimension(self) -> int:
        return self.DIMENSION

    def _array_to_png_bytes(self, img: np.ndarray) -> bytes:
        from PIL import Image
        pil = Image.fromarray(img.astype(np.uint8))
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return buf.getvalue()

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        vecs = self.embed_images([image])
        return vecs[0]

    def embed_images(self, images: List[np.ndarray]) -> np.ndarray:
        import httpx
        files = []
        for img in images:
            data = self._array_to_png_bytes(img)
            files.append(("images", ("tile.png", data, "image/png")))
        with httpx.Client(timeout=60.0) as client:
            r = client.post(
                self.API_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                data={"model": "nomic-embed-vision-v1.5"},
                files=files,
            )
            r.raise_for_status()
            out = r.json()
        # Nomic returns {"embeddings": [[...], ...]}
        raw = out.get("embeddings", out) if isinstance(out, dict) else out
        vectors = np.array(raw, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        return np.array([normalize(v) for v in vectors])


# Local CLIP model options: (model_id, dimension). Larger = more accurate, slower.
LOCAL_CLIP_MODELS = {
    "clip-ViT-B-32": 512,       # default, fast
    "clip-ViT-B-16": 512,       # slightly better than B-32
    "clip-ViT-L-14": 768,       # best accuracy in sentence-transformers, slower
}


class LocalEmbedder(ImageEmbedder):
    """Local CLIP via sentence-transformers (CPU). Model via EMBEDDING_MODEL env."""

    def __init__(self, model_id: str | None = None):
        from sentence_transformers import SentenceTransformer
        self._model_id = (model_id or os.environ.get("EMBEDDING_MODEL", "clip-ViT-B-32")).strip()
        if self._model_id not in LOCAL_CLIP_MODELS:
            self._model_id = "clip-ViT-B-32"
        self._dimension = LOCAL_CLIP_MODELS[self._model_id]
        self._model = SentenceTransformer(self._model_id)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        from PIL import Image
        pil = Image.fromarray(image.astype(np.uint8))
        vec = self._model.encode(pil, convert_to_numpy=True, normalize_embeddings=True)
        return vec.astype(np.float32)

    def embed_images(self, images: List[np.ndarray]) -> np.ndarray:
        from PIL import Image
        pils = [Image.fromarray(img.astype(np.uint8)) for img in images]
        vecs = self._model.encode(pils, convert_to_numpy=True, normalize_embeddings=True)
        return vecs.astype(np.float32)


def get_embedder() -> ImageEmbedder:
    """Use Nomic if NOMIC_API_KEY set, else local CLIP."""
    if os.environ.get("EMBEDDING_BACKEND", "").strip().lower() == "local":
        return LocalEmbedder()
    key = os.environ.get("NOMIC_API_KEY", "").strip()
    if key:
        return NomicEmbedder(api_key=key)
    return LocalEmbedder()
