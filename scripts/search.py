#!/usr/bin/env python3
"""
Query the image RAG index with a crop: embed crop, search FAISS, rank by image, return top matches.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

# Project root — run from repo root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from image_rag.embeddings import get_embedder
from image_rag.store import VectorStore
from image_rag.tiling import image_to_tile_array_for_embedding

INDEX_DIR = ROOT / "index"
SOURCE_DIR = ROOT / "data" / "source_images"
TOP_K_TILES = 10
TOP_K_IMAGES = 3


def main() -> None:
    ap = argparse.ArgumentParser(description="Search image RAG by crop")
    ap.add_argument("--image", type=Path, required=True, help="Path to query crop image")
    ap.add_argument("--index-dir", type=Path, default=INDEX_DIR, help="Index directory")
    ap.add_argument("--top-k", type=int, default=TOP_K_IMAGES, help="Number of top images to return")
    ap.add_argument("--tiles", type=int, default=TOP_K_TILES, help="Number of tiles to retrieve")
    args = ap.parse_args()

    image_path = args.image.resolve()
    index_dir = args.index_dir.resolve()
    if not image_path.is_file():
        print(f"Image not found: {image_path}")
        sys.exit(1)
    if not (index_dir / "faiss.index").exists():
        print(f"Index not found in {index_dir}. Run build_index.py first.")
        sys.exit(1)

    pil = Image.open(image_path).convert("RGB")
    crop_arr = image_to_tile_array_for_embedding(pil)
    embedder = get_embedder()
    query_vec = embedder.embed_image(crop_arr)

    store = VectorStore.load(index_dir)
    if store.dimension != embedder.dimension:
        print(
            f"Dimension mismatch: index={store.dimension}, embedder={embedder.dimension}. "
            "Rebuild index with the same backend."
        )
        sys.exit(1)

    hits = store.search(query_vec, k=args.tiles)
    if not hits:
        print("No results.")
        return

    # Fetch metadata for hit indices
    indices = [idx for _, idx in hits]
    rows = store.get_metadata(indices)
    # Build (similarity, image_id, bbox) per row; rank by max similarity per image
    sim_by_idx = {idx: sim for sim, idx in hits}
    image_scores = {}  # image_id -> max similarity
    image_bbox = {}    # image_id -> (x, y, w, h) of best tile
    for row in rows:
        idx, tile_id, image_id, x, y, w, h = row
        sim = sim_by_idx.get(idx, 0.0)
        if image_id not in image_scores or sim > image_scores[image_id]:
            image_scores[image_id] = sim
            image_bbox[image_id] = (x, y, w, h)

    # Sort by score descending, take top_k
    ranked = sorted(image_scores.items(), key=lambda t: -t[1])[: args.top_k]

    print("Top matches:")
    for i, (image_id, score) in enumerate(ranked, 1):
        bbox = image_bbox.get(image_id, (0, 0, 0, 0))
        print(f"  {i}. {image_id} (score: {score:.3f})  bbox: x={bbox[0]} y={bbox[1]} w={bbox[2]} h={bbox[3]}")


if __name__ == "__main__":
    main()
