#!/usr/bin/env python3
"""
Build the image RAG index: scan source_images, tile, embed, write FAISS + SQLite.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Project root (lowkey-sense) — run from repo root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from image_rag.embeddings import get_embedder
from image_rag.store import VectorStore
from image_rag.tiling import generate_tiles

SOURCE_DIR = ROOT / "data" / "source_images"
INDEX_DIR = ROOT / "index"
BATCH_SIZE = 16  # tiles per embedding batch (API-friendly)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build image RAG index from source_images")
    ap.add_argument("--source", type=Path, default=SOURCE_DIR, help="Source images directory")
    ap.add_argument("--index-dir", type=Path, default=INDEX_DIR, help="Output index directory")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Tiles per embed batch")
    args = ap.parse_args()

    source = args.source.resolve()
    index_dir = args.index_dir.resolve()
    if not source.is_dir():
        source.mkdir(parents=True, exist_ok=True)
        print(f"Created {source}. Add images and run again.")
        sys.exit(0)

    # Supported extensions
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    image_paths = [p for p in source.iterdir() if p.is_file() and p.suffix.lower() in exts]
    if not image_paths:
        print(f"No images found in {source}")
        sys.exit(0)

    print(f"Found {len(image_paths)} images. Loading embedder...")
    embedder = get_embedder()
    print(f"Embedding dimension: {embedder.dimension}")

    store = VectorStore(dimension=embedder.dimension, index_dir=index_dir)
    total_tiles = 0
    batch_tiles = []
    batch_metas = []

    for path in sorted(image_paths):
        try:
            for tile_arr, meta in generate_tiles(path):
                batch_tiles.append(tile_arr)
                batch_metas.append(meta)
                if len(batch_tiles) >= args.batch_size:
                    vectors = embedder.embed_images(batch_tiles)
                    store.add_batch(vectors, batch_metas)
                    total_tiles += len(batch_tiles)
                    print(f"  Indexed {total_tiles} tiles...", end="\r")
                    batch_tiles = []
                    batch_metas = []
        except Exception as e:
            print(f"  Skip {path.name}: {e}")

    if batch_tiles:
        vectors = embedder.embed_images(batch_tiles)
        store.add_batch(vectors, batch_metas)
        total_tiles += len(batch_tiles)

    store.save()
    print(f"\nDone. Total tiles: {total_tiles}. Index saved to {index_dir}")


if __name__ == "__main__":
    main()
