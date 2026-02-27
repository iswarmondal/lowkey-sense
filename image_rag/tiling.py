"""
Overlapping tile generation for image RAG.
Tile size 224x224, 50% overlap, multi-scale (full, 2x2, 4x4).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

# POC defaults
TILE_SIZE = 224
OVERLAP_FRACTION = 0.5  # 50% overlap → stride = tile_size / 2
STRIDE = int(TILE_SIZE * (1 - OVERLAP_FRACTION))  # 112
MAX_WIDTH = 1600


@dataclass
class TileMetadata:
    tile_id: str
    image_id: str
    x: int
    y: int
    width: int
    height: int
    scale: str  # "full" | "2x2" | "4x4"


def _resize_if_needed(img: Image.Image) -> Image.Image:
    w, h = img.size
    if w <= MAX_WIDTH:
        return img
    ratio = MAX_WIDTH / w
    new_size = (MAX_WIDTH, int(h * ratio))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def _slide_tiles(
    img: np.ndarray, tile_w: int, tile_h: int, stride: int, scale: str, image_id: str
) -> Iterator[tuple[np.ndarray, TileMetadata]]:
    h, w = img.shape[:2]
    tile_idx = 0
    for y in range(0, h - tile_h + 1, stride):
        for x in range(0, w - tile_w + 1, stride):
            tile = img[y : y + tile_h, x : x + tile_w]
            tile_id = f"{Path(image_id).stem}_{scale}_{tile_idx}"
            meta = TileMetadata(
                tile_id=tile_id,
                image_id=image_id,
                x=x,
                y=y,
                width=tile_w,
                height=tile_h,
                scale=scale,
            )
            yield tile, meta
            tile_idx += 1


def _grid_tiles(
    img: np.ndarray, grid: int, scale: str, image_id: str
) -> Iterator[tuple[np.ndarray, TileMetadata]]:
    """Non-overlapping grid: grid x grid tiles."""
    h, w = img.shape[:2]
    tw = w // grid
    th = h // grid
    if tw < 1 or th < 1:
        return
    tile_idx = 0
    for i in range(grid):
        for j in range(grid):
            y, x = i * th, j * tw
            tile = img[y : y + th, x : x + tw]
            if tile.size == 0:
                continue
            # Resize to TILE_SIZE for consistent embedding input
            pil = Image.fromarray(tile)
            pil = pil.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.LANCZOS)
            tile = np.array(pil)
            tile_id = f"{Path(image_id).stem}_{scale}_{tile_idx}"
            meta = TileMetadata(
                tile_id=tile_id,
                image_id=image_id,
                x=x,
                y=y,
                width=tw,
                height=th,
                scale=scale,
            )
            yield tile, meta
            tile_idx += 1


def generate_tiles(image_path: str | Path) -> Iterator[tuple[np.ndarray, TileMetadata]]:
    """
    Load image, optionally resize, then yield (tile_array, metadata) for:
    - Full image sliding window (224x224, 50% overlap)
    - 2x2 grid
    - 4x4 grid
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    image_id = path.name
    pil = Image.open(path).convert("RGB")
    pil = _resize_if_needed(pil)
    img = np.array(pil)

    # 1) Sliding window at full resolution
    for tile, meta in _slide_tiles(img, TILE_SIZE, TILE_SIZE, STRIDE, "full", image_id):
        yield tile, meta

    # 2) 2x2 grid (downscale then tile)
    if img.shape[0] >= 2 * TILE_SIZE and img.shape[1] >= 2 * TILE_SIZE:
        small = Image.fromarray(img).resize(
            (img.shape[1] // 2, img.shape[0] // 2), Image.Resampling.LANCZOS
        )
        small = np.array(small)
        for tile, meta in _grid_tiles(small, 2, "2x2", image_id):
            yield tile, meta

    # 3) 4x4 grid
    if img.shape[0] >= 4 * TILE_SIZE and img.shape[1] >= 4 * TILE_SIZE:
        small = Image.fromarray(img).resize(
            (img.shape[1] // 4, img.shape[0] // 4), Image.Resampling.LANCZOS
        )
        small = np.array(small)
        for tile, meta in _grid_tiles(small, 4, "4x4", image_id):
            yield tile, meta


def image_to_tile_array_for_embedding(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL image (crop or full) to 224x224 RGB array for embedding."""
    img = pil_image.convert("RGB")
    arr = np.array(img)
    if arr.shape[0] != TILE_SIZE or arr.shape[1] != TILE_SIZE:
        img = img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.LANCZOS)
        arr = np.array(img)
    return arr
