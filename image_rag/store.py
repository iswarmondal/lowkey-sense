"""
FAISS index (IndexFlatIP for cosine similarity) + SQLite metadata.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

from .tiling import TileMetadata


def get_index_path(base: Path) -> Path:
    return base / "faiss.index"


def get_db_path(base: Path) -> Path:
    return base / "metadata.db"


def create_tables(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tiles (
            idx INTEGER PRIMARY KEY,
            tile_id TEXT NOT NULL,
            image_id TEXT NOT NULL,
            x INTEGER NOT NULL,
            y INTEGER NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL
        )
    """)
    conn.commit()


class VectorStore:
    def __init__(self, dimension: int, index_dir: Path):
        self.dimension = dimension
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._index = faiss.IndexFlatIP(dimension)
        self._conn: sqlite3.Connection | None = None

    def connect_db(self) -> sqlite3.Connection:
        if self._conn is None:
            db_path = get_db_path(self.index_dir)
            self._conn = sqlite3.connect(db_path)
            create_tables(self._conn)
        return self._conn

    def add_tile(self, vector: np.ndarray, meta: TileMetadata) -> None:
        """Append one vector and its metadata. Vector must be normalized."""
        idx = self._index.ntotal
        self._index.add(vector.reshape(1, -1).astype(np.float32))
        conn = self.connect_db()
        conn.execute(
            "INSERT INTO tiles (idx, tile_id, image_id, x, y, width, height) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (idx, meta.tile_id, meta.image_id, meta.x, meta.y, meta.width, meta.height),
        )
        conn.commit()

    def add_batch(self, vectors: np.ndarray, metas: List[TileMetadata]) -> None:
        """Append multiple vectors and metadata. vectors shape (N, dim)."""
        if len(vectors) != len(metas):
            raise ValueError("vectors and metas length mismatch")
        start = self._index.ntotal
        self._index.add(vectors.astype(np.float32))
        conn = self.connect_db()
        for i, meta in enumerate(metas):
            idx = start + i
            conn.execute(
                "INSERT INTO tiles (idx, tile_id, image_id, x, y, width, height) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (idx, meta.tile_id, meta.image_id, meta.x, meta.y, meta.width, meta.height),
            )
        conn.commit()

    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Tuple[float, int]]:
        """Returns list of (similarity, faiss_idx) sorted by similarity descending."""
        q = query_vector.reshape(1, -1).astype(np.float32)
        D, I = self._index.search(q, min(k, self._index.ntotal))
        out = []
        for d, i in zip(D[0], I[0]):
            if i >= 0:
                out.append((float(d), int(i)))
        return out

    def get_metadata(self, indices: List[int]) -> List[Tuple]:
        """Return rows (idx, tile_id, image_id, x, y, width, height) for given indices."""
        conn = self.connect_db()
        placeholders = ",".join("?" * len(indices))
        cur = conn.execute(
            f"SELECT idx, tile_id, image_id, x, y, width, height FROM tiles WHERE idx IN ({placeholders})",
            indices,
        )
        return cur.fetchall()

    def save(self) -> None:
        faiss.write_index(self._index, str(get_index_path(self.index_dir)))
        if self._conn:
            self._conn.close()
            self._conn = None

    @classmethod
    def load(cls, index_dir: Path) -> "VectorStore":
        index_path = get_index_path(index_dir)
        index = faiss.read_index(str(index_path))
        store = cls(index.d, index_dir)
        store._index = index
        return store
