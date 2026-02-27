#!/usr/bin/env python3
"""
Remove FAISS index and SQLite metadata so the index can be regenerated.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "index"


def main() -> None:
    ap = argparse.ArgumentParser(description="Clear image RAG index (FAISS + SQLite)")
    ap.add_argument("--index-dir", type=Path, default=INDEX_DIR, help="Index directory to clear")
    ap.add_argument("--dry-run", action="store_true", help="Only print what would be removed")
    args = ap.parse_args()

    index_dir = args.index_dir.resolve()
    faiss_path = index_dir / "faiss.index"
    db_path = index_dir / "metadata.db"

    removed = []
    if faiss_path.exists():
        removed.append(faiss_path)
    if db_path.exists():
        removed.append(db_path)

    if not removed:
        print(f"Nothing to clear in {index_dir}")
        return

    if args.dry_run:
        print("Would remove:")
        for p in removed:
            print(f"  {p}")
        return

    for p in removed:
        p.unlink()
        print(f"Removed {p}")
    print("Index cleared. Run build_index.py to regenerate.")


if __name__ == "__main__":
    main()
