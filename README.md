# Image RAG POC

Local proof-of-concept: index images as overlapping tiles, embed via API or local model, store vectors in FAISS, and query by crop.

## Setup

```bash
pip install -r requirements.txt
```

## Embedding backends

- **Nomic (API)** — No GPU, no large download. Set `NOMIC_API_KEY`. Uses 768-dim vectors.
- **Local CLIP** — CPU-only. Set `EMBEDDING_BACKEND=local` or leave Nomic key unset. Default 512-dim; see **Models** below for more accurate options.

Build and search use the same backend (dimension must match index). After changing model, clear the index and rebuild.

## Better models (more accurate retrieval)

- **Local:** Set `EMBEDDING_MODEL=clip-ViT-L-14` for 768-dim CLIP (best accuracy in sentence-transformers, slower). Options: `clip-ViT-B-32` (default), `clip-ViT-B-16`, `clip-ViT-L-14`.
- **API:** Nomic `nomic-embed-vision-v1.5` is strong for visual similarity. For vision-heavy (scenes, layout, style) DINOv2 is often better but typically needs GPU or a separate service.

## Build index

```bash
# From repo root
python scripts/build_index.py
```

Reads `data/source_images/`, tiles each image (224×224, 50% overlap, multi-scale), embeds tiles, writes `index/faiss.index` and `index/metadata.db`.

## Search

```bash
python scripts/search.py --image data/crops/test1.jpg
```

Returns top matches by image, with scores and matched tile bounding box.

## Clear index

Remove the index so you can regenerate it (e.g. after adding images or changing the embedding model):

```bash
python scripts/clear_index.py
```

Use `--dry-run` to only print what would be removed.

## Folder structure

```
lowkey-sense/
├── data/
│   ├── source_images/   # Images to index
│   └── crops/           # Test query crops
├── index/
│   ├── faiss.index
│   └── metadata.db
├── scripts/
│   ├── build_index.py
│   ├── search.py
│   └── clear_index.py
├── image_rag/
└── requirements.txt
```

## Performance (POC scale)

~200 images × ~50 tiles ≈ 10k vectors. FAISS CPU and ~60MB memory are sufficient.
