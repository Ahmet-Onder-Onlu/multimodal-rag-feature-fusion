# Multimodal RAG with Visual-Textual Feature Fusion

A multimodal retrieval-augmented generation (RAG) system that searches images and text together and answers questions with source citations. The research question: how should visual and textual features be combined to retrieve the right image, using only pretrained models and no training?

**[Read the paper (PDF)](report/report.pdf)** · [Results summary](results/SUMMARY.md) · [Turkish guide](docs/README.tr.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stages-dark.png">
  <img src="docs/assets/stages-light.png" alt="Text-to-image R@1 by pipeline stage. Flickr30k rises from 79.1 with image vectors only to 90.4 for the final system; COCO 5K rises from 52.1 to 69.1.">
</picture>

## Key results

- **90.4 R@1 on Flickr30k 1K** for text-to-image search, 0.98 points above BLIP-2's own retrieval protocol run in the same code (95% CI 0.36 to 1.60).
- **69.1 R@1 on MS-COCO 5K**, above the published BLIP-2 (68.3) and BEiT-3 (67.2) results.
- **Image-to-text search with the same system:** 85.1 R@1 on COCO 5K, level with BLIP-2 (85.4).
- **Detailed captions matter:** fusing an image with one short caption adds only 0.5 to 2.2 points. Averaging four caption sets and comparing them in a text-embedding space makes fusion effective.

R@1 is the percentage of queries for which the top result is correct.

## How it works

```mermaid
flowchart LR
    I[Images] --> E[Image encoders<br/>CLIP, SigLIP, SigLIP 2]
    I --> C[Captioners<br/>BLIP, Florence-2]
    C --> T[Text encoders<br/>CLIP, SigLIP, BGE]
    D[Texts] --> T
    E --> V[(Unified vector<br/>database: FAISS)]
    T --> V
    Q[Text or image query] --> S1
    V --> S1[Stage 1<br/>multi-index search<br/>and score fusion]
    S1 --> S2[Stage 2<br/>BLIP-2 and BLIP<br/>reranking]
    S2 --> S3[Stage 3<br/>Qwen2.5-VL<br/>verification]
    S3 --> A[Ranked results or<br/>answer with citations]
```

| Component | Role |
|---|---|
| Early fusion | Mixes each image vector with the vectors of its generated captions |
| Hybrid fusion | Adds query–caption similarity from a dedicated text-embedding model (BGE) |
| Region features | Matches the query against image crops as well as the whole image |
| BLIP-2 ITC channel | Adds a contrastive score that raises the recall of the candidate list |
| Reranking | Cross-attention models rescore the best candidates |
| VLM verification | Asks a vision-language model whether each top candidate matches the query |

All fusion weights are selected by two-fold cross-validation. A component that does not help receives a weight of zero.

## Benchmarks

### Comparison with published models

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/comparison-dark.png">
  <img src="docs/assets/comparison-light.png" alt="R@1 of this project, BLIP-2 and BEiT-3 on Flickr30k and COCO 5K in both search directions.">
</picture>

| R@1 / R@5 / R@10 | Text → image, Flickr30k | Text → image, COCO 5K | Image → text, Flickr30k | Image → text, COCO 5K |
|---|---|---|---|---|
| **This project** | **90.4** / 98.6 / 99.4 | **69.1** / **88.1** / **93.1** | 97.0 / 100 / 100 | 85.1 / 96.6 / 98.0 |
| BLIP-2 ViT-g | 89.7 / 98.1 / 98.9 | 68.3 / 87.7 / 92.6 | 97.6 / 100 / 100 | **85.4** / **97.0** / **98.5** |
| BEiT-3 | 90.3 / **98.7** / **99.5** | 67.2 / 87.7 / 92.8 | **98.0** / 100 / 100 | 84.8 / 96.5 / 98.3 |

How to read this comparison:

- BLIP-2 and BEiT-3 values are taken from their papers. BEiT-3 was fine-tuned on each dataset; BLIP-2 was fine-tuned on COCO only.
- No model was trained in this project, but the BLIP and BLIP-2 rerankers used here were fine-tuned on COCO by their authors.
- On Flickr30k text-to-image, the 0.1-point difference from BEiT-3 should be read as a tie.

### Effect of the encoder

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/encoders-dark.png">
  <img src="docs/assets/encoders-light.png" alt="Text-to-image R@1 for three encoders on Flickr30k. They start between 58.7 and 74.7 and all reach about 88.3 after BLIP-2 reranking.">
</picture>

With image vectors alone, the three encoders are 16 points apart. After caption fusion and reranking they are almost identical, so on this benchmark a small encoder is enough when a strong reranker follows.

### Speed

| Configuration | R@1 | Time per query |
|---|---:|---:|
| Fusion and BLIP-2 reranking (v2) | 88.9–89.7 | about 0.1 s |
| Full system with VLM verification (v4) | 90.6 | 0.76 s |

Measured on one NVIDIA A100 80 GB with 1,000 Flickr30k queries through the live search code. These scores differ slightly from the 5,000-query results above.

### What did not help

Object tags, crops of detected objects and query-adaptive fusion weights gave no measurable gain. Hubness normalisation helped on COCO but not on Flickr30k. The paper reports these as negative results.

## Getting started

Requires Python 3.12. An NVIDIA GPU is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_v2.py          # unit tests, no GPU needed
```

### Search your own files

Place images in `data/raw/images` and text files in `data/raw/texts`, then:

```bash
python scripts/build_index.py --source raw --text-embedder
python scripts/search.py --store indexes/raw_clip-vit-base-patch32 --text "a dog on the beach" --strategy hybrid
python app.py --store indexes/raw_clip-vit-base-patch32 --rerank      # web interface
```

Answer generation is optional: add `--answer` to the search command and set `ANTHROPIC_API_KEY`.

### Reproduce the benchmarks

```bash
bash scripts/pipelines/run_all.sh        # v1: fusion methods on Flickr30k
bash scripts/pipelines/run_v4.sh         # final system, both datasets and directions
python scripts/make_readme_charts.py     # charts on this page
```

The datasets and models are downloaded automatically. The recorded v4 runs took about seven hours on one A100.

## Project structure

```
app.py               Gradio web interface
mmrag/               encoders, fusion, vector store, retrieval, reranking, generation
scripts/             indexing, search, evaluation and figures
scripts/pipelines/   end-to-end benchmark runs
configs/             settings, including the cross-validated weights
results/             summary, tables (Markdown and CSV) and raw JSON
report/              paper (PDF and LaTeX source)
tests/               unit tests
```

## Authors

**Burak Efe Koç** ([@kocbu21](https://github.com/kocbu21)) and **Ahmet Önder Önlü** ([@Ahmet-Onder-Onlu](https://github.com/Ahmet-Onder-Onlu)), Department of Computer Engineering, Istanbul Technical University. Developed as a term project for the BLG 506E Computer Vision course (2026).

The project was developed in [kocbu21/multimodal-rag-feature-fusion](https://github.com/kocbu21/multimodal-rag-feature-fusion), where the full commit history is available.
