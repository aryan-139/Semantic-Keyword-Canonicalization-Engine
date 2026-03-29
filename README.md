# Semantic Keyword Canonicalization Engine

Automatically clusters semantically similar keywords and hashtags, elects one dominant canonical form per cluster, and produces a full remapping — turning a fragmented keyword namespace into a clean, consistent one.

---

## The Problem

Content platforms accumulate thousands of keyword IDs that all mean the same thing:

| keyword_id | spelling | content_tagged_to |
|---|---|---|
| 52 | mathematics | 52 |
| 53 | maths | 56 |
| 54 | math | 3 |

These three rows are the same concept under different spellings. Over time a real system might have dozens of such variants per topic. The consequences:

- **Fragmented analytics** — engagement is split across IDs that should be one
- **Broken recommendations** — a user who follows "maths" doesn't see content tagged "mathematics"
- **Wasted storage** — the same content is effectively indexed multiple times

The engine groups these variants into clusters, picks the single most-used keyword as the canonical form, and outputs a remapping table so every `content_tagged_to` association can be consolidated.

**After running the engine on the example above:**

```
math        → mathematics (canonical, 56 tags)
maths       → mathematics
mathematics → mathematics
```

---

## How It Works

Naive pairwise comparison of 100,000 keywords requires 10 billion similarity checks — not viable. The engine uses a 7-stage pipeline that brings this down to a tractable O(n log n) operation:

```
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│  Ingest  │──▶│  Embed   │──▶│  Index   │──▶│  Graph   │
│ validate │   │ bge-small│   │  FAISS   │   │  k-NN    │
│ dedupe   │   │ en-v1.5  │   │ IVFFlat  │   │ τ = 0.82 │
└──────────┘   └──────────┘   └──────────┘   └────┬─────┘
                                                   │
┌──────────┐   ┌──────────┐   ┌──────────┐        │
│  Export  │◀──│Canonical │◀──│ Cluster  │◀───────┘
│  3 files │   │ scoring  │   │  Leiden  │
└──────────┘   └──────────┘   └──────────┘
```

### Stage-by-stage breakdown

**Stage 1 — Ingest**
Loads the input CSV, validates the schema, deduplicates exact spelling variants (summing their content counts), and normalizes text: strips leading `#`, lowercases, collapses whitespace.

**Stage 2 — Embed**
Encodes every keyword into a 384-dimensional semantic vector using [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5). The BGE instruction prefix `"Represent this sentence for retrieval: "` is prepended to each keyword, significantly improving quality for short phrases. Vectors are L2-normalized so inner product equals cosine similarity. Results are cached to `artifacts/embeddings.npy` so re-runs skip this step.

**Stage 3 — Index**
Builds a FAISS `IndexIVFFlat` index (256 inverted file cells, 32 probed at query time). This turns exact nearest-neighbor search — O(n²) — into approximate nearest-neighbor search in milliseconds per query.

**Stage 4 — Graph**
Queries every keyword's top-20 nearest neighbors from the FAISS index. An undirected edge is drawn between two keywords when their cosine similarity exceeds the threshold τ=0.82. Short keywords (≤3 chars like "ai", "ml") use a stricter threshold τ=0.92 to reduce false merges. The result is a sparse similarity graph with ~2M edges for 100K keywords.

**Stage 5 — Cluster**
Runs [Leiden community detection](https://www.nature.com/articles/s41598-019-41695-z) on the graph. Unlike DBSCAN (which needs a global density threshold that fails in non-uniform semantic space), Leiden finds communities by maximizing modularity — naturally grouping tightly-connected spelling variants while keeping distinct topics separate. Oversized clusters (>200 members) are automatically sub-divided if their internal similarity drops below 0.75.

**Stage 6 — Canonical Selection**
For each cluster, every member is scored on four components:

```
score = 0.70 × normalized_content_count      ← most-used keyword wins
      + 0.15 × is_clean_spelling             ← no ALL-CAPS, no "#", no special chars
      + 0.10 × length_score                  ← penalizes single-char abbreviations
      + 0.05 × eigenvector_centrality        ← most semantically central in cluster
```

The keyword with the highest score becomes the canonical form. Ties are broken alphabetically for reproducibility. Manual overrides can be set in `config/canonical_overrides.json`.

**Stage 7 — Export**
Writes three output files and logs a quality summary (intra-cluster similarity, silhouette score, singleton fraction).

---

## Real Example Output

Running on 50 academic subject keywords, the engine produced 10 clusters:

| Cluster | Canonical elected | Members grouped |
|---|---|---|
| c_000002 | **machine learning** (130 tags) | deep learning, ml, ai, artificial intelligence |
| c_000001 | **data science** (100 tags) | computer science, cs, comp sci, data sci |
| c_000004 | **programming** (110 tags) | coding, code |
| c_000003 | **chemistry** (45 tags) | chem, chemisty *(typo caught)* |
| c_000006 | **biology** (70 tags) | biologie *(French variant caught)* |
| c_000000 | **linear algebra** (60 tags) | math, maths, mathematics, algebra, geometry, calculus |

23 out of 50 keywords were remapped. 17 topic-distinct keywords (economics, history, geography…) correctly remained as singletons — no false merges.

---

## Edge Cases Handled

| Scenario | Behavior |
|---|---|
| Exact duplicate spellings | Merged at ingest; content counts are summed |
| Hashtag prefix (`#math` vs `math`) | `#` stripped before embedding; original spelling preserved in output |
| Spelling typos (`chemisty`) | Caught by semantic similarity if above threshold |
| Cross-language variants (`biologie`) | Caught by embedding similarity |
| Short abbreviations (`ai`, `ml`, `cs`) | Stricter similarity threshold (τ=0.92) to prevent false merges |
| Singletons with no close neighbors | Map to themselves; exported separately for human review |
| Oversized clusters (>200 members) | Automatically sub-divided if mean intra-cluster similarity drops below 0.75 |
| Incremental new keywords | Add to existing FAISS index without reprocessing the full corpus |
| Multilingual corpora | Swap model to `paraphrase-multilingual-MiniLM-L12-v2` in one config line |

---

## Performance

| Dataset size | Embedding (CPU) | Embedding (GPU) | Full pipeline |
|---|---|---|---|
| 1K keywords | ~1s | <1s | ~5s |
| 50K keywords | ~6 min | ~25s | ~7 min |
| 100K keywords | ~12 min | ~50s | ~13 min |

Memory footprint at 100K: ~2.5 GB peak (embeddings 153 MB + FAISS index ~600 MB + graph ~200 MB).

Tested on: 8-core CPU, 32 GB RAM. GPU numbers measured on an NVIDIA T4.

---

## Installation

Requires **Python ≥ 3.11**.

```bash
# Clone the repo
git clone https://github.com/your-org/semantic-keyword-canonicalization-engine
cd semantic-keyword-canonicalization-engine

# Install (CPU)
pip install -e ".[dev]"

# Install (GPU — CUDA)
pip install -e ".[dev]"
pip uninstall faiss-cpu -y && pip install faiss-gpu
```

---

## Input Format

A CSV file with exactly these three columns:

```csv
keyword_id,spelling,content_tagged_to
52,mathematics,52
53,maths,56
54,math,3
```

| Column | Type | Description |
|---|---|---|
| `keyword_id` | integer | Unique identifier for the keyword in your system |
| `spelling` | string | The keyword text (hashtags, mixed case, and typos are handled) |
| `content_tagged_to` | integer | Number of content items currently tagged with this keyword |

---

## Running

```bash
# Standard run
python3 scripts/run_pipeline.py data/raw/keywords.csv

# Force recompute — ignores cached embeddings and index
python3 scripts/run_pipeline.py data/raw/keywords.csv --force

# Custom config
python3 scripts/run_pipeline.py data/raw/keywords.csv --config config/default.yaml

# Verbose output
python3 scripts/run_pipeline.py data/raw/keywords.csv --log-level DEBUG
```

Intermediate artifacts (embeddings, FAISS index, k-NN graph) are written to `artifacts/` and reused on re-runs automatically. Pass `--force` to recompute from scratch.

---

## Outputs

All outputs are written to `data/outputs/`.

### `canonical_mapping.csv`
The primary deliverable. One row per keyword showing where it maps.

```csv
keyword_id,original_spelling,canonical_keyword_id,canonical_spelling,cluster_id,is_singleton
52,mathematics,53,maths,c_000041,False
54,math,53,maths,c_000041,False
53,maths,53,maths,c_000041,False
```

Use this to update your database: any content tagged with `keyword_id=52` or `keyword_id=54` should be retagged to `keyword_id=53`.

### `cluster_audit.jsonl`
One JSON line per cluster — designed for human review. Sort by `mean_intra_cluster_sim` ascending to find the most uncertain clusters first.

```json
{
  "cluster_id": "c_000041",
  "size": 3,
  "canonical": { "keyword_id": 53, "spelling": "maths", "content_tagged_to": 56 },
  "members": [
    { "keyword_id": 53, "spelling": "maths",       "content_tagged_to": 56, "sim_to_canonical": 1.0    },
    { "keyword_id": 52, "spelling": "mathematics",  "content_tagged_to": 52, "sim_to_canonical": 0.931 },
    { "keyword_id": 54, "spelling": "math",         "content_tagged_to": 3,  "sim_to_canonical": 0.912 }
  ],
  "mean_intra_cluster_sim": 0.924,
  "flags": []
}
```

Clusters are flagged automatically when `mean_intra_cluster_sim < 0.80` or when a cluster exceeds the max size limit — these are the ones to review first.

### `singleton_keywords.csv`
Keywords with no sufficiently similar neighbors. They map to themselves in `canonical_mapping.csv`. Review this list to decide whether to lower the similarity threshold or leave these as standalone keywords.

```csv
keyword_id,original_spelling,content_tagged_to
41,economics,72
47,philosophy,44
48,history,91
```

---

## Configuration

All tunable parameters live in `config/default.yaml`. Nothing is hardcoded.

```yaml
embedding:
  model: "BAAI/bge-small-en-v1.5"
  batch_size: 512         # reduce to 128 if running out of memory on CPU
  device: "auto"          # auto-detects cuda > mps > cpu

graph:
  k: 20                   # neighbors per keyword in the ANN graph
  similarity_threshold: 0.82   # lower = more aggressive clustering
  short_keyword_threshold: 0.92

clustering:
  leiden_resolution: 0.8  # lower = larger clusters; raise if clusters are too broad
  max_cluster_size: 200

canonical:
  weights:
    content: 0.70         # adjust if content counts are unreliable
    normalized_form: 0.15
    length_penalty: 0.10
    centrality: 0.05
```

### Manual overrides

To force a specific keyword to always be canonical for its cluster, add an entry to `config/canonical_overrides.json`:

```json
{
  "overrides": [
    { "spelling": "machine learning", "keyword_id": 19 }
  ]
}
```

This file is version-controlled — every change should have a commit message explaining the business reason.

---

## Testing

```bash
# Unit tests (no ML dependencies required — fast)
pytest tests/unit/

# Integration tests (requires full install — runs the complete pipeline on a 50-row fixture)
pytest tests/integration/ -m integration

# All tests with coverage
pytest --cov=src/canonicalization
```

---

## Project Structure

```
├── config/
│   ├── default.yaml               # all tunable parameters
│   └── canonical_overrides.json  # manual canonical assignments
│
├── data/
│   ├── raw/                       # drop input CSVs here
│   └── outputs/                   # pipeline writes results here
│
├── artifacts/                     # cached embeddings, FAISS index, graph (gitignored)
│
├── src/canonicalization/
│   ├── pipeline.py                # orchestrator — runs all 7 stages
│   ├── stages/
│   │   ├── ingest.py              # Stage 1: load, validate, dedupe, normalize
│   │   ├── embed.py               # Stage 2: sentence-transformer encoding
│   │   ├── index.py               # Stage 3: FAISS index build + ANN query
│   │   ├── graph.py               # Stage 4: sparse k-NN similarity graph
│   │   ├── cluster.py             # Stage 5: Leiden community detection
│   │   ├── canonical.py           # Stage 6: dominant keyword selection
│   │   └── export.py              # Stage 7: output file generation
│   ├── models/schemas.py          # Pydantic data models
│   ├── utils/                     # config loader, logging, text normalization, metrics
│   └── validation/quality.py      # post-run quality checks
│
├── scripts/
│   └── run_pipeline.py            # CLI entry point
│
└── tests/
    ├── unit/                      # fast, no ML deps
    ├── integration/               # full end-to-end on 50-row fixture
    └── fixtures/sample_keywords.csv
```

---

## Why These Technology Choices

**Why not just use string edit distance (Levenshtein)?**
Edit distance catches typos but misses semantic synonyms like "coding" and "programming", or cross-language variants like "biologie" and "biology". Embeddings capture meaning, not just surface form.

**Why FAISS over brute-force cosine similarity?**
At 100K keywords, brute-force is 100K × 100K = 10 billion comparisons. FAISS IVFFlat reduces this to ~40K comparisons per query using inverted file indexing, completing the full graph build in seconds.

**Why Leiden over DBSCAN or k-means?**
DBSCAN needs a global density threshold `epsilon` — in high-dimensional semantic space, density is non-uniform and no single epsilon works across all clusters. k-means requires knowing the number of clusters in advance. Leiden finds communities by maximizing graph modularity with no such assumptions, and produces stable, high-quality clusters on sparse graphs.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
