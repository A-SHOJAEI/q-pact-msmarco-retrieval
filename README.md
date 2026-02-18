# Q-PACT: Query-Adaptive Token Pruning for Late-Interaction Passage Retrieval

A research framework for studying query-conditioned token pruning in ColBERT-style late-interaction passage retrieval on MS MARCO.

## Research Question

Can query-conditioned token pruning reduce end-to-end retrieval latency and index footprint by at least 40% with no more than 1% relative MRR@10 loss versus an unpruned late-interaction model on MS MARCO?

## Architecture

### Model (`src/qpact/modeling/late_interaction.py`)
- Token embedding + two-layer MLP encoder + L2 normalization
- ColBERT-style MaxSim scoring between query and passage token embeddings
- Query-conditioned gating head for adaptive token pruning: a learned gate that takes (passage_token, query_summary) as input and produces a per-token keep probability
- Three pruning modes: `adaptive` (learned gate), `fixed_topk` (keep first k tokens), `none` (full ColBERT baseline)

### Training (`src/qpact/training/trainer.py`)
- Pairwise margin ranking loss over (query, positive, negative) triples
- FLOPs-style regularization: `loss = rank_loss + flops_weight * (1 - mean_keep_rate)`
- Hard-negative mining with periodic refresh using model scores
- Simple regex tokenizer with corpus-learned vocabulary (`src/qpact/training/tokenizer.py`)

### Data (`src/qpact/data/prepare.py`)
- **MS MARCO mode**: loads real MS MARCO passage ranking data via HuggingFace `datasets` library or from local TSV files
- **Smoke mode**: generates small synthetic data for pipeline testing only

### Evaluation (`src/qpact/evaluation/`)
- Metrics: MRR@10, nDCG@10, Recall@100, Recall@1000
- Efficiency: P95 latency per query, throughput, GPU peak memory, serialized index size
- Statistical significance: paired bootstrap resampling vs the unpruned ColBERT baseline

## Experiments

Defined in `configs/smoke.yaml` (quick test) and `configs/full.yaml` (full MS MARCO):

| Experiment | Type | Description |
|---|---|---|
| `bm25_pyserini_baseline` | baseline | BM25 lexical retrieval (rank-bm25) |
| `colbert_no_pruning_baseline` | baseline | Standard ColBERT without pruning |
| `qpact_adaptive` | proposed | Query-conditioned adaptive token pruning |
| `ablation_remove_gating` | ablation | Remove gating head |
| `ablation_fixed_topk` | ablation | Fixed top-k token selection |
| `ablation_static_negatives` | ablation | No hard-negative refresh |
| `ablation_flops_0` | ablation | FLOPs weight = 0 |
| `ablation_flops_low` | ablation | Low FLOPs weight |
| `ablation_flops_high` | ablation | High FLOPs weight |

## Setup

### Requirements

- Python 3.10+
- PyTorch 2.1+
- CUDA-capable GPU recommended for training and evaluation

### Install

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

### Smoke test (pipeline verification)

```bash
# Run the full pipeline on synthetic data
PYTHONPATH=src python -m qpact.cli all --config configs/smoke.yaml
```

Or step by step:

```bash
PYTHONPATH=src python -m qpact.cli data --config configs/smoke.yaml
PYTHONPATH=src python -m qpact.cli train --config configs/smoke.yaml
PYTHONPATH=src python -m qpact.cli eval --config configs/smoke.yaml
PYTHONPATH=src python -m qpact.cli report --config configs/smoke.yaml
```

### Full MS MARCO run

```bash
# Loads MS MARCO from HuggingFace datasets (or local TSV files as fallback)
PYTHONPATH=src python -m qpact.cli all --config configs/full.yaml
```

For local TSV files, download and extract into `data/raw/`:
- [collection.tar.gz](https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz)
- [queries.tar.gz](https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz)
- [qrels.train.tsv](https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.train.tsv)
- [qrels.dev.tsv](https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv)
- [top1000.dev.tar.gz](https://msmarco.z22.web.core.windows.net/msmarcoranking/top1000.dev.tar.gz)

### Outputs

All outputs go to `artifacts/` (gitignored):
- `artifacts/results.json` -- machine-readable experiment results
- `artifacts/report.md` -- formatted result tables
- `artifacts/train_summary.json` -- training metadata
- `artifacts/models/*.pt` -- trained model checkpoints
- `artifacts/indexes/*` -- serialized token indexes

## Project Structure

```
src/qpact/
  cli.py              # Command-line interface
  config.py           # YAML config loading and validation
  pipeline.py         # Top-level pipeline orchestration
  data/
    prepare.py        # Data loading (MS MARCO + smoke)
  modeling/
    late_interaction.py  # ColBERT-style model with adaptive gating
  training/
    tokenizer.py      # Simple regex tokenizer
    trainer.py        # Training loop with hard-negative mining
  evaluation/
    evaluator.py      # BM25 and neural evaluation
    metrics.py        # IR metrics (MRR, nDCG, Recall) + bootstrap tests
    report.py         # Markdown report generation
  utils/
    io.py             # File I/O helpers
    repro.py          # Reproducibility (seeds, device resolution)
configs/
  smoke.yaml          # Quick pipeline test config
  full.yaml           # Full MS MARCO config
```

## Limitations

- The simple regex tokenizer and MLP encoder are not competitive with pretrained transformer encoders used in production ColBERT. This is a research framework for studying the pruning mechanism itself.
- Neural evaluation uses brute-force reranking over candidate passages, not an ANN index, so latency numbers do not reflect production retrieval systems.
- The BM25 baseline uses `rank-bm25` (pure Python), not Pyserini/Lucene. The experiment name `bm25_pyserini_baseline` is a carry-over.

## License

This project is for research purposes. MS MARCO data is subject to [Microsoft's dataset license](https://microsoft.github.io/msmarco/).
