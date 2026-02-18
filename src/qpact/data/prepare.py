"""Data preparation for Q-PACT retrieval experiments.

Supports two modes:
  - smoke: generates small synthetic data for pipeline testing
  - msmarco: loads real MS MARCO passage ranking data

MS MARCO data can be loaded from:
  1. HuggingFace datasets (default)
  2. Local TSV files downloaded from the official MS MARCO site
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import pandas as pd

from qpact.utils.io import ensure_dir, write_json

logger = logging.getLogger(__name__)


def prepare_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Prepare data according to the config mode (smoke or msmarco)."""
    mode = cfg["data"]["mode"]
    processed_dir = ensure_dir(Path(cfg["paths"]["processed_dir"]))
    seed = int(cfg["runtime"]["seed"])

    if mode == "smoke":
        return _prepare_smoke_data(cfg, processed_dir, seed)
    elif mode == "msmarco":
        return _prepare_msmarco_data(cfg, processed_dir, seed)
    else:
        raise ValueError("Unsupported data mode: " + mode)


# ---------------------------------------------------------------------------
# Smoke data (synthetic, for pipeline testing only)
# ---------------------------------------------------------------------------

_SMOKE_TOPICS = [
    ("climate change effects", [
        "Global warming causes rising sea levels that threaten coastal cities worldwide.",
        "Deforestation contributes significantly to increased carbon dioxide in the atmosphere.",
        "Ocean acidification due to CO2 absorption endangers marine ecosystems and coral reefs.",
        "Extreme weather events like hurricanes and droughts are becoming more frequent.",
        "Melting glaciers and ice sheets contribute to global sea level rise.",
        "Agricultural yields are declining in many regions due to changing precipitation patterns.",
    ]),
    ("machine learning applications", [
        "Neural networks excel at image classification tasks across many domains.",
        "Natural language processing enables machines to understand human text.",
        "Recommendation systems use collaborative filtering to suggest relevant items.",
        "Reinforcement learning agents can master complex game strategies.",
        "Transfer learning reduces the data needed to train models for new tasks.",
        "Generative adversarial networks produce realistic synthetic images.",
    ]),
    ("space exploration history", [
        "The Apollo 11 mission successfully landed humans on the Moon in 1969.",
        "The Hubble Space Telescope has captured images of distant galaxies.",
        "Mars rovers have found evidence suggesting water once existed on Mars.",
        "The International Space Station orbits Earth at approximately 400 km altitude.",
        "Voyager probes have traveled beyond the heliosphere into interstellar space.",
        "SpaceX reusable rockets significantly reduced the cost of orbital launches.",
    ]),
    ("nutrition science", [
        "Dietary fiber promotes healthy digestion and reduces cholesterol levels.",
        "Omega-3 fatty acids found in fish support cardiovascular health.",
        "Excessive sugar consumption is linked to obesity and type 2 diabetes.",
        "Vitamin D deficiency affects bone density and immune function.",
        "Antioxidants in fruits and vegetables help protect cells from damage.",
        "Balanced protein intake supports muscle maintenance and repair.",
    ]),
    ("renewable energy technology", [
        "Solar photovoltaic panels convert sunlight directly into electricity.",
        "Wind turbines generate clean energy from atmospheric air currents.",
        "Hydroelectric dams harness flowing water to produce sustainable power.",
        "Battery storage systems address the intermittency of solar and wind energy.",
        "Geothermal energy taps heat from deep underground for electricity generation.",
        "Hydrogen fuel cells produce electricity through chemical reactions with zero emissions.",
    ]),
]


def _prepare_smoke_data(
    cfg: dict[str, Any], processed_dir: Path, seed: int,
) -> dict[str, Any]:
    """Generate small synthetic dataset for pipeline testing."""
    smoke_cfg = cfg["data"]["smoke"]
    num_topics = min(int(smoke_cfg["num_topics"]), len(_SMOKE_TOPICS))
    passages_per_topic = int(smoke_cfg["passages_per_topic"])
    train_queries_per_topic = int(smoke_cfg["train_queries_per_topic"])
    dev_queries_per_topic = int(smoke_cfg["dev_queries_per_topic"])
    negatives_per_query = int(smoke_cfg["negatives_per_query"])

    rng = random.Random(seed)

    # Build corpus
    corpus_rows: list[dict[str, Any]] = []
    pid = 0
    topic_pids: dict[int, list[int]] = {}
    for t_idx in range(num_topics):
        _topic_name, base_passages = _SMOKE_TOPICS[t_idx]
        topic_pids[t_idx] = []
        for p_idx in range(passages_per_topic):
            text = base_passages[p_idx % len(base_passages)]
            if p_idx >= len(base_passages):
                text = text + " (variant " + str(p_idx) + ")"
            corpus_rows.append({"pid": pid, "passage": text})
            topic_pids[t_idx].append(pid)
            pid += 1

    corpus_df = pd.DataFrame(corpus_rows)

    # Build queries and qrels
    train_q_rows: list[dict[str, Any]] = []
    dev_q_rows: list[dict[str, Any]] = []
    train_qrel_rows: list[dict[str, Any]] = []
    dev_qrel_rows: list[dict[str, Any]] = []
    train_cand_rows: list[dict[str, Any]] = []
    dev_cand_rows: list[dict[str, Any]] = []
    qid = 0
    all_pids = list(range(pid))

    for t_idx in range(num_topics):
        topic_name = _SMOKE_TOPICS[t_idx][0]
        on_topic = topic_pids[t_idx]
        off_topic = [p for p in all_pids if p not in on_topic]

        for qi in range(train_queries_per_topic):
            query = "What are " + topic_name + "? (train query " + str(qi) + ")"
            pos_pid = rng.choice(on_topic)
            negs = rng.sample(off_topic, min(negatives_per_query, len(off_topic)))

            train_q_rows.append({"qid": qid, "query": query})
            train_qrel_rows.append({"qid": qid, "pid": pos_pid, "relevance": 1})
            train_cand_rows.append({"qid": qid, "pid": pos_pid})
            for neg_pid in negs:
                train_cand_rows.append({"qid": qid, "pid": neg_pid})
            qid += 1

        for qi in range(dev_queries_per_topic):
            query = "Tell me about " + topic_name + " (dev query " + str(qi) + ")"
            pos_pid = rng.choice(on_topic)
            negs = rng.sample(off_topic, min(negatives_per_query, len(off_topic)))

            dev_q_rows.append({"qid": qid, "query": query})
            dev_qrel_rows.append({"qid": qid, "pid": pos_pid, "relevance": 1})
            dev_cand_rows.append({"qid": qid, "pid": pos_pid})
            for neg_pid in negs:
                dev_cand_rows.append({"qid": qid, "pid": neg_pid})
            qid += 1

    _save_parquets(
        processed_dir,
        corpus_df=corpus_df,
        train_queries_df=pd.DataFrame(train_q_rows),
        dev_queries_df=pd.DataFrame(dev_q_rows),
        train_qrels_df=pd.DataFrame(train_qrel_rows),
        dev_qrels_df=pd.DataFrame(dev_qrel_rows),
        train_candidates_df=pd.DataFrame(train_cand_rows),
        dev_candidates_df=pd.DataFrame(dev_cand_rows),
    )

    manifest = {
        "mode": "smoke",
        "seed": seed,
        "num_passages": len(corpus_rows),
        "num_train_queries": len(train_q_rows),
        "num_dev_queries": len(dev_q_rows),
    }
    write_json(processed_dir / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Real MS MARCO data
# ---------------------------------------------------------------------------

def _prepare_msmarco_data(
    cfg: dict[str, Any], processed_dir: Path, seed: int,
) -> dict[str, Any]:
    """Load real MS MARCO passage ranking data.

    Attempts HuggingFace datasets first, falls back to local TSV files
    if configured.
    """
    msmarco_cfg = cfg["data"]["msmarco"]
    max_train_queries = int(msmarco_cfg.get("max_train_queries", 50000))
    subset_seed = int(msmarco_cfg.get("subset_seed", seed))

    try:
        return _load_msmarco_hf(cfg, processed_dir, max_train_queries, subset_seed)
    except Exception as exc:
        logger.warning("HuggingFace loading failed (%s), trying local TSV files.", exc)
        raw_dir = Path(cfg["paths"]["raw_dir"])
        return _load_msmarco_local(raw_dir, processed_dir, max_train_queries, subset_seed)


def _load_msmarco_hf(
    cfg: dict[str, Any],
    processed_dir: Path,
    max_train_queries: int,
    subset_seed: int,
) -> dict[str, Any]:
    """Load MS MARCO from HuggingFace datasets hub."""
    from datasets import load_dataset  # type: ignore[import-untyped]

    logger.info("Loading MS MARCO passage corpus from HuggingFace...")
    corpus_ds = load_dataset(
        "microsoft/ms_marco", "v1.1", split="train",
        trust_remote_code=True,
    )

    # MS MARCO HF has passages embedded in each query row;
    # extract unique passages
    logger.info("Extracting unique passages...")
    passage_map: dict[str, int] = {}
    corpus_rows: list[dict[str, Any]] = []
    pid_counter = 0

    for row in corpus_ds:
        passages = row.get("passages", {})
        texts = passages.get("passage_text", [])
        for text in texts:
            if text not in passage_map:
                passage_map[text] = pid_counter
                corpus_rows.append({"pid": pid_counter, "passage": text})
                pid_counter += 1

    corpus_df = pd.DataFrame(corpus_rows)
    logger.info("Corpus: %d unique passages", len(corpus_df))

    # Extract queries and qrels
    logger.info("Extracting queries and relevance judgments...")
    train_q_rows: list[dict[str, Any]] = []
    dev_q_rows: list[dict[str, Any]] = []
    train_qrel_rows: list[dict[str, Any]] = []
    dev_qrel_rows: list[dict[str, Any]] = []
    train_cand_rows: list[dict[str, Any]] = []
    dev_cand_rows: list[dict[str, Any]] = []

    rng = random.Random(subset_seed)

    all_rows = list(corpus_ds)
    rng.shuffle(all_rows)

    # Split: use first 80% for train, last 20% for dev
    split_idx = int(len(all_rows) * 0.8)
    train_split = all_rows[:split_idx]
    dev_split = all_rows[split_idx:]

    if max_train_queries and len(train_split) > max_train_queries:
        train_split = train_split[:max_train_queries]

    dev_limit = max(1000, max_train_queries // 5)
    if len(dev_split) > dev_limit:
        dev_split = dev_split[:dev_limit]

    qid = 0
    for row in train_split:
        query = row["query"]
        passages = row.get("passages", {})
        texts = passages.get("passage_text", [])
        is_selected = passages.get("is_selected", [])

        if not texts:
            continue

        train_q_rows.append({"qid": qid, "query": query})
        for text, selected in zip(texts, is_selected):
            pid = passage_map[text]
            train_cand_rows.append({"qid": qid, "pid": pid})
            if selected:
                train_qrel_rows.append({"qid": qid, "pid": pid, "relevance": 1})
        qid += 1

    for row in dev_split:
        query = row["query"]
        passages = row.get("passages", {})
        texts = passages.get("passage_text", [])
        is_selected = passages.get("is_selected", [])

        if not texts:
            continue

        dev_q_rows.append({"qid": qid, "query": query})
        for text, selected in zip(texts, is_selected):
            pid = passage_map[text]
            dev_cand_rows.append({"qid": qid, "pid": pid})
            if selected:
                dev_qrel_rows.append({"qid": qid, "pid": pid, "relevance": 1})
        qid += 1

    _save_parquets(
        processed_dir,
        corpus_df=corpus_df,
        train_queries_df=pd.DataFrame(train_q_rows),
        dev_queries_df=pd.DataFrame(dev_q_rows),
        train_qrels_df=pd.DataFrame(train_qrel_rows),
        dev_qrels_df=pd.DataFrame(dev_qrel_rows),
        train_candidates_df=pd.DataFrame(train_cand_rows),
        dev_candidates_df=pd.DataFrame(dev_cand_rows),
    )

    manifest = {
        "mode": "msmarco",
        "source": "huggingface/microsoft/ms_marco",
        "seed": subset_seed,
        "num_passages": len(corpus_df),
        "num_train_queries": len(train_q_rows),
        "num_dev_queries": len(dev_q_rows),
    }
    write_json(processed_dir / "manifest.json", manifest)
    return manifest


def _load_msmarco_local(
    raw_dir: Path,
    processed_dir: Path,
    max_train_queries: int,
    subset_seed: int,
) -> dict[str, Any]:
    """Load MS MARCO from local TSV/tarball files in raw_dir.

    Expected files (after extraction):
      - collection.tsv   (pid TAB passage)
      - queries.train.tsv (qid TAB query)
      - queries.dev.tsv   (qid TAB query)
      - qrels.train.tsv   (qid 0 pid 1)
      - qrels.dev.tsv     (qid 0 pid 1)
      - top1000.dev.tsv   (qid pid query passage)
    """
    collection_path = raw_dir / "collection.tsv"
    if not collection_path.exists():
        raise FileNotFoundError(
            "MS MARCO collection.tsv not found at " + str(collection_path) + ". "
            "Download from https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz "
            "and extract into data/raw/."
        )

    logger.info("Loading collection.tsv ...")
    corpus_rows: list[dict[str, Any]] = []
    with collection_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                corpus_rows.append({"pid": int(parts[0]), "passage": parts[1]})
    corpus_df = pd.DataFrame(corpus_rows)

    train_queries_path = raw_dir / "queries.train.tsv"
    train_q_rows = _load_queries_tsv(train_queries_path)

    dev_queries_path = raw_dir / "queries.dev.tsv"
    dev_q_rows = _load_queries_tsv(dev_queries_path)

    train_qrels_path = raw_dir / "qrels.train.tsv"
    train_qrel_rows = _load_qrels_tsv(train_qrels_path)

    dev_qrels_path = raw_dir / "qrels.dev.tsv"
    dev_qrel_rows = _load_qrels_tsv(dev_qrels_path)

    rng = random.Random(subset_seed)
    if max_train_queries and len(train_q_rows) > max_train_queries:
        rng.shuffle(train_q_rows)
        selected_qids = {r["qid"] for r in train_q_rows[:max_train_queries]}
        train_q_rows = [r for r in train_q_rows if r["qid"] in selected_qids]
        train_qrel_rows = [r for r in train_qrel_rows if r["qid"] in selected_qids]

    dev_cand_rows: list[dict[str, Any]] = []
    top1000_path = raw_dir / "top1000.dev.tsv"
    if top1000_path.exists():
        dev_cand_rows = _load_top1000_tsv(top1000_path)
    else:
        logger.warning("top1000.dev.tsv not found; using qrels as candidates.")
        for r in dev_qrel_rows:
            dev_cand_rows.append({"qid": r["qid"], "pid": r["pid"]})

    all_pids = set(corpus_df["pid"].tolist())
    train_qrel_df_temp = pd.DataFrame(train_qrel_rows)
    train_cand_rows: list[dict[str, Any]] = []
    for qid_val, group in train_qrel_df_temp.groupby("qid"):
        pos_pids = set(group["pid"].tolist())
        for p in pos_pids:
            train_cand_rows.append({"qid": int(qid_val), "pid": int(p)})
        neg_pool = list(all_pids - pos_pids)
        negs = rng.sample(neg_pool, min(100, len(neg_pool)))
        for p in negs:
            train_cand_rows.append({"qid": int(qid_val), "pid": int(p)})

    _save_parquets(
        processed_dir,
        corpus_df=corpus_df,
        train_queries_df=pd.DataFrame(train_q_rows),
        dev_queries_df=pd.DataFrame(dev_q_rows),
        train_qrels_df=pd.DataFrame(train_qrel_rows),
        dev_qrels_df=pd.DataFrame(dev_qrel_rows),
        train_candidates_df=pd.DataFrame(train_cand_rows),
        dev_candidates_df=pd.DataFrame(dev_cand_rows),
    )

    manifest = {
        "mode": "msmarco",
        "source": "local_tsv",
        "seed": subset_seed,
        "num_passages": len(corpus_df),
        "num_train_queries": len(train_q_rows),
        "num_dev_queries": len(dev_q_rows),
    }
    write_json(processed_dir / "manifest.json", manifest)
    return manifest


def _load_queries_tsv(path: Path) -> list[dict[str, Any]]:
    """Load queries from TSV (qid TAB query)."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                rows.append({"qid": int(parts[0]), "query": parts[1]})
    return rows


def _load_qrels_tsv(path: Path) -> list[dict[str, Any]]:
    """Load qrels from TSV (qid 0 pid relevance)."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4:
                rows.append({
                    "qid": int(parts[0]),
                    "pid": int(parts[2]),
                    "relevance": int(parts[3]),
                })
            elif len(parts) == 3:
                rows.append({
                    "qid": int(parts[0]),
                    "pid": int(parts[1]),
                    "relevance": int(parts[2]),
                })
    return rows


def _load_top1000_tsv(path: Path) -> list[dict[str, Any]]:
    """Load top1000.dev.tsv (qid pid query passage)."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                rows.append({"qid": int(parts[0]), "pid": int(parts[1])})
    return rows


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _save_parquets(
    processed_dir: Path,
    *,
    corpus_df: pd.DataFrame,
    train_queries_df: pd.DataFrame,
    dev_queries_df: pd.DataFrame,
    train_qrels_df: pd.DataFrame,
    dev_qrels_df: pd.DataFrame,
    train_candidates_df: pd.DataFrame,
    dev_candidates_df: pd.DataFrame,
) -> None:
    """Write all prepared DataFrames to parquet."""
    corpus_df.to_parquet(processed_dir / "corpus.parquet", index=False)
    train_queries_df.to_parquet(processed_dir / "train_queries.parquet", index=False)
    dev_queries_df.to_parquet(processed_dir / "dev_queries.parquet", index=False)
    train_qrels_df.to_parquet(processed_dir / "train_qrels.parquet", index=False)
    dev_qrels_df.to_parquet(processed_dir / "dev_qrels.parquet", index=False)
    train_candidates_df.to_parquet(processed_dir / "train_candidates.parquet", index=False)
    dev_candidates_df.to_parquet(processed_dir / "dev_candidates.parquet", index=False)
