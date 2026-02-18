from __future__ import annotations

import pickle
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi

from qpact.evaluation.metrics import compute_ir_metrics, paired_bootstrap_test
from qpact.modeling.late_interaction import LateInteractionRetriever, ModelShape
from qpact.training.tokenizer import SimpleTokenizer
from qpact.utils.io import ensure_dir, file_size_gb, write_json
from qpact.utils.repro import resolve_device, set_reproducibility


def evaluate_all_experiments(cfg: dict[str, Any]) -> dict[str, Any]:
    runtime_cfg = cfg["runtime"]
    set_reproducibility(seed=int(runtime_cfg["seed"]), deterministic=bool(runtime_cfg["deterministic"]))
    device = resolve_device(str(runtime_cfg.get("device", "auto")))

    processed_dir = Path(cfg["paths"]["processed_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    artifacts_dir = ensure_dir(Path(cfg["paths"]["artifacts_dir"]))
    indexes_dir = ensure_dir(Path(cfg["paths"]["indexes_dir"]))

    corpus_df = pd.read_parquet(processed_dir / "corpus.parquet")
    dev_queries_df = pd.read_parquet(processed_dir / "dev_queries.parquet")
    dev_qrels_df = pd.read_parquet(processed_dir / "dev_qrels.parquet")
    dev_candidates_df = pd.read_parquet(processed_dir / "dev_candidates.parquet")

    query_by_qid = {int(row.qid): str(row.query) for row in dev_queries_df.itertuples(index=False)}
    passage_by_pid = {int(row.pid): str(row.passage) for row in corpus_df.itertuples(index=False)}
    candidates_by_qid = {
        int(qid): [int(pid) for pid in group["pid"].tolist() if int(pid) in passage_by_pid]
        for qid, group in dev_candidates_df.groupby("qid")
    }
    qrels = _qrels_to_dict(dev_qrels_df)

    top_k = int(cfg["evaluation"]["top_k"])
    warmup_queries = int(cfg["evaluation"]["warmup_queries"])
    bootstrap_samples = int(cfg["evaluation"]["bootstrap_samples"])

    experiments_results: list[dict[str, Any]] = []
    per_query_cache: dict[str, dict[str, dict[int, float]]] = {}

    for experiment in cfg["experiments"]:
        if experiment["kind"] == "bm25":
            result, per_query = _evaluate_bm25(
                experiment=experiment,
                query_by_qid=query_by_qid,
                passage_by_pid=passage_by_pid,
                candidates_by_qid=candidates_by_qid,
                qrels=qrels,
                top_k=top_k,
                warmup_queries=warmup_queries,
                indexes_dir=indexes_dir,
            )
        else:
            checkpoint_path = models_dir / f"{experiment['name']}.pt"
            if not checkpoint_path.exists():
                continue
            result, per_query = _evaluate_neural(
                checkpoint_path=checkpoint_path,
                experiment=experiment,
                query_by_qid=query_by_qid,
                passage_by_pid=passage_by_pid,
                candidates_by_qid=candidates_by_qid,
                qrels=qrels,
                top_k=top_k,
                warmup_queries=warmup_queries,
                indexes_dir=indexes_dir,
                device=device,
            )

        experiments_results.append(result)
        per_query_cache[experiment["name"]] = per_query

    significance = _build_significance(
        experiments_results=experiments_results,
        per_query_cache=per_query_cache,
        bootstrap_samples=bootstrap_samples,
        seed=int(runtime_cfg["seed"]),
    )

    output = {
        "project": cfg["project"],
        "generated_at_utc": datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "device": str(device),
        "experiments": experiments_results,
        "significance": significance,
    }
    write_json(artifacts_dir / "results.json", output)
    return output


def _evaluate_bm25(
    experiment: dict[str, Any],
    query_by_qid: dict[int, str],
    passage_by_pid: dict[int, str],
    candidates_by_qid: dict[int, list[int]],
    qrels: dict[int, dict[int, int]],
    top_k: int,
    warmup_queries: int,
    indexes_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[int, float]]]:
    pid_order = sorted(passage_by_pid.keys())
    tokenized_corpus = [SimpleTokenizer._tokenize_text(passage_by_pid[pid]) for pid in pid_order]
    bm25 = BM25Okapi(tokenized_corpus)
    pid_to_idx = {pid: idx for idx, pid in enumerate(pid_order)}

    index_path = indexes_dir / f"{experiment['name']}_index.pkl"
    with index_path.open("wb") as handle:
        pickle.dump({"pid_order": pid_order, "tokenized_corpus": tokenized_corpus}, handle)

    rankings: dict[int, list[int]] = {}
    latencies_ms: list[float] = []

    query_items = sorted(query_by_qid.items())
    for warmup_qid, warmup_query in query_items[:warmup_queries]:
        _ = _rank_bm25_single_query(
            query=warmup_query,
            bm25=bm25,
            pid_order=pid_order,
            pid_to_idx=pid_to_idx,
            candidates=candidates_by_qid.get(warmup_qid),
            top_k=top_k,
        )

    timed_start = time.perf_counter()
    for qid, query in query_items:
        start = time.perf_counter()
        rankings[qid] = _rank_bm25_single_query(
            query=query,
            bm25=bm25,
            pid_order=pid_order,
            pid_to_idx=pid_to_idx,
            candidates=candidates_by_qid.get(qid),
            top_k=top_k,
        )
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
    timed_total = time.perf_counter() - timed_start

    effectiveness, per_query = compute_ir_metrics(rankings, qrels=qrels, top_k=top_k)
    result = {
        "name": experiment["name"],
        "family": experiment["family"],
        "kind": experiment["kind"],
        "description": experiment["description"],
        "metrics": {
            **effectiveness,
            "P95 latency per query (ms)": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
            "Throughput (queries/s)": float(len(query_items) / timed_total) if timed_total > 0 else 0.0,
            "GPU memory at inference (GB)": 0.0,
            "Index size on disk (GB)": file_size_gb(index_path),
        },
    }
    return result, per_query


def _rank_bm25_single_query(
    query: str,
    bm25: BM25Okapi,
    pid_order: list[int],
    pid_to_idx: dict[int, int],
    candidates: list[int] | None,
    top_k: int,
) -> list[int]:
    scores = bm25.get_scores(SimpleTokenizer._tokenize_text(query))

    if candidates:
        candidate_scored = []
        for pid in candidates:
            idx = pid_to_idx.get(pid)
            if idx is None:
                continue
            candidate_scored.append((pid, float(scores[idx])))
        candidate_scored.sort(key=lambda item: item[1], reverse=True)
        return [pid for pid, _ in candidate_scored[:top_k]]

    ranked_idx = np.argsort(scores)[::-1][:top_k]
    return [pid_order[int(idx)] for idx in ranked_idx]


def _evaluate_neural(
    checkpoint_path: Path,
    experiment: dict[str, Any],
    query_by_qid: dict[int, str],
    passage_by_pid: dict[int, str],
    candidates_by_qid: dict[int, list[int]],
    qrels: dict[int, dict[int, int]],
    top_k: int,
    warmup_queries: int,
    indexes_dir: Path,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, dict[int, float]]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    tokenizer = SimpleTokenizer.from_state(checkpoint["tokenizer"])
    model_cfg = checkpoint["model_cfg"]
    model = LateInteractionRetriever(
        ModelShape(
            vocab_size=tokenizer.vocab_size,
            embed_dim=int(model_cfg["embed_dim"]),
            hidden_dim=int(model_cfg["hidden_dim"]),
        )
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    max_query_tokens = int(model_cfg["max_query_tokens"])
    max_passage_tokens = int(model_cfg["max_passage_tokens"])
    fixed_topk = int(model_cfg["fixed_topk"])
    pruning_mode = str(experiment.get("pruning_mode", "adaptive"))

    index_path = indexes_dir / f"{experiment['name']}_token_index.pt"
    _write_neural_index(
        tokenizer=tokenizer,
        passage_by_pid=passage_by_pid,
        max_passage_tokens=max_passage_tokens,
        index_path=index_path,
    )

    query_items = sorted(query_by_qid.items())
    rankings: dict[int, list[int]] = {}
    latencies_ms: list[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device=device)

    with torch.no_grad():
        for warmup_qid, warmup_query in query_items[:warmup_queries]:
            _ = _rank_neural_single_query(
                model=model,
                tokenizer=tokenizer,
                query=warmup_query,
                candidate_pids=candidates_by_qid.get(warmup_qid, list(passage_by_pid.keys())),
                passage_by_pid=passage_by_pid,
                top_k=top_k,
                pruning_mode=pruning_mode,
                fixed_topk=fixed_topk,
                max_query_tokens=max_query_tokens,
                max_passage_tokens=max_passage_tokens,
                device=device,
            )

    timed_start = time.perf_counter()
    with torch.no_grad():
        for qid, query in query_items:
            start = time.perf_counter()
            rankings[qid] = _rank_neural_single_query(
                model=model,
                tokenizer=tokenizer,
                query=query,
                candidate_pids=candidates_by_qid.get(qid, list(passage_by_pid.keys())),
                passage_by_pid=passage_by_pid,
                top_k=top_k,
                pruning_mode=pruning_mode,
                fixed_topk=fixed_topk,
                max_query_tokens=max_query_tokens,
                max_passage_tokens=max_passage_tokens,
                device=device,
            )
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
    timed_total = time.perf_counter() - timed_start

    gpu_mem = 0.0
    if device.type == "cuda":
        gpu_mem = torch.cuda.max_memory_allocated(device=device) / (1024**3)

    effectiveness, per_query = compute_ir_metrics(rankings, qrels=qrels, top_k=top_k)
    result = {
        "name": experiment["name"],
        "family": experiment["family"],
        "kind": experiment["kind"],
        "description": experiment["description"],
        "metrics": {
            **effectiveness,
            "P95 latency per query (ms)": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
            "Throughput (queries/s)": float(len(query_items) / timed_total) if timed_total > 0 else 0.0,
            "GPU memory at inference (GB)": float(gpu_mem),
            "Index size on disk (GB)": file_size_gb(index_path),
        },
    }
    return result, per_query


def _rank_neural_single_query(
    model: LateInteractionRetriever,
    tokenizer: SimpleTokenizer,
    query: str,
    candidate_pids: list[int],
    passage_by_pid: dict[int, str],
    top_k: int,
    pruning_mode: str,
    fixed_topk: int,
    max_query_tokens: int,
    max_passage_tokens: int,
    device: torch.device,
    chunk_size: int = 256,
) -> list[int]:
    scored: list[tuple[int, float]] = []

    for start in range(0, len(candidate_pids), chunk_size):
        pids = candidate_pids[start : start + chunk_size]
        query_batch = [query] * len(pids)
        passage_batch = [passage_by_pid[pid] for pid in pids]

        q_encoding = tokenizer.batch_encode(query_batch, max_query_tokens, device=device)
        p_encoding = tokenizer.batch_encode(passage_batch, max_passage_tokens, device=device)
        scores, _ = model.score(
            query_ids=q_encoding.input_ids,
            query_mask=q_encoding.attention_mask,
            passage_ids=p_encoding.input_ids,
            passage_mask=p_encoding.attention_mask,
            pruning_mode=pruning_mode,
            fixed_topk=fixed_topk,
        )

        scored.extend(zip(pids, scores.detach().cpu().tolist()))

    scored.sort(key=lambda item: item[1], reverse=True)
    return [pid for pid, _ in scored[:top_k]]


def _write_neural_index(
    tokenizer: SimpleTokenizer,
    passage_by_pid: dict[int, str],
    max_passage_tokens: int,
    index_path: Path,
) -> None:
    pid_order = sorted(passage_by_pid.keys())
    ids = []
    masks = []
    for pid in pid_order:
        token_ids, attention = tokenizer.encode(passage_by_pid[pid], max_length=max_passage_tokens)
        ids.append(token_ids)
        masks.append(attention)

    torch.save(
        {
            "pid_order": pid_order,
            "input_ids": torch.tensor(ids, dtype=torch.int32),
            "attention_mask": torch.tensor(masks, dtype=torch.bool),
        },
        index_path,
    )


def _qrels_to_dict(qrels_df: pd.DataFrame) -> dict[int, dict[int, int]]:
    output: dict[int, dict[int, int]] = {}
    for row in qrels_df.itertuples(index=False):
        qid = int(row.qid)
        pid = int(row.pid)
        rel = int(row.relevance)
        output.setdefault(qid, {})[pid] = rel
    return output


def _build_significance(
    experiments_results: list[dict[str, Any]],
    per_query_cache: dict[str, dict[str, dict[int, float]]],
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    baseline_name = "colbert_no_pruning_baseline"
    if baseline_name not in per_query_cache:
        return []

    baseline = per_query_cache[baseline_name]
    entries: list[dict[str, Any]] = []

    for result in experiments_results:
        name = result["name"]
        if name == baseline_name or name not in per_query_cache:
            continue

        candidate = per_query_cache[name]
        mrr_stats = paired_bootstrap_test(
            baseline_values=baseline["rr"],
            candidate_values=candidate["rr"],
            n_samples=bootstrap_samples,
            seed=seed,
        )
        ndcg_stats = paired_bootstrap_test(
            baseline_values=baseline["ndcg"],
            candidate_values=candidate["ndcg"],
            n_samples=bootstrap_samples,
            seed=seed + 97,
        )

        entries.append(
            {
                "experiment": name,
                "vs": baseline_name,
                "MRR@10": mrr_stats,
                "nDCG@10": ndcg_stats,
            }
        )

    return entries
