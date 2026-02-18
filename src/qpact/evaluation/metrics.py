from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_ir_metrics(
    rankings: dict[int, list[int]],
    qrels: dict[int, dict[int, int]],
    top_k: int,
) -> tuple[dict[str, float], dict[str, dict[int, float]]]:
    per_query_rr: dict[int, float] = {}
    per_query_ndcg: dict[int, float] = {}
    per_query_recall_100: dict[int, float] = {}
    per_query_recall_1000: dict[int, float] = {}

    for qid, relevance_dict in qrels.items():
        ranked_pids = rankings.get(qid, [])

        rr = 0.0
        for rank, pid in enumerate(ranked_pids[:10], start=1):
            if relevance_dict.get(pid, 0) > 0:
                rr = 1.0 / rank
                break

        ndcg = _ndcg_at_k(ranked_pids, relevance_dict, k=10)
        recall_100 = _recall_at_k(ranked_pids, relevance_dict, k=100)
        recall_1000 = _recall_at_k(ranked_pids, relevance_dict, k=1000)

        per_query_rr[qid] = rr
        per_query_ndcg[qid] = ndcg
        per_query_recall_100[qid] = recall_100
        per_query_recall_1000[qid] = recall_1000

    summary = {
        "MRR@10": float(np.mean(list(per_query_rr.values()))) if per_query_rr else 0.0,
        "nDCG@10": float(np.mean(list(per_query_ndcg.values()))) if per_query_ndcg else 0.0,
        "Recall@100": float(np.mean(list(per_query_recall_100.values()))) if per_query_recall_100 else 0.0,
        "Recall@1000": float(np.mean(list(per_query_recall_1000.values()))) if per_query_recall_1000 else 0.0,
        "TopK": float(top_k),
    }

    per_query = {
        "rr": per_query_rr,
        "ndcg": per_query_ndcg,
        "recall_100": per_query_recall_100,
        "recall_1000": per_query_recall_1000,
    }
    return summary, per_query


def paired_bootstrap_test(
    baseline_values: dict[int, float],
    candidate_values: dict[int, float],
    n_samples: int,
    seed: int,
) -> dict[str, float]:
    qids = sorted(set(baseline_values.keys()) & set(candidate_values.keys()))
    if not qids:
        return {
            "delta": 0.0,
            "p_value": 1.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
        }

    base = np.array([baseline_values[qid] for qid in qids], dtype=np.float64)
    cand = np.array([candidate_values[qid] for qid in qids], dtype=np.float64)
    observed = float(cand.mean() - base.mean())

    rng = np.random.default_rng(seed)
    sample_diffs = np.zeros(n_samples, dtype=np.float64)
    n = len(qids)

    for i in range(n_samples):
        idx = rng.integers(0, n, size=n)
        sample_diffs[i] = float(cand[idx].mean() - base[idx].mean())

    two_sided_p = float(np.mean(np.abs(sample_diffs) >= abs(observed)))
    ci_low, ci_high = np.percentile(sample_diffs, [2.5, 97.5]).tolist()

    return {
        "delta": observed,
        "p_value": two_sided_p,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def _recall_at_k(ranked_pids: list[int], relevance: dict[int, int], k: int) -> float:
    relevant = {pid for pid, rel in relevance.items() if rel > 0}
    if not relevant:
        return 0.0
    hits = len([pid for pid in ranked_pids[:k] if pid in relevant])
    return hits / len(relevant)


def _ndcg_at_k(ranked_pids: list[int], relevance: dict[int, int], k: int) -> float:
    dcg = 0.0
    for i, pid in enumerate(ranked_pids[:k]):
        rel = relevance.get(pid, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(i + 2)

    ideal_rels = sorted([rel for rel in relevance.values() if rel > 0], reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal_rels[:k]):
        idcg += (2**rel - 1) / math.log2(i + 2)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg
