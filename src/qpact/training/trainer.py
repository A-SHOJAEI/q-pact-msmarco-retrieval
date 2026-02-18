from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW

from qpact.modeling.late_interaction import LateInteractionRetriever, ModelShape
from qpact.training.tokenizer import SimpleTokenizer
from qpact.utils.io import ensure_dir, write_json
from qpact.utils.repro import resolve_device, set_reproducibility


@dataclass
class QueryTrainingRecord:
    qid: int
    query: str
    positive_pids: list[int]
    negative_pool: list[int]


def train_all_experiments(cfg: dict[str, Any]) -> dict[str, Any]:
    runtime_cfg = cfg["runtime"]
    training_cfg = cfg["training"]
    model_cfg = cfg["model"]

    set_reproducibility(seed=int(runtime_cfg["seed"]), deterministic=bool(runtime_cfg["deterministic"]))
    device = resolve_device(str(runtime_cfg.get("device", "auto")))

    processed_dir = Path(cfg["paths"]["processed_dir"])
    models_dir = ensure_dir(Path(cfg["paths"]["models_dir"]))
    artifacts_dir = ensure_dir(Path(cfg["paths"]["artifacts_dir"]))

    corpus_df = pd.read_parquet(processed_dir / "corpus.parquet")
    train_queries_df = pd.read_parquet(processed_dir / "train_queries.parquet")
    train_qrels_df = pd.read_parquet(processed_dir / "train_qrels.parquet")
    train_candidates_df = pd.read_parquet(processed_dir / "train_candidates.parquet")

    passage_by_pid = {int(row.pid): str(row.passage) for row in corpus_df.itertuples(index=False)}
    query_by_qid = {int(row.qid): str(row.query) for row in train_queries_df.itertuples(index=False)}

    tokenizer = SimpleTokenizer.build(
        texts=list(corpus_df["passage"].astype(str).tolist())
        + list(train_queries_df["query"].astype(str).tolist()),
        max_vocab_size=50_000,
        min_freq=1,
    )

    train_records = _build_training_records(
        query_by_qid=query_by_qid,
        train_qrels_df=train_qrels_df,
        train_candidates_df=train_candidates_df,
        all_pids=list(passage_by_pid.keys()),
        seed=int(runtime_cfg["seed"]),
    )

    max_query_tokens = int(model_cfg["max_query_tokens"])
    max_passage_tokens = int(model_cfg["max_passage_tokens"])

    results: list[dict[str, Any]] = []

    for exp_index, experiment in enumerate(cfg["experiments"]):
        if experiment["kind"] != "neural":
            continue

        exp_seed = int(runtime_cfg["seed"]) + exp_index
        rng = random.Random(exp_seed)

        model = LateInteractionRetriever(
            ModelShape(
                vocab_size=tokenizer.vocab_size,
                embed_dim=int(model_cfg["embed_dim"]),
                hidden_dim=int(model_cfg["hidden_dim"]),
            )
        ).to(device)

        optimizer = AdamW(
            model.parameters(),
            lr=float(training_cfg["learning_rate"]),
            weight_decay=float(training_cfg["weight_decay"]),
        )

        history = _train_single_experiment(
            model=model,
            tokenizer=tokenizer,
            train_records=train_records,
            passage_by_pid=passage_by_pid,
            optimizer=optimizer,
            device=device,
            epochs=int(training_cfg["epochs"]),
            batch_size=int(training_cfg["batch_size"]),
            negatives_per_query=int(training_cfg["negatives_per_query"]),
            margin=float(training_cfg["margin"]),
            hard_negative_refresh=bool(experiment.get("hard_negative_refresh", True)),
            hard_negative_candidates=int(training_cfg["hard_negative_candidates"]),
            hard_negative_refresh_every=int(training_cfg["hard_negative_refresh_every"]),
            max_steps_per_epoch=training_cfg.get("max_steps_per_epoch"),
            pruning_mode=str(experiment.get("pruning_mode", "adaptive")),
            fixed_topk=int(model_cfg["fixed_topk"]),
            flops_weight=float(experiment.get("flops_weight", 0.0)),
            max_query_tokens=max_query_tokens,
            max_passage_tokens=max_passage_tokens,
            rng=rng,
        )

        checkpoint_path = models_dir / f"{experiment['name']}.pt"
        torch.save(
            {
                "experiment": experiment,
                "model_cfg": {
                    "embed_dim": int(model_cfg["embed_dim"]),
                    "hidden_dim": int(model_cfg["hidden_dim"]),
                    "max_query_tokens": max_query_tokens,
                    "max_passage_tokens": max_passage_tokens,
                    "fixed_topk": int(model_cfg["fixed_topk"]),
                },
                "tokenizer": tokenizer.to_state(),
                "model_state": model.state_dict(),
                "history": history,
            },
            checkpoint_path,
        )

        results.append(
            {
                "name": experiment["name"],
                "checkpoint": str(checkpoint_path),
                "epochs": int(training_cfg["epochs"]),
                "final_loss": history[-1]["mean_loss"] if history else None,
                "final_keep_rate": history[-1]["mean_keep_rate"] if history else None,
            }
        )

    summary = {
        "trained_experiments": results,
        "device": str(device),
        "num_train_queries": len(train_records),
        "vocab_size": tokenizer.vocab_size,
    }
    write_json(artifacts_dir / "train_summary.json", summary)
    return summary


def _build_training_records(
    query_by_qid: dict[int, str],
    train_qrels_df: pd.DataFrame,
    train_candidates_df: pd.DataFrame,
    all_pids: list[int],
    seed: int,
) -> list[QueryTrainingRecord]:
    rng = random.Random(seed)

    positives_by_qid: dict[int, list[int]] = {
        int(qid): sorted(set(group["pid"].astype(int).tolist())) for qid, group in train_qrels_df.groupby("qid")
    }

    candidates_by_qid: dict[int, list[int]] = {
        int(qid): sorted(set(group["pid"].astype(int).tolist()))
        for qid, group in train_candidates_df.groupby("qid")
    }

    records: list[QueryTrainingRecord] = []
    for qid, positives in positives_by_qid.items():
        if qid not in query_by_qid:
            continue

        candidate_pool = [pid for pid in candidates_by_qid.get(qid, []) if pid not in positives]
        if not candidate_pool:
            candidate_pool = [pid for pid in all_pids if pid not in positives]
            rng.shuffle(candidate_pool)
            candidate_pool = candidate_pool[: max(128, len(positives) * 8)]

        records.append(
            QueryTrainingRecord(
                qid=qid,
                query=query_by_qid[qid],
                positive_pids=positives,
                negative_pool=candidate_pool,
            )
        )

    if not records:
        raise ValueError("No training records could be built. Check prepared training tables.")

    return records


def _train_single_experiment(
    model: LateInteractionRetriever,
    tokenizer: SimpleTokenizer,
    train_records: list[QueryTrainingRecord],
    passage_by_pid: dict[int, str],
    optimizer: AdamW,
    device: torch.device,
    epochs: int,
    batch_size: int,
    negatives_per_query: int,
    margin: float,
    hard_negative_refresh: bool,
    hard_negative_candidates: int,
    hard_negative_refresh_every: int,
    max_steps_per_epoch: int | None,
    pruning_mode: str,
    fixed_topk: int,
    flops_weight: float,
    max_query_tokens: int,
    max_passage_tokens: int,
    rng: random.Random,
) -> list[dict[str, float]]:
    history: list[dict[str, float]] = []

    negative_assignments = _initialize_negative_assignments(
        train_records=train_records,
        negatives_per_query=negatives_per_query,
        rng=rng,
    )

    for epoch in range(epochs):
        model.train()

        if hard_negative_refresh and epoch > 0 and epoch % max(hard_negative_refresh_every, 1) == 0:
            negative_assignments = _refresh_hard_negatives(
                model=model,
                tokenizer=tokenizer,
                train_records=train_records,
                negative_assignments=negative_assignments,
                passage_by_pid=passage_by_pid,
                negatives_per_query=negatives_per_query,
                hard_negative_candidates=hard_negative_candidates,
                pruning_mode=pruning_mode,
                fixed_topk=fixed_topk,
                max_query_tokens=max_query_tokens,
                max_passage_tokens=max_passage_tokens,
                device=device,
                rng=rng,
            )

        epoch_records = train_records.copy()
        rng.shuffle(epoch_records)

        step = 0
        running_losses: list[float] = []
        running_rank_losses: list[float] = []
        running_flops_losses: list[float] = []
        running_keep_rates: list[float] = []

        for batch_start in range(0, len(epoch_records), batch_size):
            if max_steps_per_epoch is not None and step >= int(max_steps_per_epoch):
                break

            batch = epoch_records[batch_start : batch_start + batch_size]
            if not batch:
                continue

            queries: list[str] = []
            pos_passages: list[str] = []
            neg_queries: list[str] = []
            neg_passages: list[str] = []

            for record in batch:
                pos_pid = rng.choice(record.positive_pids)
                queries.append(record.query)
                pos_passages.append(passage_by_pid[pos_pid])

                selected_negatives = negative_assignments[record.qid]
                for neg_pid in selected_negatives:
                    neg_queries.append(record.query)
                    neg_passages.append(passage_by_pid[neg_pid])

            query_encoding = tokenizer.batch_encode(queries, max_query_tokens, device=device)
            pos_encoding = tokenizer.batch_encode(pos_passages, max_passage_tokens, device=device)

            pos_scores, pos_keep = model.score(
                query_ids=query_encoding.input_ids,
                query_mask=query_encoding.attention_mask,
                passage_ids=pos_encoding.input_ids,
                passage_mask=pos_encoding.attention_mask,
                pruning_mode=pruning_mode,
                fixed_topk=fixed_topk,
            )

            neg_query_encoding = tokenizer.batch_encode(neg_queries, max_query_tokens, device=device)
            neg_passage_encoding = tokenizer.batch_encode(neg_passages, max_passage_tokens, device=device)
            neg_scores_flat, neg_keep_flat = model.score(
                query_ids=neg_query_encoding.input_ids,
                query_mask=neg_query_encoding.attention_mask,
                passage_ids=neg_passage_encoding.input_ids,
                passage_mask=neg_passage_encoding.attention_mask,
                pruning_mode=pruning_mode,
                fixed_topk=fixed_topk,
            )

            neg_scores = neg_scores_flat.view(len(batch), negatives_per_query)
            neg_keep = neg_keep_flat.view(len(batch), negatives_per_query)

            rank_loss = torch.relu(margin - pos_scores.unsqueeze(1) + neg_scores).mean()
            flops_loss = 1.0 - torch.cat([pos_keep, neg_keep.flatten()]).mean()
            loss = rank_loss + flops_weight * flops_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_losses.append(float(loss.detach().cpu().item()))
            running_rank_losses.append(float(rank_loss.detach().cpu().item()))
            running_flops_losses.append(float(flops_loss.detach().cpu().item()))
            running_keep_rates.append(float(pos_keep.mean().detach().cpu().item()))
            step += 1

        history.append(
            {
                "epoch": float(epoch + 1),
                "mean_loss": float(np.mean(running_losses)) if running_losses else 0.0,
                "mean_rank_loss": float(np.mean(running_rank_losses)) if running_rank_losses else 0.0,
                "mean_flops_loss": float(np.mean(running_flops_losses)) if running_flops_losses else 0.0,
                "mean_keep_rate": float(np.mean(running_keep_rates)) if running_keep_rates else 0.0,
            }
        )

    return history


def _initialize_negative_assignments(
    train_records: list[QueryTrainingRecord],
    negatives_per_query: int,
    rng: random.Random,
) -> dict[int, list[int]]:
    assignments: dict[int, list[int]] = {}
    for record in train_records:
        assignments[record.qid] = _sample_negatives(record.negative_pool, negatives_per_query, rng=rng)
    return assignments


def _sample_negatives(pool: list[int], num_samples: int, rng: random.Random) -> list[int]:
    if not pool:
        raise ValueError("Negative pool is empty")
    if len(pool) >= num_samples:
        return rng.sample(pool, num_samples)
    return [rng.choice(pool) for _ in range(num_samples)]


def _refresh_hard_negatives(
    model: LateInteractionRetriever,
    tokenizer: SimpleTokenizer,
    train_records: list[QueryTrainingRecord],
    negative_assignments: dict[int, list[int]],
    passage_by_pid: dict[int, str],
    negatives_per_query: int,
    hard_negative_candidates: int,
    pruning_mode: str,
    fixed_topk: int,
    max_query_tokens: int,
    max_passage_tokens: int,
    device: torch.device,
    rng: random.Random,
) -> dict[int, list[int]]:
    model.eval()
    refreshed = dict(negative_assignments)

    with torch.no_grad():
        for record in train_records:
            candidate_ids = _sample_negatives(
                record.negative_pool,
                num_samples=max(hard_negative_candidates, negatives_per_query),
                rng=rng,
            )

            query_texts = [record.query] * len(candidate_ids)
            passage_texts = [passage_by_pid[pid] for pid in candidate_ids]

            query_encoding = tokenizer.batch_encode(query_texts, max_query_tokens, device=device)
            passage_encoding = tokenizer.batch_encode(passage_texts, max_passage_tokens, device=device)
            scores, _ = model.score(
                query_ids=query_encoding.input_ids,
                query_mask=query_encoding.attention_mask,
                passage_ids=passage_encoding.input_ids,
                passage_mask=passage_encoding.attention_mask,
                pruning_mode=pruning_mode,
                fixed_topk=fixed_topk,
            )

            ranked = sorted(
                zip(candidate_ids, scores.detach().cpu().tolist()),
                key=lambda item: item[1],
                reverse=True,
            )
            refreshed[record.qid] = [pid for pid, _ in ranked[:negatives_per_query]]

    model.train()
    return refreshed
