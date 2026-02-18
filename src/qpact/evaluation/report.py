from __future__ import annotations

from pathlib import Path
from typing import Any

from qpact.utils.io import read_json


def generate_report(cfg: dict[str, Any]) -> Path:
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    results_path = artifacts_dir / "results.json"
    if not results_path.exists():
        raise FileNotFoundError("artifacts/results.json does not exist; run eval first")

    results = read_json(results_path)
    report_path = artifacts_dir / "report.md"

    lines: list[str] = []
    lines.append(f"# {results['project']['title']}")
    lines.append("")
    lines.append("## Research Question")
    lines.append(results["project"]["research_question"])
    lines.append("")
    lines.append(f"Generated at: {results['generated_at_utc']}")
    lines.append("")

    lines.append("## Experiment Summary")
    lines.append("")
    lines.append(
        "| Experiment | Family | MRR@10 | nDCG@10 | Recall@100 | Recall@1000 | P95 latency (ms) | QPS | GPU mem (GB) | Index size (GB) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for exp in results["experiments"]:
        metrics = exp["metrics"]
        lines.append(
            "| {name} | {family} | {mrr:.4f} | {ndcg:.4f} | {r100:.4f} | {r1000:.4f} | {lat:.2f} | {qps:.2f} | {mem:.3f} | {idx:.3f} |".format(
                name=exp["name"],
                family=exp["family"],
                mrr=metrics["MRR@10"],
                ndcg=metrics["nDCG@10"],
                r100=metrics["Recall@100"],
                r1000=metrics["Recall@1000"],
                lat=metrics["P95 latency per query (ms)"],
                qps=metrics["Throughput (queries/s)"],
                mem=metrics["GPU memory at inference (GB)"],
                idx=metrics["Index size on disk (GB)"],
            )
        )

    if results.get("significance"):
        lines.append("")
        lines.append("## Paired Bootstrap Significance Tests")
        lines.append("")
        lines.append("| Experiment | vs | MRR delta | MRR p-value | nDCG delta | nDCG p-value |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for item in results["significance"]:
            lines.append(
                "| {exp} | {vs} | {mrr_delta:.5f} | {mrr_p:.4f} | {ndcg_delta:.5f} | {ndcg_p:.4f} |".format(
                    exp=item["experiment"],
                    vs=item["vs"],
                    mrr_delta=item["MRR@10"]["delta"],
                    mrr_p=item["MRR@10"]["p_value"],
                    ndcg_delta=item["nDCG@10"]["delta"],
                    ndcg_p=item["nDCG@10"]["p_value"],
                )
            )

    lines.append("")
    lines.append("## Required Baseline and Ablations")
    lines.append("- Baseline: BM25 (Pyserini) lexical retrieval baseline")
    lines.append("- Baseline: standard ColBERT-style late-interaction model without adaptive pruning")
    lines.append("- Ablation: Remove gating head (no pruning).")
    lines.append("- Ablation: Fixed top-k token pruning instead of adaptive gating.")
    lines.append("- Ablation: Disable hard-negative refresh (static negatives only).")
    lines.append("- Ablation: FLOPs regularization weight sweep (0, low, high).")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
