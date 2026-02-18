from __future__ import annotations

from pathlib import Path
from typing import Any

from qpact.data.prepare import prepare_data
from qpact.evaluation.evaluator import evaluate_all_experiments
from qpact.evaluation.report import generate_report
from qpact.training.trainer import train_all_experiments
from qpact.utils.io import ensure_dir


def run_data(cfg: dict[str, Any]) -> dict[str, Any]:
    for key in ("raw_dir", "processed_dir", "artifacts_dir", "models_dir", "indexes_dir"):
        ensure_dir(Path(cfg["paths"][key]))
    return prepare_data(cfg)


def run_train(cfg: dict[str, Any]) -> dict[str, Any]:
    _assert_prepared(cfg)
    return train_all_experiments(cfg)


def run_eval(cfg: dict[str, Any]) -> dict[str, Any]:
    _assert_prepared(cfg)
    return evaluate_all_experiments(cfg)


def run_report(cfg: dict[str, Any]) -> Path:
    return generate_report(cfg)


def run_all(cfg: dict[str, Any]) -> dict[str, Any]:
    data_summary = run_data(cfg)
    train_summary = run_train(cfg)
    eval_summary = run_eval(cfg)
    report_path = run_report(cfg)

    return {
        "data": data_summary,
        "train": train_summary,
        "eval": eval_summary,
        "report": str(report_path),
    }


def _assert_prepared(cfg: dict[str, Any]) -> None:
    processed_dir = Path(cfg["paths"]["processed_dir"])
    required = [
        processed_dir / "corpus.parquet",
        processed_dir / "train_queries.parquet",
        processed_dir / "dev_queries.parquet",
        processed_dir / "train_qrels.parquet",
        processed_dir / "dev_qrels.parquet",
        processed_dir / "train_candidates.parquet",
        processed_dir / "dev_candidates.parquet",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Prepared data is missing. Run the data step first. Missing files: " + ", ".join(missing)
        )
