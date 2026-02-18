from __future__ import annotations

import argparse
import json
from pathlib import Path

from qpact.config import load_config
from qpact.pipeline import run_all, run_data, run_eval, run_report, run_train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Q-PACT research pipeline")
    parser.add_argument("command", choices=["data", "train", "eval", "report", "all"])
    parser.add_argument("--config", default="configs/smoke.yaml", help="Path to YAML config")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    cfg = load_config(Path(args.config))

    if args.command == "data":
        result = run_data(cfg)
    elif args.command == "train":
        result = run_train(cfg)
    elif args.command == "eval":
        result = run_eval(cfg)
    elif args.command == "report":
        result = {"report": str(run_report(cfg))}
    elif args.command == "all":
        result = run_all(cfg)
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
