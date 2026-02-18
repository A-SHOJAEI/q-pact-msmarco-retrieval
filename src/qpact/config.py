from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when configuration is invalid."""


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ConfigError("Top-level config must be a mapping")
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: dict[str, Any]) -> None:
    required_sections = ["project", "paths", "data", "model", "training", "evaluation", "experiments"]
    missing = [section for section in required_sections if section not in cfg]
    if missing:
        raise ConfigError(f"Missing required config sections: {missing}")

    if not isinstance(cfg.get("experiments"), list) or not cfg["experiments"]:
        raise ConfigError("Config must include at least one experiment entry")

    for experiment in cfg["experiments"]:
        for field in ("name", "kind", "family", "description"):
            if field not in experiment:
                raise ConfigError(f"Experiment missing required field '{field}': {experiment}")


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    paths = cfg["paths"]
    if key not in paths:
        raise ConfigError(f"paths.{key} is missing from config")
    return Path(paths[key])
