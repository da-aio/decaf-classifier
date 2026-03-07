"""
Configuration loader.

Reads config.yaml from the project root (one level above this file's directory).
Scalar values are exposed as module-level constants for easy import.
All values can be overridden: model_name via MODEL_NAME env var, paths via CLI args.
"""

import os
from pathlib import Path

import yaml

_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"

with open(_CONFIG_PATH, "r", encoding="utf-8") as _f:
    _cfg = yaml.safe_load(_f)

# ─── Scalar settings ──────────────────────────────────────────────────────────
MAX_CHARS: int = int(_cfg.get("max_chars", 1000))
TRAIN_TEST_SPLIT_RATIO: float = float(_cfg.get("train_test_split_ratio", 0.8))
# MODEL_NAME can be overridden at runtime via the MODEL_NAME environment variable.
MODEL_NAME: str = os.getenv("MODEL_NAME") or str(_cfg.get("model_name", "gpt-4o-mini"))
CONCURRENCY: int = int(_cfg.get("concurrency", 5))
BATCH_SIZE: int = int(_cfg.get("batch_size", 50))
PROMPT_VERSION: str = str(_cfg.get("prompt_version", "v1"))
RANDOM_SEED: int = int(_cfg.get("random_seed", 42))

# ─── File paths (overridable via CLI arguments in main.py) ───────────────────
PATHS: dict = {
    "labeled_entities": str(_cfg["paths"]["labeled_entities"]),
    "labeled_isic":     str(_cfg["paths"]["labeled_isic"]),
    "unlabeled":        str(_cfg["paths"]["unlabeled"]),
    "output_dir":       str(_cfg["paths"]["output_dir"]),
    "cache_dir":        str(_cfg["paths"]["cache_dir"]),
}
