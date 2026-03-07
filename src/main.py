"""
CLI entry point for the DECAF Digital Economy Classifier.

Modes (all run by default; use --skip_eval / --skip_inference to disable):

  1. Evaluation        – 20 % dev split from BOTH labeled datasets (~903 rows).
                         Use this while iterating the prompt.
                         Saves outputs/evaluation.xlsx

  2. Final validation  – 80 % holdout from BOTH labeled datasets (~3,610 rows).
                         Run ONCE when prompt iteration is complete, before
                         applying to unlabeled data.
                         Saves outputs/final_validation.xlsx
                         Enabled with --final_validation flag.

  3. Inference         – LLM inference on the unlabeled dataset.
                         Saves outputs/predictions_unlabeled.xlsx

Usage
─────
  # Prompt iteration (dev evaluation only):
  python -m src.main --skip_inference

  # Final honest accuracy check:
  python -m src.main --skip_inference --final_validation

  # Apply to unlabeled data:
  python -m src.main --skip_eval

The command must be run from the project root (the directory that contains
config.yaml, prompts/, src/, etc.).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from . import config as cfg
from .eval import build_eval_sheets
from .io import load_excel, save_excel
from .llm_client import LLMCache, LLMClient
from .pipeline import run_pipeline, COL_DE_FLAG, COL_MAIN_PARTIAL
from .preprocess import (
    add_authoritative_text,
    normalize_de_flag,
    normalize_main_partial,
)

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ─── Dataset-specific column maps ────────────────────────────────────────────
_ENTITIES_LABEL_COLS = ("DE Flag Manual", "Main/Partial DE")
_ISIC_LABEL_COLS     = ("DE or NO",       "Main or Partial")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _standardise_labels(df: pd.DataFrame, de_col: str, mp_col: str) -> pd.DataFrame:
    df = df.copy()
    df[COL_DE_FLAG]      = df[de_col].apply(normalize_de_flag)
    df[COL_MAIN_PARTIAL] = df[mp_col].apply(normalize_main_partial)
    return df


def _load_entities(path: str) -> pd.DataFrame:
    df = load_excel(path)
    _check_required_cols(df, list(_ENTITIES_LABEL_COLS), path)
    return _standardise_labels(df, *_ENTITIES_LABEL_COLS)


def _load_isic(path: str) -> pd.DataFrame:
    df = load_excel(path)
    _check_required_cols(df, list(_ISIC_LABEL_COLS), path)
    return _standardise_labels(df, *_ISIC_LABEL_COLS)


def _load_unlabeled(path: str) -> pd.DataFrame:
    return load_excel(path)


def _check_required_cols(df: pd.DataFrame, cols: list[str], path: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing in {path}: {missing}")


def _prepare(df: pd.DataFrame, max_chars: int) -> pd.DataFrame:
    """Add row_id and text_used columns; drop rows with empty text."""
    df = df.copy()
    df.insert(0, "row_id", range(len(df)))
    df = add_authoritative_text(df, max_chars)
    before = len(df)
    df = df[df["text_used"].str.strip() != ""].reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d rows with no authoritative text.", dropped)
    return df


def _load_combined(
    labeled_entities_path: str,
    labeled_isic_path: str,
) -> pd.DataFrame:
    """Load, prepare, and combine both labeled datasets into one DataFrame."""
    df_ent  = _load_entities(labeled_entities_path)
    df_isic = _load_isic(labeled_isic_path)
    df_ent  = _prepare(df_ent,  cfg.MAX_CHARS)
    df_isic = _prepare(df_isic, cfg.MAX_CHARS)
    df = pd.concat([df_ent, df_isic], ignore_index=True)

    valid_flags = {"DE", "NON_DE"}
    bad = ~df[COL_DE_FLAG].isin(valid_flags)
    if bad.any():
        logger.warning(
            "Dropping %d rows with unrecognised DE-flag values: %s",
            bad.sum(), df.loc[bad, COL_DE_FLAG].unique().tolist(),
        )
        df = df[~bad].reset_index(drop=True)

    logger.info(
        "Combined labeled dataset: %d rows  (DE=%d  NON_DE=%d)",
        len(df),
        (df[COL_DE_FLAG] == "DE").sum(),
        (df[COL_DE_FLAG] == "NON_DE").sum(),
    )
    return df


def _run_and_save(df: pd.DataFrame, client: LLMClient, output_path: Path) -> None:
    """Run pipeline on *df*, build eval sheets, and save to *output_path*."""
    predictions = run_pipeline(df, client)
    sheets = build_eval_sheets(predictions)
    sheets["all_predictions"] = predictions
    save_excel(sheets, output_path)
    logger.info("Saved → %s", output_path)


# ─── Evaluation (dev — 20 % split) ───────────────────────────────────────────

def run_evaluation(
    labeled_entities_path: str,
    labeled_isic_path: str,
    outdir: str,
    client: LLMClient,
) -> None:
    """Evaluate on the 20 % dev split from both labeled datasets.

    This is the set used while iterating the prompt.  The same 20 % rows are
    selected every run (fixed random_seed) so prompt versions are comparable.
    """
    logger.info("=== DEV EVALUATION (20 %% split) ===")
    df = _load_combined(labeled_entities_path, labeled_isic_path)

    _, dev_df = train_test_split(
        df,
        test_size=1.0 - cfg.TRAIN_TEST_SPLIT_RATIO,
        stratify=df[COL_DE_FLAG],
        random_state=cfg.RANDOM_SEED,
    )
    dev_df = dev_df.reset_index(drop=True)
    logger.info("Dev split: %d rows", len(dev_df))

    _run_and_save(dev_df, client, Path(outdir) / "evaluation.xlsx")


# ─── Final validation (holdout — 80 % split) ─────────────────────────────────

def run_final_validation(
    labeled_entities_path: str,
    labeled_isic_path: str,
    outdir: str,
    client: LLMClient,
) -> None:
    """Evaluate on the 80 % holdout — rows never used during prompt iteration.

    Run this ONCE when you are satisfied with the prompt, before applying to
    unlabeled data.  If accuracy here is within ~2 pp of the dev accuracy, the
    prompt generalises well and is ready for production.
    """
    logger.info("=== FINAL VALIDATION (80 %% holdout) ===")
    df = _load_combined(labeled_entities_path, labeled_isic_path)

    holdout_df, _ = train_test_split(
        df,
        test_size=1.0 - cfg.TRAIN_TEST_SPLIT_RATIO,
        stratify=df[COL_DE_FLAG],
        random_state=cfg.RANDOM_SEED,
    )
    holdout_df = holdout_df.reset_index(drop=True)
    logger.info("Holdout split: %d rows", len(holdout_df))

    _run_and_save(holdout_df, client, Path(outdir) / "final_validation.xlsx")


# ─── Inference ───────────────────────────────────────────────────────────────

def run_inference(
    unlabeled_path: str,
    outdir: str,
    client: LLMClient,
    sample: int | None = None,
) -> None:
    """Run inference on the unlabeled dataset and save predictions.xlsx."""
    logger.info("Loading unlabeled dataset…")
    df_raw = _load_unlabeled(unlabeled_path)
    if sample is not None:
        df_raw = df_raw.sample(n=min(sample, len(df_raw)), random_state=cfg.RANDOM_SEED).reset_index(drop=True)
        logger.info("Sampled %d rows from unlabeled dataset.", len(df_raw))
    df     = _prepare(df_raw, cfg.MAX_CHARS)

    logger.info("Running pipeline on %d rows…", len(df))
    predictions = run_pipeline(df, client)

    name_cols = [
        c for c in [
            "اسم النشاط عربي", "اسم النشاط انجليزي",
            "Non-ISIC Code", "Non-ISIC Desc En.", "Non-ISIC Desc Ar.",
            "ED Name En.", "ED Name Ar.",
        ]
        if c in predictions.columns
    ]
    output_cols = (
        ["row_id"]
        + name_cols
        + [
            "text_used", "oecd_bucket", "evidence",
            "Q1", "Q2", "Q3", "Q4", "Q5", "Q6",
            "q_sum", "de_flag_pred", "main_partial_pred",
        ]
    )
    out_df = predictions[[c for c in output_cols if c in predictions.columns]]

    pred_path = Path(outdir) / "predictions_unlabeled.xlsx"
    save_excel({"predictions": out_df}, pred_path)
    logger.info("Predictions saved → %s", pred_path)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DECAF – Digital Economy Activity Classifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--labeled_entities", default=cfg.PATHS["labeled_entities"])
    p.add_argument("--labeled_isic",     default=cfg.PATHS["labeled_isic"])
    p.add_argument("--unlabeled",        default=cfg.PATHS["unlabeled"])
    p.add_argument("--outdir",           default=cfg.PATHS["output_dir"])
    p.add_argument(
        "--skip_eval", action="store_true",
        help="Skip dev evaluation (20 %% split)",
    )
    p.add_argument(
        "--skip_inference", action="store_true",
        help="Skip inference on unlabeled data",
    )
    p.add_argument(
        "--final_validation", action="store_true",
        help="Run final validation on the 80 %% holdout (run once before production)",
    )
    p.add_argument(
        "--sample", type=int, default=None,
        help="Run inference on a random sample of N rows from the unlabeled dataset",
    )
    return p.parse_args()


def main() -> None:
    load_dotenv()
    args = _parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    cache  = LLMCache(cfg.PATHS["cache_dir"])
    client = LLMClient(cfg, cache)

    if not args.skip_eval:
        run_evaluation(
            args.labeled_entities,
            args.labeled_isic,
            args.outdir,
            client,
        )

    if args.final_validation:
        run_final_validation(
            args.labeled_entities,
            args.labeled_isic,
            args.outdir,
            client,
        )

    if not args.skip_inference:
        run_inference(args.unlabeled, args.outdir, client, sample=args.sample)

    logger.info("All done.")


if __name__ == "__main__":
    main()
