"""
Evaluation utilities: metrics computation and Excel report generation.

evaluate_stage1 — accuracy / precision / recall / F1 + confusion matrix
                  for DE vs NON_DE (derived from OECD bucket binding rules).

evaluate_stage2 — same metrics for MAIN vs PARTIAL, restricted to rows
                  where the TRUE label is DE and a Main/Partial prediction exists.

get_errors_stage1 / get_errors_stage2 — DataFrames of misclassified rows for
manual inspection.

Assumption: main.py normalises raw label columns into:
  de_flag      → 'DE' | 'NON_DE'
  main_partial → 'MAIN' | 'PARTIAL' | 'NON_DE'
before calling these functions.

Prediction columns written by pipeline.py:
  de_flag_pred       → 'DE' | 'NON_DE' | 'MANUAL_REVIEW'
  main_partial_pred  → 'MAIN' | 'PARTIAL' | 'NA' | 'MANUAL_REVIEW'
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .pipeline import (
    COL_DE_FLAG,
    COL_DE_FLAG_PRED,
    COL_MAIN_PARTIAL,
    COL_MAIN_PARTIAL_PRED,
)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _metrics_df(y_true, y_pred, labels: list[str]) -> pd.DataFrame:
    """Return a DataFrame with per-label and weighted-overall P/R/F1."""
    rows = []
    for label in labels:
        rows.append({
            "label":     label,
            "accuracy":  "",
            "precision": precision_score(
                y_true, y_pred, labels=[label], average="binary",
                pos_label=label, zero_division=0,
            ),
            "recall":    recall_score(
                y_true, y_pred, labels=[label], average="binary",
                pos_label=label, zero_division=0,
            ),
            "f1":        f1_score(
                y_true, y_pred, labels=[label], average="binary",
                pos_label=label, zero_division=0,
            ),
        })
    rows.append({
        "label":     "overall (weighted)",
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0,
        ),
        "recall":    recall_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0,
        ),
        "f1":        f1_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0,
        ),
    })
    return pd.DataFrame(rows)


def _confusion_df(y_true, y_pred, labels: list[str]) -> pd.DataFrame:
    """Return the confusion matrix as a labelled DataFrame."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(
        cm,
        index=[f"actual_{l}" for l in labels],
        columns=[f"pred_{l}" for l in labels],
    )


def _combine(metrics: pd.DataFrame, confusion: pd.DataFrame) -> pd.DataFrame:
    """Stack metrics + blank row + confusion matrix into one sheet."""
    if metrics.empty:
        return pd.DataFrame({"note": ["No data available"]})
    blank = pd.DataFrame([{}])
    return pd.concat([metrics, blank, confusion], ignore_index=True)


# ─── Stage 1 (DE vs NON_DE) ──────────────────────────────────────────────────

def evaluate_stage1(test_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute Stage-1 metrics: framework-derived DE vs true DE flag.

    MANUAL_REVIEW predictions are excluded from metrics but appear in errors.
    """
    valid = test_df[test_df[COL_DE_FLAG_PRED].isin(["DE", "NON_DE"])].copy()
    y_true = valid[COL_DE_FLAG].str.upper().str.strip()
    y_pred = valid[COL_DE_FLAG_PRED].str.upper().str.strip()

    labels = ["DE", "NON_DE"]
    return {
        "metrics":   _metrics_df(y_true, y_pred, labels),
        "confusion": _confusion_df(y_true, y_pred, labels),
    }


# ─── Stage 2 (MAIN vs PARTIAL) ───────────────────────────────────────────────

def evaluate_stage2(test_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute Stage-2 metrics: framework-derived Main/Partial vs true label.

    Only rows where:
      • true label is DE
      • true main_partial is MAIN or PARTIAL
      • main_partial_pred is MAIN or PARTIAL
    are included.
    """
    de_df = test_df[
        (test_df[COL_DE_FLAG].str.upper().str.strip() == "DE")
        & (test_df[COL_MAIN_PARTIAL].isin(["MAIN", "PARTIAL"]))
        & (test_df[COL_MAIN_PARTIAL_PRED].isin(["MAIN", "PARTIAL"]))
    ].copy()

    if de_df.empty:
        return {"metrics": pd.DataFrame(), "confusion": pd.DataFrame()}

    y_true = de_df[COL_MAIN_PARTIAL].str.upper().str.strip()
    y_pred = de_df[COL_MAIN_PARTIAL_PRED].str.upper().str.strip()

    labels = ["MAIN", "PARTIAL"]
    return {
        "metrics":   _metrics_df(y_true, y_pred, labels),
        "confusion": _confusion_df(y_true, y_pred, labels),
    }


# ─── Error analysis ──────────────────────────────────────────────────────────

def get_errors_stage1(test_df: pd.DataFrame) -> pd.DataFrame:
    """Return all rows where de_flag_pred ≠ true DE flag (incl. MANUAL_REVIEW)."""
    mask = (
        test_df[COL_DE_FLAG_PRED].str.upper().str.strip()
        != test_df[COL_DE_FLAG].str.upper().str.strip()
    )
    return test_df[mask].reset_index(drop=True)


def get_errors_stage2(test_df: pd.DataFrame) -> pd.DataFrame:
    """Return true-DE rows where main_partial_pred ≠ true Main/Partial label."""
    de_mask = test_df[COL_DE_FLAG].str.upper().str.strip() == "DE"
    error_mask = (
        test_df[COL_MAIN_PARTIAL_PRED].str.upper().str.strip()
        != test_df[COL_MAIN_PARTIAL].str.upper().str.strip()
    )
    return test_df[de_mask & error_mask].reset_index(drop=True)


# ─── Combined report helper ──────────────────────────────────────────────────

def build_eval_sheets(test_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build all four evaluation sheets for writing to evaluation.xlsx."""
    s1 = evaluate_stage1(test_df)
    s2 = evaluate_stage2(test_df)
    return {
        "stage1_metrics": _combine(s1["metrics"], s1["confusion"]),
        "stage2_metrics": _combine(s2["metrics"], s2["confusion"]),
        "errors_stage1":  get_errors_stage1(test_df),
        "errors_stage2":  get_errors_stage2(test_df),
    }
