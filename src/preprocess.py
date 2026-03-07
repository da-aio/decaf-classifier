"""
Text pre-processing: authoritative text extraction, truncation, and label
normalization.

Authoritative-text priority (highest → lowest):
  1. English description
  2. Arabic  description
  3. English activity name
  4. Arabic  activity name

Columns are detected automatically from the DataFrame using naming patterns,
so no hardcoded aliases are needed. Entity name columns (e.g. "ED Name En.")
are excluded — only activity descriptions and activity names are used.

Detection rules
───────────────
EN_DESC : col (lowercased) contains "desc" and not "ar"
          OR col is exactly "description"
          OR col contains Arabic "الشرح" + "انجليز"

AR_DESC : col (lowercased) contains "desc" and "ar"
          OR col contains Arabic "الشرح" + "عرب"

EN_NAME : col is exactly "name"
          OR col contains Arabic "اسم" + "نشاط" + "انجليز"

AR_NAME : col contains Arabic "اسم" + "نشاط" + "عرب"
"""

from __future__ import annotations

import pandas as pd

# Cell values that should be treated as missing.
_PLACEHOLDERS: set[str] = {"", ".", "-", "nan", "n/a", "na", "none", " ", "–", "—"}


def _classify_column(col: str) -> str | None:
    """Return the priority slot for *col*, or None if it should be ignored.

    Slots: 'EN_DESC' > 'AR_DESC' > 'EN_NAME' > 'AR_NAME'
    """
    cl = col.lower().strip()

    # English description
    if cl == "description":
        return "EN_DESC"
    if "الشرح" in col and "انجليز" in col:
        return "EN_DESC"
    if "desc" in cl and "ar" not in cl:
        return "EN_DESC"

    # Arabic description
    if "الشرح" in col and "عرب" in col:
        return "AR_DESC"
    if "desc" in cl and "ar" in cl:
        return "AR_DESC"

    # English activity name (standalone "name" or Arabic-labelled activity name)
    if cl == "name":
        return "EN_NAME"
    if "اسم" in col and "نشاط" in col and "انجليز" in col:
        return "EN_NAME"

    # Arabic activity name
    if "اسم" in col and "نشاط" in col and "عرب" in col:
        return "AR_NAME"

    return None  # entity names, codes, and other non-text columns are ignored


def _build_priority_groups(columns) -> list[list[str]]:
    """Classify *columns* into ordered priority groups for text extraction."""
    slots: dict[str, list[str]] = {"EN_DESC": [], "AR_DESC": [], "EN_NAME": [], "AR_NAME": []}
    for col in columns:
        slot = _classify_column(col)
        if slot:
            slots[slot].append(col)
    return [slots["EN_DESC"], slots["AR_DESC"], slots["EN_NAME"], slots["AR_NAME"]]


def _clean(val) -> str:
    """Stringify and strip a cell value; return '' if it is a placeholder."""
    s = str(val).strip()
    if s.lower() in _PLACEHOLDERS:
        return ""
    return s


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate *text* to *max_chars* characters; append '…' when truncated."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"


def add_authoritative_text(df: pd.DataFrame, max_chars: int) -> pd.DataFrame:
    """Append a *text_used* column to *df* (does not modify the original).

    Detects the relevant columns automatically from the DataFrame's columns,
    then picks the best non-empty value per row using the priority order:
    EN_DESC → AR_DESC → EN_NAME → AR_NAME.
    """
    df = df.copy()
    priority_groups = _build_priority_groups(df.columns)

    def _best_text(row: pd.Series) -> str:
        for group in priority_groups:
            for col in group:
                text = _clean(row[col])
                if text:
                    return truncate_text(text, max_chars)
        return ""

    df["text_used"] = df.apply(_best_text, axis=1)
    return df


# ─── Label normalisation ──────────────────────────────────────────────────────

def normalize_de_flag(val) -> str:
    """Map raw DE-flag values to canonical 'DE' or 'NON_DE'.

    Handles integer codes (0/1) and string variants found in both datasets.
    Returns 'UNKNOWN' for unrecognised values (flagged during loading).
    """
    s = str(val).strip().upper()
    if s in ("1", "DE"):
        return "DE"
    if s in ("0", "NON-DE", "NON_DE", "NON DE", "NOT DE", "NO"):
        return "NON_DE"
    return "UNKNOWN"


def normalize_main_partial(val) -> str:
    """Map raw Main/Partial values to canonical 'MAIN', 'PARTIAL', or 'NON_DE'.

    'NON_DE' is assigned to rows labelled as 'Not DE' (these are non-DE items;
    they should not appear in Stage-2 evaluation, but we keep them for safety).
    """
    s = str(val).strip().upper()
    # 'NOT DE' / 'NON_DE' sentinel for non-DE rows
    if "NOT DE" in s or s in ("0", "NON-DE", "NON_DE", "NON DE"):
        return "NON_DE"
    # Order matters: check PARTIAL before MAIN so 'PARTIAL DE' works correctly
    if "PARTIAL" in s:
        return "PARTIAL"
    if "MAIN" in s:
        return "MAIN"
    return "UNKNOWN"
