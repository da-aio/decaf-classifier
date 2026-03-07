"""
OECD Digital Economy Framework Pipeline.

Single LLM call per row assigns the OECD bucket + verbatim evidence.
All subsequent logic (Q1–Q6, DE flag, Main/Partial) is derived deterministically
in Python using the official framework binding rules — no second LLM call.

Bucket → Q-flag binding rules (from OECD methodology):
  B1                → Q1=1
  B2, B3, B4        → Q2=1
  B5                → Q2=1, Q5=1, Q6=1
  B6C               → Q3=1, Q4=1
  B6A, B6B, B6D     → Q4=1
  NON_DIGITAL       → all Q=0

DE decision:  Q_SUM = Q1+Q2+Q3+Q4+Q5+Q6 ≥ 1 → DE,  else NON_DE
Main/Partial: B1–B5 → MAIN,  B6* → PARTIAL
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Dict, Tuple

import pandas as pd

from .llm_client import LLMClient, MANUAL_REVIEW_RESPONSE
from .prompts import load_prompt

logger = logging.getLogger(__name__)

# ─── Canonical truth-column names (written by main.py after normalisation) ───
COL_DE_FLAG      = "de_flag"       # truth: "DE" | "NON_DE"
COL_MAIN_PARTIAL = "main_partial"  # truth: "MAIN" | "PARTIAL" | "NON_DE"

# ─── Prediction output column names ───────────────────────────────────────────
COL_BUCKET          = "oecd_bucket"
COL_EVIDENCE        = "evidence"
COL_DE_FLAG_PRED    = "de_flag_pred"
COL_MAIN_PARTIAL_PRED = "main_partial_pred"

# ─── Framework binding rules ──────────────────────────────────────────────────
#   Keys are uppercase bucket codes.  Values are Q1–Q6 dicts (1 = YES, 0 = NO).
_BUCKET_Q: Dict[str, Dict[str, int]] = {
    "B1":          dict(Q1=1, Q2=0, Q3=0, Q4=0, Q5=0, Q6=0),
    "B2":          dict(Q1=0, Q2=1, Q3=0, Q4=0, Q5=0, Q6=0),
    "B3":          dict(Q1=0, Q2=1, Q3=0, Q4=0, Q5=0, Q6=0),
    "B4":          dict(Q1=0, Q2=1, Q3=0, Q4=0, Q5=0, Q6=0),
    "B5":          dict(Q1=0, Q2=1, Q3=0, Q4=0, Q5=1, Q6=1),
    "B6A":         dict(Q1=0, Q2=0, Q3=0, Q4=1, Q5=0, Q6=0),
    "B6B":         dict(Q1=0, Q2=0, Q3=0, Q4=1, Q5=0, Q6=0),
    "B6C":         dict(Q1=0, Q2=0, Q3=1, Q4=1, Q5=0, Q6=0),
    "B6D":         dict(Q1=0, Q2=0, Q3=0, Q4=1, Q5=0, Q6=0),
    "NON_DIGITAL": dict(Q1=0, Q2=0, Q3=0, Q4=0, Q5=0, Q6=0),
}

# MAIN buckets (primary digital purpose); PARTIAL buckets (digitally enabled)
_MAIN_BUCKETS    = frozenset({"B1", "B2", "B3", "B4", "B5"})
_PARTIAL_BUCKETS = frozenset({"B6A", "B6B", "B6C", "B6D"})
_DE_BUCKETS      = _MAIN_BUCKETS | _PARTIAL_BUCKETS

# Valid bucket codes for output validation (uppercase)
_VALID_BUCKETS = frozenset(_BUCKET_Q.keys())

# Regex for parsing LLM response
_BUCKET_RE = re.compile(
    r"^BUCKET=(NON_DIGITAL|B1|B2|B3|B4|B5|B6A|B6B|B6C|B6D);\s*EVIDENCE=(.+)$",
    re.IGNORECASE,
)


# ─── Response parser ──────────────────────────────────────────────────────────

def _parse_bucket_response(response: str) -> Tuple[str, str]:
    """Parse LLM response into (bucket_code, evidence).

    Returns ('MANUAL_REVIEW', 'format_error') on parse failure.
    """
    if response == MANUAL_REVIEW_RESPONSE:
        return "MANUAL_REVIEW", "format_error"
    m = _BUCKET_RE.match(response.strip())
    if m:
        return m.group(1).upper(), m.group(2).strip()
    return "MANUAL_REVIEW", "format_error"


# ─── Deterministic framework logic ────────────────────────────────────────────

def _apply_binding_rules(bucket: str) -> Dict[str, int]:
    """Return Q1–Q6 dict for *bucket* using the official binding rules."""
    return dict(_BUCKET_Q.get(bucket, _BUCKET_Q["NON_DIGITAL"]))


def _derive_de_flag(q: Dict[str, int]) -> str:
    """DE if Q_SUM ≥ 1, else NON_DE."""
    return "DE" if sum(q.values()) >= 1 else "NON_DE"


def _derive_main_partial(bucket: str, de_flag: str) -> str:
    """MAIN (B1–B5), PARTIAL (B6*), or NA (NON_DE or MANUAL_REVIEW)."""
    if de_flag != "DE":
        return "NA"
    if bucket in _MAIN_BUCKETS:
        return "MAIN"
    if bucket in _PARTIAL_BUCKETS:
        return "PARTIAL"
    return "NA"  # MANUAL_REVIEW bucket


# ─── Async pipeline core ──────────────────────────────────────────────────────

async def _run_async(
    df: pd.DataFrame,
    client: LLMClient,
    bucket_template: str,
) -> pd.DataFrame:
    """Async implementation.  Do not call directly — use run_pipeline()."""
    semaphore = asyncio.Semaphore(client.concurrency)

    async def classify_one(text: str) -> str:
        async with semaphore:
            # stage=1 for all calls (single-stage framework)
            return await client.classify(text, 1, bucket_template)

    texts = df["text_used"].tolist()
    logger.info("Framework bucket mapping: %d rows…", len(texts))
    responses = await asyncio.gather(*[classify_one(t) for t in texts])

    # ── Parse LLM responses ───────────────────────────────────────────────────
    buckets, evidences = [], []
    for r in responses:
        bucket, evidence = _parse_bucket_response(r)
        buckets.append(bucket)
        evidences.append(evidence)

    df = df.copy()
    df[COL_BUCKET]   = buckets
    df[COL_EVIDENCE] = evidences

    # ── Deterministic binding rules ───────────────────────────────────────────
    q1s, q2s, q3s, q4s, q5s, q6s = [], [], [], [], [], []
    q_sums, de_flags, mp_flags = [], [], []

    for bucket in buckets:
        if bucket == "MANUAL_REVIEW":
            q1s.append(""); q2s.append(""); q3s.append("")
            q4s.append(""); q5s.append(""); q6s.append("")
            q_sums.append("")
            de_flags.append("MANUAL_REVIEW")
            mp_flags.append("MANUAL_REVIEW")
        else:
            q = _apply_binding_rules(bucket)
            q1s.append(q["Q1"]); q2s.append(q["Q2"]); q3s.append(q["Q3"])
            q4s.append(q["Q4"]); q5s.append(q["Q5"]); q6s.append(q["Q6"])
            q_sum = sum(q.values())
            q_sums.append(q_sum)
            de = _derive_de_flag(q)
            de_flags.append(de)
            mp_flags.append(_derive_main_partial(bucket, de))

    df["Q1"] = q1s;  df["Q2"] = q2s;  df["Q3"] = q3s
    df["Q4"] = q4s;  df["Q5"] = q5s;  df["Q6"] = q6s
    df["q_sum"]             = q_sums
    df[COL_DE_FLAG_PRED]    = de_flags
    df[COL_MAIN_PARTIAL_PRED] = mp_flags

    return df


# ─── Public entry point ───────────────────────────────────────────────────────

def run_pipeline(df: pd.DataFrame, client: LLMClient) -> pd.DataFrame:
    """Run the framework pipeline on *df*.

    Expects a 'text_used' column (added by preprocess.add_authoritative_text).

    Returns a new DataFrame with columns added:
        oecd_bucket, evidence, Q1–Q6, q_sum, de_flag_pred, main_partial_pred
    """
    bucket_template = load_prompt("framework_bucket_mapping")
    return asyncio.run(_run_async(df, client, bucket_template))
