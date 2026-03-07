"""
LLM client with:
  • SQLite-backed response cache  (hash of text + stage + prompt_version)
  • Synchronous OpenAI call wrapped with asyncio.to_thread for concurrency
  • Tenacity retry with exponential back-off on transient errors
  • One automatic format-fix retry; falls back to MANUAL_REVIEW on failure

Design note: the sync OpenAI client is used intentionally.  Wrapping it with
asyncio.to_thread avoids event-loop lifecycle issues that arise with the async
client when asyncio.run() is called more than once in the same process (e.g.
once for evaluation and once for inference).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import sqlite3
from pathlib import Path
from typing import List, Optional

import openai
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

# ─── Response format validators ──────────────────────────────────────────────
# Stage 1: framework bucket mapping (single LLM call per row)
_STAGE1_RE = re.compile(
    r"^BUCKET=(NON_DIGITAL|B1|B2|B3|B4|B5|B6A|B6B|B6C|B6D);\s*EVIDENCE=.+$",
    re.IGNORECASE,
)
# Stage 2 pattern kept for reference but no longer used in the pipeline.
_STAGE2_RE = re.compile(r"^DE_TYPE=(MAIN|PARTIAL);\s*REASON=.+$", re.IGNORECASE)

# Sentinel returned when the LLM repeatedly produces an invalid format.
MANUAL_REVIEW_RESPONSE = "MANUAL_REVIEW|format_error"


# ─── Cache ────────────────────────────────────────────────────────────────────

class LLMCache:
    """SQLite-backed cache stored in <cache_dir>/llm_cache.db."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.db_path = Path(cache_dir) / "llm_cache.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    hash       TEXT PRIMARY KEY,
                    response   TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def get(self, hash_key: str) -> Optional[str]:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT response FROM cache WHERE hash = ?", (hash_key,)
            ).fetchone()
        return row[0] if row else None

    def set(self, hash_key: str, response: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache (hash, response) VALUES (?, ?)",
                (hash_key, response),
            )


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _compute_hash(text: str, stage: str, prompt_version: str) -> str:
    key = f"{text}||{stage}||{prompt_version}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _is_valid(response: str, stage: int) -> bool:
    pattern = _STAGE1_RE if stage == 1 else _STAGE2_RE
    return bool(pattern.match(response.strip()))


# ─── Client ──────────────────────────────────────────────────────────────────

class LLMClient:
    """Async-friendly LLM client (uses sync OpenAI + asyncio.to_thread)."""

    def __init__(self, config, cache: LLMCache) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set.")
        # Synchronous client — thread-safe, no event-loop dependency at init.
        self._client = openai.OpenAI(api_key=api_key, timeout=30.0)
        self.model = os.getenv("MODEL_NAME") or config.MODEL_NAME
        self.concurrency = config.CONCURRENCY
        self.prompt_version = config.PROMPT_VERSION
        self.cache = cache

    # ── Low-level sync call (runs inside a thread pool) ──────────────────────

    def _raw_call_sync(self, messages: List[dict]) -> str:
        """Call the OpenAI API synchronously with tenacity retry.

        Retries on transient network/rate-limit errors with exponential
        back-off.  Re-raises on non-retriable errors.
        """
        @retry(
            retry=retry_if_exception_type(
                (
                    openai.RateLimitError,
                    openai.APITimeoutError,
                    openai.APIConnectionError,
                )
            ),
            wait=wait_exponential(multiplier=1, min=2, max=60),
            stop=stop_after_attempt(5),
            reraise=True,
        )
        def _inner() -> str:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=80,   # one short line is always well below 80 tokens
                temperature=0,
            )
            return resp.choices[0].message.content.strip()

        return _inner()

    # ── High-level async classify ─────────────────────────────────────────────

    async def classify(
        self,
        text: str,
        stage: int,
        prompt_template: str,
    ) -> str:
        """Classify *text* for the given *stage* using *prompt_template*.

        Returns the raw single-line LLM response, or MANUAL_REVIEW_RESPONSE
        when the format is persistently invalid.

        Args:
            text:            authoritative activity text (already truncated).
            stage:           1 (DE vs NON_DE) or 2 (MAIN vs PARTIAL).
            prompt_template: prompt string with a ``{text}`` placeholder.
        """
        hash_key = _compute_hash(text, str(stage), self.prompt_version)

        # ── Cache hit ────────────────────────────────────────────────────────
        cached = self.cache.get(hash_key)
        if cached:
            logger.debug("Cache hit  stage=%d  hash=%s…", stage, hash_key[:10])
            return cached

        user_prompt = prompt_template.format(text=text)
        messages = [{"role": "user", "content": user_prompt}]

        # ── First attempt ────────────────────────────────────────────────────
        try:
            response = await asyncio.to_thread(self._raw_call_sync, messages)
        except Exception as exc:
            logger.error("LLM call failed after retries (stage=%d): %s", stage, exc)
            return MANUAL_REVIEW_RESPONSE

        # ── Format validation + one format-fix retry ─────────────────────────
        if not _is_valid(response, stage):
            logger.warning(
                "Invalid format on first attempt (stage=%d). Retrying with fix…",
                stage,
            )
            fix_messages = [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": response},
                {
                    "role": "user",
                    "content": (
                        "Your response did not match the required format. "
                        "Output EXACTLY ONE LINE and nothing else."
                    ),
                },
            ]
            try:
                response = await asyncio.to_thread(self._raw_call_sync, fix_messages)
            except Exception as exc:
                logger.error("Format-fix retry failed (stage=%d): %s", stage, exc)
                return MANUAL_REVIEW_RESPONSE

            if not _is_valid(response, stage):
                logger.error(
                    "Still invalid after format-fix (stage=%d). Marking MANUAL_REVIEW.",
                    stage,
                )
                return MANUAL_REVIEW_RESPONSE

        # ── Cache successful response ─────────────────────────────────────────
        self.cache.set(hash_key, response)
        return response
