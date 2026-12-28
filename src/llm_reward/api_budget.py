"""Persistent, per-experiment budget for standard OpenAI text calls."""

import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path


# Integer nano-USD per token for input, cache read, cache write and output.
_RATES = {
    "gpt-5.4-mini": (750, 75, 750, 4500),
    "gpt-5.4-mini-2026-03-17": (750, 75, 750, 4500),
    "gpt-6-luna": (100, 10, 125, 500),
}
SUPPORTED_MODELS = frozenset(_RATES)
_NUSD_PER_USD = 1_000_000_000


class BudgetExceeded(RuntimeError):
    """The experiment cannot cover this call or its reservation was too small."""


def _cost_nusd(model: str, prompt: int, completion: int, cached: int, written: int) -> int:
    if any(type(n) is not int for n in (prompt, completion, cached, written)):
        raise ValueError("Token counts must be integers.")
    if prompt <= 0 or min(completion, cached, written) < 0 or cached + written > prompt:
        raise ValueError("Invalid prompt, completion or cached token count.")
    if model == "gpt-6-luna" and prompt > 272_000:
        raise ValueError("Luna input exceeds the standard price range of 272000 tokens.")
    base, read, write, output = _RATES[model]
    return (prompt - cached - written) * base + cached * read + written * write + completion * output


def _total_nusd(db: sqlite3.Connection) -> int:
    return db.execute(
        "SELECT COALESCE(SUM(COALESCE(cost_nusd, reserved_nusd)), 0) FROM requests"
    ).fetchone()[0]


class ApiBudget:
    def __init__(self, root: Path, limit_usd: float) -> None:
        if type(limit_usd) not in (int, float) or not 0 < limit_usd < float("inf"):
            raise ValueError("Budget limit must be a positive finite USD amount.")
        self._limit = int(Decimal(str(limit_usd)) * _NUSD_PER_USD)
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "api_usage.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY,
                    label TEXT NOT NULL, model TEXT NOT NULL,
                    input_bound INTEGER NOT NULL, max_output INTEGER NOT NULL,
                    reserved_nusd INTEGER NOT NULL,
                    prompt_tokens INTEGER, completion_tokens INTEGER, cached_tokens INTEGER,
                    cache_write_tokens INTEGER, cost_nusd INTEGER
                )
            """)

    def reserve(self, label: str, model: str, input_bound: int, max_output: int) -> int:
        if not isinstance(model, str) or model not in SUPPORTED_MODELS:
            raise ValueError("No API price configured for this model.")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("A request label is required.")
        # A full cache write is the most expensive input for both model families.
        reserved = _cost_nusd(model, input_bound, max_output, 0, input_bound)
        if max_output == 0:
            raise ValueError("Maximum output must be positive.")
        with closing(sqlite3.connect(self.path)) as db, db:
            # Lock before reading, so two generators cannot reserve the same balance.
            db.execute("BEGIN IMMEDIATE")
            spent = _total_nusd(db)
            if spent + reserved > self._limit:
                raise BudgetExceeded(
                    f"API budget exceeded. Spent or reserved ${spent / _NUSD_PER_USD:.9f}, "
                    f"requested ${reserved / _NUSD_PER_USD:.9f}, limit ${self._limit / _NUSD_PER_USD:.9f}."
                )
            cursor = db.execute(
                "INSERT INTO requests (label, model, input_bound, max_output, reserved_nusd) "
                "VALUES (?, ?, ?, ?, ?)",
                (label, model, input_bound, max_output, reserved),
            )
            assert cursor.lastrowid is not None
            return cursor.lastrowid

    def settle(
        self, request_id: int, prompt_tokens: int, completion_tokens: int,
        cached_tokens: int = 0, cache_write_tokens: int = 0,
    ) -> float:
        if type(request_id) is not int or request_id < 1:
            raise ValueError("Invalid request ID.")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT model, reserved_nusd FROM requests WHERE id=? AND cost_nusd IS NULL",
                (request_id,),
            ).fetchone()
            if row is None:
                raise ValueError("Unknown or already settled request.")
            model, reserved = row
            actual = _cost_nusd(model, prompt_tokens, completion_tokens, cached_tokens, cache_write_tokens)
            db.execute(
                "UPDATE requests SET prompt_tokens=?, completion_tokens=?, cached_tokens=?, "
                "cache_write_tokens=?, cost_nusd=? WHERE id=?",
                (prompt_tokens, completion_tokens, cached_tokens, cache_write_tokens, actual, request_id),
            )
        # A billed overrun must remain recorded even when the caller stops.
        if actual > reserved:
            raise BudgetExceeded("Reported API cost exceeded the reservation. Check token bounds.")
        return actual / _NUSD_PER_USD

    def total_usd(self) -> float:
        """Sum settled costs and the full reservations for attempts without usage data."""
        with closing(sqlite3.connect(self.path)) as db:
            return _total_nusd(db) / _NUSD_PER_USD
