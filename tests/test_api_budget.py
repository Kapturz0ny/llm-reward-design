import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest

from llm_reward.api_budget import ApiBudget, BudgetExceeded


MINI = "gpt-5.4-mini"
LUNA = "gpt-6-luna"


def test_reservations_survive_restart_and_settle_once(tmp_path: Path) -> None:
    budget = ApiBudget(tmp_path, 0.00525)
    first = budget.reserve("a", MINI, 1000, 1000)
    resumed = ApiBudget(tmp_path, 0.00525)
    assert resumed.total_usd() == 0.00525
    with pytest.raises(BudgetExceeded):
        resumed.reserve("b", MINI, 1, 1)
    assert resumed.settle(first, 700, 200, 400) == 0.001155
    with pytest.raises(ValueError):
        budget.settle(first, 1, 0)
    second = budget.reserve("b", "gpt-5.4-mini-2026-03-17", 60, 900)
    assert resumed.total_usd() == 0.00525
    assert budget.settle(second, 60, 0) == 0.000045
    assert resumed.total_usd() == 0.0012


def test_luna_prices_cache_reads_and_writes_separately(tmp_path: Path) -> None:
    budget = ApiBudget(tmp_path, 0.000375)
    with pytest.raises(BudgetExceeded):
        budget.reserve("a", LUNA, 1001, 500)
    request = budget.reserve("a", LUNA, 1000, 500)
    assert budget.total_usd() == 0.000375
    assert budget.settle(request, 1000, 200, 500, 200) == 0.00016
    with closing(sqlite3.connect(tmp_path / "api_usage.sqlite3")) as db:
        row = db.execute(
            "SELECT label, model, prompt_tokens, completion_tokens, cached_tokens, "
            "cache_write_tokens, reserved_nusd, cost_nusd FROM requests"
        ).fetchone()
    assert row == ("a", LUNA, 1000, 200, 500, 200, 375000, 160000)


@pytest.mark.parametrize("usage", [(0, 1), (50, -1), (50, 1, 30, 21), (50, 1, 0, -1), (272_001, 10)])
def test_failure_does_not_release_reservation(tmp_path: Path, usage: tuple[int, ...]) -> None:
    budget = ApiBudget(tmp_path, 1)
    request = budget.reserve("a", LUNA, 272_000, 1000)
    with pytest.raises(ValueError):
        budget.settle(request, *usage)
    assert budget.total_usd() == 0.0345


def test_billed_overrun_remains_recorded(tmp_path: Path) -> None:
    budget = ApiBudget(tmp_path, 0.00525)
    request = budget.reserve("a", MINI, 1000, 1000)
    with pytest.raises(BudgetExceeded):
        budget.settle(request, 1100, 1000)
    assert budget.total_usd() == 0.005325
    with pytest.raises(BudgetExceeded):
        budget.reserve("b", MINI, 1, 1)


@pytest.mark.parametrize("limit", [True, -1, 0, float("inf"), float("nan")])
def test_rejects_bad_limits(tmp_path: Path, limit: float) -> None:
    with pytest.raises(ValueError):
        ApiBudget(tmp_path, limit)


@pytest.mark.parametrize("model, prompt, completion", [
    ("unknown", 1, 1), (LUNA, 272_001, 1), (MINI, 1, 0), (MINI, True, 1),
])
def test_rejects_unknown_models_and_invalid_bounds(
    tmp_path: Path, model: str, prompt: int, completion: int,
) -> None:
    budget = ApiBudget(tmp_path, 1)
    with pytest.raises(ValueError):
        budget.reserve("a", model, prompt, completion)
    assert budget.total_usd() == 0


def test_parallel_generators_share_one_limit(tmp_path: Path) -> None:
    start = Barrier(4, timeout=5)

    def reserve(i: int) -> bool:
        budget = ApiBudget(tmp_path, 0.00525)
        start.wait()
        try:
            budget.reserve(str(i), MINI, 1000, 1000)
        except BudgetExceeded:
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(reserve, range(4))) == 1
