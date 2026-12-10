import asyncio

import pytest
from langgraph.store.memory import InMemoryStore

from csa.config import Settings, load_settings
from csa.memory.store import NS
from csa.runtime.budget import BudgetExceeded, CallBudget

ORG = "default"


def budget_with(default_yaml, full_env, **overrides: str) -> CallBudget:  # type: ignore[no-untyped-def]
    env = {f"CSA__RESILIENCE__{k.upper()}": v for k, v in overrides.items()}
    return CallBudget(load_settings(default_yaml, {**full_env, **env}))


async def test_call_ceiling_raises_past_the_limit(default_yaml, full_env) -> None:  # type: ignore[no-untyped-def]
    store, b = InMemoryStore(), budget_with(default_yaml, full_env, run_model_call_ceiling="3")
    for _ in range(3):
        await b.charge(store, ORG, "t", 1, "lead", 0.0)
    with pytest.raises(BudgetExceeded, match="ceiling"):
        await b.charge(store, ORG, "t", 1, "lead", 0.0)


async def test_spend_limit_raises_past_the_limit(default_yaml, full_env) -> None:  # type: ignore[no-untyped-def]
    store, b = InMemoryStore(), budget_with(default_yaml, full_env, run_spend_limit_usd="1.0")
    await b.charge(store, ORG, "t", 1, "lead", 1.0)
    with pytest.raises(BudgetExceeded, match="spend"):
        await b.charge(store, ORG, "t", 1, "lead", 0.01)


async def test_threads_and_run_seqs_are_isolated(s: Settings) -> None:
    store, b = InMemoryStore(), CallBudget(s)
    await b.charge(store, ORG, "t1", 1, "lead", 0.5)
    await b.charge(store, ORG, "t2", 1, "lead", 0.25)
    await b.charge(store, ORG, "t1", 2, "lead", 0.125)
    assert (await b.summary(store, ORG, "t1", 1))["usd"] == 0.5
    assert (await b.summary(store, ORG, "t2", 1))["usd"] == 0.25
    assert (await b.summary(store, ORG, "t1", 2))["calls"] == 1
    assert (await b.summary(store, ORG, "t3", 1))["calls"] == 0


async def test_totals_survive_a_new_instance_on_the_same_store(default_yaml, full_env) -> None:  # type: ignore[no-untyped-def]
    store = InMemoryStore()
    await budget_with(default_yaml, full_env).charge(store, ORG, "t", 1, "lead", 0.0, calls=2)
    resumed = budget_with(default_yaml, full_env, run_model_call_ceiling="3")
    await resumed.charge(store, ORG, "t", 1, "lead", 0.0)
    with pytest.raises(BudgetExceeded):
        await resumed.charge(store, ORG, "t", 1, "lead", 0.0)


async def test_concurrent_charges_lose_nothing(s: Settings) -> None:
    store, b = InMemoryStore(), CallBudget(s)
    await asyncio.gather(*(b.charge(store, ORG, "t", 1, f"r{i % 2}", 0.5) for i in range(20)))
    got = await b.summary(store, ORG, "t", 1)
    assert got["calls"] == 20 and got["usd"] == 10.0
    assert got["by_role"]["r0"]["calls"] == 10


async def test_summary_sums_more_than_one_page_of_records(default_yaml, full_env) -> None:  # type: ignore[no-untyped-def]
    store, b = InMemoryStore(), budget_with(default_yaml, full_env, run_model_call_ceiling="5000")
    for i in range(1203):
        await store.aput(NS.budget(ORG, "t", 1), f"k{i}", {"role": "lead", "usd": 1.0, "calls": 1})
    got = await b.summary(store, ORG, "t", 1)
    assert got["calls"] == 1203 and got["usd"] == 1203.0
    await b.charge(store, ORG, "t", 1, "lead", 1.0)  # cache warm-up also reads every page
    assert (await b.summary(store, ORG, "t", 1))["calls"] == 1204
