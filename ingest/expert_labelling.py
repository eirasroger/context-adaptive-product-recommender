"""Expert labelling scenarios for facades and partitions: targeted shortlists, each with deliberate gaps and one expert."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Callable

from core.registry import Registry
from eval.metrics import SHORTLIST_ACROSS, SHORTLIST_WITHIN
from ingest import gaps, scenarios
from ingest.facade.compose import COMPLETE_PRODUCTS as FACADE_PRODUCTS
from ingest.partition.compose import COMPLETE_PRODUCTS as PARTITION_PRODUCTS
from ingest.partition.synthesise import one_other_side

SCENARIOS = Path("data/expert/labelling_scenarios.json")
EXPERTS = (1, 2, 3)
PRODUCTS = {"facade_system": FACADE_PRODUCTS, "indoor_partition": PARTITION_PRODUCTS}
COST_PARTS = ("cost_product", "cost_labour", "cost_maintenance")
NON_COMBUSTIBLE = frozenset({"a1", "a2"})
VETO = "h0"
SOUND = {"facade_system": "acoustic_reduction", "indoor_partition": "acoustic_reduction_pink"}
CONFLICTS = [
    ("cost_conscious_developer", "sustainability_maximalist"),
    ("cost_conscious_developer", "occupant_comfort_focused"),
    ("pragmatic_contractor", "occupant_comfort_focused"),
    ("circular_economy_advocate", "cost_conscious_developer"),
    ("health_safety_focused", "cost_conscious_developer"),
    ("sustainability_maximalist", "pragmatic_contractor"),
    ("regulatory_aligned_builder", "cost_conscious_developer"),
]
TARGETS_PER_EXPERT = {
    "facade_system": {
        "mass": 10, "fire_premium": 8, "heat_capacity": 7, "value_for_money": 10, "near_tie": 9,
        "health_veto": 7, "conflict": 9, "two_contexts": 9, "three_or_four": 6, "plain": 7,
    },
    "indoor_partition": {
        "mass": 11, "impact": 7, "unheated": 6, "heat_capacity": 5, "value_for_money": 10, "near_tie": 9,
        "health_veto": 7, "conflict": 9, "two_contexts": 9, "three_or_four": 6, "plain": 5,
    },
}
SEED = {"facade_system": 301, "indoor_partition": 302}


def scenario_id(category_key: str, number: int) -> str:
    return f"labelling_{category_key}_{number:04d}"


def total_cost(product: dict) -> float:
    return sum(product[k] for k in COST_PARTS)


class Drawer:
    """Draws one category's targeted scenarios from its complete products."""

    def __init__(self, registry: Registry, category_key: str, products: list[dict]):
        self.registry = registry
        self.category_key = category_key
        self.products = products
        self.pools = scenarios.by_typology(products)
        category = registry.category(category_key)
        self.baseline = category.default_context_key
        self.contexts = sorted(category.available_contexts - {self.baseline})
        self.stakeholders = sorted(registry.stakeholders)
        numeric = [k for k, v in products[0].items() if isinstance(v, float)]
        self.scale = {k: statistics.pstdev(p[k] for p in products) or 1.0 for k in numeric}

    def accept(self, contexts: list[str]) -> bool:
        return self.category_key != "indoor_partition" or one_other_side(contexts)

    def some_contexts(self, rng: random.Random, counts: dict[int, float]) -> list[str]:
        return scenarios.situation(rng, self.baseline, self.contexts, counts, self.accept)

    def with_context(self, rng: random.Random, required: list[str], extra: float = 0.3) -> list[str]:
        context = [rng.choice(required)]
        if rng.random() < extra:
            others = [c for c in self.contexts if c not in context and self.accept(context + [c])]
            context.append(rng.choice(others))
        return context

    def some_stakeholders(self, rng: random.Random) -> list[str]:
        return rng.sample(self.stakeholders, scenarios.weighted_choice(rng, scenarios.STAKEHOLDER_COUNT_WEIGHTS))

    def any_shortlist(self, rng: random.Random, size: tuple[int, int] = (2, 5)) -> tuple[str, list[dict]]:
        kind, chosen = scenarios.shortlist(rng, self.pools, 0.5)
        return kind, chosen[: rng.randint(*size)] if len(chosen) > size[1] else chosen

    def until(self, rng: random.Random, condition: Callable[[list[dict]], bool], size=(3, 5), tries=5_000):
        for _ in range(tries):
            kind, chosen = self.any_shortlist(rng, size)
            if len(chosen) >= size[0] and condition(chosen):
                return kind, chosen
        raise RuntimeError(f"no {self.category_key} shortlist met the condition in {tries} tries")

    def draw(self, rng: random.Random, target: str) -> tuple[list[str], list[str], str, list[dict]]:
        partition = self.category_key == "indoor_partition"
        stakeholders = self.some_stakeholders(rng)

        if target == "mass":
            contexts = self.with_context(rng, ["limited_support", "seismic"] if partition else ["seismic", "high_rise"])
            kind, chosen = self.until(rng, lambda s: max(p["surface_mass"] for p in s) >= 3 * min(p["surface_mass"] for p in s))
        elif target == "fire_premium":
            contexts = self.with_context(rng, ["wildfire_edge", "high_rise"])

            def premium(s):
                safe = [total_cost(p) for p in s if p["fire_reaction"] in NON_COMBUSTIBLE]
                risky = [total_cost(p) for p in s if p["fire_reaction"] not in NON_COMBUSTIBLE]
                return bool(safe and risky) and min(safe) >= 1.15 * min(risky)
            kind, chosen = self.until(rng, premium)
        elif target == "heat_capacity":
            contexts = self.with_context(rng, ["hot_summer"])
            kind, chosen = self.until(rng, lambda s: max(p["heat_capacity"] for p in s) >= 3 * min(p["heat_capacity"] for p in s))
        elif target == "impact":
            contexts = self.with_context(rng, ["heavy_use"])
            kind, chosen = self.until(rng, lambda s: len({p["impact_resistance"] for p in s}) >= 2)
        elif target == "unheated":
            contexts = self.with_context(rng, ["unheated_neighbour"])
            kind, chosen = self.until(rng, lambda s: max(p["u_value"] for p in s) >= 2 * min(p["u_value"] for p in s))
        elif target == "value_for_money":
            contexts = self.some_contexts(rng, {1: 0.7, 0: 0.3})
            key, better = self.deciding(contexts[0])

            def dearer_and_better(s):
                return any(total_cost(b) >= 1.3 * total_cost(a) and better * (b[key] - a[key]) > 0 for a in s for b in s)
            kind, chosen = self.until(rng, dearer_and_better)
        elif target == "near_tie":
            contexts = self.some_contexts(rng, scenarios.CONTEXT_COUNT_WEIGHTS)
            typology = rng.choice(list(self.pools))
            anchor = rng.choice(self.pools[typology])
            nearest = sorted((p for p in self.pools[typology] if p is not anchor), key=lambda p: self._distance(anchor, p))
            chosen = [anchor] + nearest[: rng.randint(1, 3)]
            rng.shuffle(chosen)
            kind = f"{SHORTLIST_WITHIN}:{typology}"
        elif target == "health_veto":
            contexts = self.some_contexts(rng, scenarios.CONTEXT_COUNT_WEIGHTS)
            vetoed = rng.choice([p for p in self.products if p["health"] == VETO])
            pool = [p for p in self.pools[vetoed["typology"]] if p["health"] != VETO and total_cost(p) > total_cost(vetoed)]
            chosen = [vetoed] + rng.sample(pool, rng.randint(1, 3))
            rng.shuffle(chosen)
            kind = f"{SHORTLIST_WITHIN}:{vetoed['typology']}"
        elif target == "conflict":
            contexts = self.some_contexts(rng, scenarios.CONTEXT_COUNT_WEIGHTS)
            stakeholders = list(rng.choice(CONFLICTS))
            kind, chosen = self.any_shortlist(rng, (3, 5))
        elif target == "two_contexts":
            contexts = self.some_contexts(rng, {2: 1.0})
            kind, chosen = self.any_shortlist(rng, (3, 5))
        elif target == "three_or_four":
            contexts = self.some_contexts(rng, scenarios.COMBINED_CONTEXT_WEIGHTS)
            kind, chosen = self.any_shortlist(rng, (3, 5))
        elif target == "plain":
            contexts = self.some_contexts(rng, {0: 0.5, 1: 0.5})
            kind, chosen = self.any_shortlist(rng)
        else:
            raise ValueError(f"unknown target {target!r}")
        if len({p["typology"] for p in chosen}) > 1:
            kind = SHORTLIST_ACROSS
        return contexts, stakeholders, kind, chosen

    def deciding(self, context: str) -> tuple[str, int]:
        """The numeric indicator a context weighs most, with its better direction; the main performance at baseline."""
        declared = [d for d in self.registry.contexts[context].for_category(self.category_key).values()
                    if isinstance(self.products[0].get(d.indicator_key), float) and d.direction]
        if context == self.baseline or not declared:
            return ("u_value", -1) if self.category_key == "facade_system" else (SOUND[self.category_key], 1)
        top = max(declared, key=lambda d: d.priority)
        return top.indicator_key, top.direction

    def _distance(self, a: dict, b: dict) -> float:
        return sum(((a[k] - b[k]) / s) ** 2 for k, s in self.scale.items()) + 4 * (a["health"] != b["health"])


def build(registry: Registry, category_key: str, products: list[dict], seed: int) -> list[dict]:
    """The category's labelling scenarios, numbered in order, each target split evenly between the experts."""
    rng = random.Random(seed)
    drawer = Drawer(registry, category_key, products)
    built = []
    for target, per_expert in TARGETS_PER_EXPERT[category_key].items():
        experts = [EXPERTS[i % len(EXPERTS)] for i in range(per_expert * len(EXPERTS))]
        rng.shuffle(experts)
        for expert in experts:
            contexts, stakeholders, kind, chosen = drawer.draw(rng, target)
            scenario = {"id": "", "shortlist": kind, "contexts": contexts, "stakeholders": stakeholders,
                        "alternatives": [dict(p) for p in chosen], "target": target, "expert": expert}
            built.append(gaps.hide(registry, category_key, scenario, rng, gaps.MIXED))
    rng.shuffle(built)
    for number, scenario in enumerate(built, start=1):
        scenario["id"] = scenario_id(category_key, number)
    return built


def main() -> None:
    from ingest.labelling import open_registry

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    if SCENARIOS.exists():
        raise SystemExit(f"{SCENARIOS} exists; labels refer to its scenarios, so it is never rewritten")
    registry = open_registry()
    drawn = []
    for category_key, path in PRODUCTS.items():
        drawn += build(registry, category_key, json.loads(path.read_text(encoding="utf-8")), SEED[category_key])
    SCENARIOS.parent.mkdir(parents=True, exist_ok=True)
    scenarios.write_scenarios(SCENARIOS, drawn)
    print(f"wrote {len(drawn)} scenarios to {SCENARIOS}")


if __name__ == "__main__":
    main()
