"""Drawing scenarios for any composed category: situations, stakeholders and shortlists by typology."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, Iterable, Sequence

from core.registry import Registry
from core.scoring import MAX_ALTERNATIVES, MIN_ALTERNATIVES
from eval.metrics import SHORTLIST_ACROSS, SHORTLIST_WITHIN

#: How many contexts beside the baseline a set carries; zero means the baseline alone.
CONTEXT_COUNT_WEIGHTS = {0: 0.2, 1: 0.55, 2: 0.25}
#: Sets appended for situations where three or four contexts combine.
COMBINED_CONTEXT_WEIGHTS = {3: 2 / 3, 4: 1 / 3}
STAKEHOLDER_COUNT_WEIGHTS = {1: 0.6, 2: 0.3, 3: 0.1}

Draw = Callable[[random.Random, str], dict]
ShortlistDraw = Callable[[random.Random, str], tuple[str, list[dict]]]
Pools = dict[str, list[dict]]


def weighted_choice(rng: random.Random, weights: dict):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def situation(
    rng: random.Random,
    baseline: str,
    others: Sequence[str],
    counts: dict[int, float] = CONTEXT_COUNT_WEIGHTS,
    accept: Callable[[list[str]], bool] | None = None,
) -> list[str]:
    """The baseline alone, or other contexts drawn uniformly until `accept` takes them; the baseline never joins another."""
    count = weighted_choice(rng, counts)
    if count == 0:
        return [baseline]
    while True:
        chosen = rng.sample(list(others), count)
        if accept is None or accept(chosen):
            return chosen


def shortlist(rng: random.Random, pools: Pools, within_share: float) -> tuple[str, list[dict]]:
    """Products of one typology with probability `within_share`, otherwise of two typologies or more."""
    size = rng.randint(MIN_ALTERNATIVES, MAX_ALTERNATIVES)
    if rng.random() < within_share:
        typology = rng.choice(list(pools))
        return f"{SHORTLIST_WITHIN}:{typology}", rng.sample(pools[typology], size)
    typologies = [rng.choice(list(pools)) for _ in range(size)]
    while len(set(typologies)) < 2:
        typologies[rng.randrange(size)] = rng.choice(list(pools))
    chosen: list[dict] = []
    for typology in typologies:
        candidate = rng.choice(pools[typology])
        while candidate in chosen:
            candidate = rng.choice(pools[typology])
        chosen.append(candidate)
    return SHORTLIST_ACROSS, chosen


def by_typology(products: Iterable[dict]) -> Pools:
    """Products grouped by typology, in the order each typology first appears."""
    pools: Pools = {}
    for product in products:
        pools.setdefault(product["typology"], []).append(product)
    return pools


def drawer(
    registry: Registry,
    category_key: str,
    draw_shortlist: ShortlistDraw,
    counts: dict[int, float] = CONTEXT_COUNT_WEIGHTS,
    accept: Callable[[list[str]], bool] | None = None,
) -> Draw:
    """Draws one scenario: a fresh situation, stakeholders, then the shortlist."""
    category = registry.category(category_key)
    baseline = category.default_context_key
    others = sorted(category.available_contexts - {baseline})
    stakeholders = sorted(registry.stakeholders)

    def draw(rng: random.Random, external_id: str) -> dict:
        contexts = situation(rng, baseline, others, counts, accept)
        chosen = rng.sample(stakeholders, weighted_choice(rng, STAKEHOLDER_COUNT_WEIGHTS))
        kind, alternatives = draw_shortlist(rng, external_id)
        return {"id": external_id, "shortlist": kind, "contexts": contexts, "stakeholders": chosen,
                "alternatives": alternatives}

    return draw


def next_number(scenarios: Sequence[dict]) -> int:
    """The number after the highest scenario id, so appended sets never reuse one."""
    return 1 + max(int(s["id"].rsplit("_", 1)[1]) for s in scenarios)


def read_scenarios(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_scenarios(path: Path, scenarios: list[dict]) -> None:
    path.write_text(json.dumps(scenarios), encoding="utf-8")


def labelled_ids(labels_path: Path) -> set[str]:
    return {entry["id"] for entry in read_scenarios(labels_path)} if labels_path.exists() else set()
