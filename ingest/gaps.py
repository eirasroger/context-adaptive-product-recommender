"""Deliberate gaps in scenarios before labelling, so the model learns to score with values unknown."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Iterable, Sequence

from core.registry import Registry
from eval.metrics import SHORTLIST_GAPS
from ingest.scenarios import Draw, labelled_ids, next_number, read_scenarios, write_scenarios

RANDOM, TARGETED, MIXED = "random", "targeted", "mixed"
STRATEGIES = (RANDOM, TARGETED, MIXED)

ONE_VALUE = "one_value"
SEVERAL_VALUES = "several_values"
ONE_EACH = "one_each"
MANY = "many"
SAME_FOR_ALL = "same_for_all"
PATTERN_WEIGHTS = {ONE_VALUE: 0.3, SEVERAL_VALUES: 0.2, ONE_EACH: 0.2, MANY: 0.15, SAME_FOR_ALL: 0.15}
SEVERAL = (2, 4)
MANY_PER_PRODUCT = (2, 5)

def kind(base: str) -> str:
    return f"{SHORTLIST_GAPS}:{base}"


def hideable(registry: Registry, category_key: str) -> tuple[str, ...]:
    category = registry.category(category_key)
    return tuple(k for k in category.token_order if not registry.indicator(k).is_derived)


def targeted(registry: Registry, category_key: str, contexts: Iterable[str], stakeholders: Iterable[str]) -> set[str]:
    """What the situation or a stakeholder cares about most: context declarations and each stakeholder's top priorities."""
    keys = hideable(registry, category_key)
    chosen: set[str] = set()
    for context_key in contexts:
        chosen |= set(registry.contexts[context_key].for_category(category_key)) & set(keys)
    for stakeholder_key in stakeholders:
        stakeholder = registry.stakeholders[stakeholder_key]
        top_family = max(stakeholder.family_priorities.values())
        for key in keys:
            priority = stakeholder.indicator_priorities.get(key)
            if priority is None:
                priority = stakeholder.family_priorities.get(registry.indicator(key).family_key, 0.0)
            if priority >= top_family:
                chosen.add(key)
    return chosen


def _plan(rng: random.Random, pattern: str, slots: list[int]) -> list[tuple[int, int]]:
    """Which products lose values and how many each, among the products with a value to hide."""
    if pattern == ONE_VALUE:
        return [(rng.choice(slots), 1)]
    if pattern == SEVERAL_VALUES:
        return [(rng.choice(slots), rng.randint(*SEVERAL))]
    if pattern == ONE_EACH:
        return [(slot, 1) for slot in rng.sample(slots, rng.randint(2, len(slots)))]
    if pattern == MANY:
        chosen = rng.sample(slots, rng.randint(max(2, (len(slots) + 1) // 2), len(slots)))
        return [(slot, rng.randint(*MANY_PER_PRODUCT)) for slot in chosen]
    raise ValueError(f"unknown gap pattern {pattern!r}")


def _feasible(known: list[list[str]]) -> list[str]:
    """The patterns a shortlist can carry, given what each product has left to hide."""
    with_values = sum(1 for keys in known if keys)
    patterns = [ONE_VALUE, SEVERAL_VALUES] if with_values else []
    if with_values >= 2:
        patterns += [ONE_EACH, MANY]
    if set.intersection(*(set(keys) for keys in known)):
        patterns.append(SAME_FOR_ALL)
    return patterns


def hide(
    registry: Registry, category_key: str, scenario: dict, rng: random.Random, strategy: str, pattern: str | None = None
) -> dict:
    """The scenario with values blanked by one pattern, each hidden value recorded with what it was.

    Without a named pattern, one is drawn by weight among those the scenario can carry.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown gap strategy {strategy!r}; one of {STRATEGIES}")
    applied = rng.choice((RANDOM, TARGETED)) if strategy == MIXED else strategy
    result = copy.deepcopy(scenario)
    alternatives = result["alternatives"]
    pool = set(hideable(registry, category_key))
    if applied == TARGETED:
        pool &= targeted(registry, category_key, result["contexts"], result["stakeholders"])
    known = [sorted(k for k in pool if a.get(k) is not None) for a in alternatives]
    feasible = _feasible(known)
    if pattern is None:
        if not feasible:
            raise ValueError(f"{scenario['id']}: no {applied} value to hide")
        pattern = rng.choices(feasible, weights=[PATTERN_WEIGHTS[p] for p in feasible])[0]
    elif pattern not in feasible:
        raise ValueError(f"{scenario['id']}: pattern {pattern!r} cannot be applied with {applied} gaps")

    hidden: dict[str, dict] = {}
    if pattern == SAME_FOR_ALL:
        key = rng.choice(sorted(set.intersection(*(set(keys) for keys in known))))
        for alternative in alternatives:
            hidden[alternative["id_prod"]] = {key: alternative[key]}
    else:
        slots = [slot for slot, keys in enumerate(known) if keys]
        for slot, wanted in _plan(rng, pattern, slots):
            alternative = alternatives[slot]
            keys = rng.sample(known[slot], min(wanted, len(known[slot])))
            hidden[alternative["id_prod"]] = {key: alternative[key] for key in keys}
    for alternative in alternatives:
        for key in hidden.get(alternative["id_prod"], {}):
            alternative[key] = None
    result["shortlist"] = kind(result["shortlist"])
    result["gaps"] = {"strategy": applied, "pattern": pattern, "hidden": hidden}
    return result


def unknown(registry: Registry, category_key: str, scenario: dict) -> dict[str, list[str]]:
    """Each product's blank values, by product."""
    keys = hideable(registry, category_key)
    found = {a["id_prod"]: [k for k in keys if a.get(k) is None] for a in scenario["alternatives"]}
    return {product: blanks for product, blanks in found.items() if blanks}


def twin(original: dict, external_id: str) -> dict:
    """A complete copy of a labelled scenario under a new id, to be labelled again with gaps."""
    return {**copy.deepcopy(original), "id": external_id, "twin_of": original["id"]}


def append(
    registry: Registry,
    category_key: str,
    scenarios: Sequence[dict],
    labelled: set[str],
    draw: Draw,
    id_prefix: str,
    sets: int,
    seed: int,
    strategy: str,
    pattern: str | None = None,
    twin_share: float = 0.0,
) -> list[dict]:
    """New scenarios after the last one, every one with gaps; a share are twins of labelled scenarios.

    A freshly drawn scenario must have every value known, so its only blanks are the deliberate ones; a twin
    keeps its labelled original exactly.
    """
    rng = random.Random(seed)
    first = next_number(scenarios)
    twinned = {s["twin_of"] for s in scenarios if "twin_of" in s}
    originals = [s for s in scenarios if s["id"] in labelled and s["id"] not in twinned and "gaps" not in s]
    twin_count = round(sets * twin_share)
    if twin_count > len(originals):
        raise ValueError(f"{twin_count} twins asked for, {len(originals)} labelled scenarios to copy")
    twin_slots = set(rng.sample(range(sets), twin_count))
    sources = iter(rng.sample(originals, twin_count))
    added = []
    for offset in range(sets):
        external_id = f"{id_prefix}_{first + offset:06d}"
        if offset in twin_slots:
            complete = twin(next(sources), external_id)
        else:
            complete = draw(rng, external_id)
            blanks = unknown(registry, category_key, complete)
            if blanks:
                raise ValueError(f"{external_id} was drawn with values unknown, {blanks}; draw from complete products")
        added.append(hide(registry, category_key, complete, rng, strategy, pattern))
    return added


def extend_file(
    registry: Registry,
    category_key: str,
    scenarios_path: Path,
    labels_path: Path,
    draw: Draw,
    id_prefix: str,
    sets: int,
    seed: int,
    strategy: str,
    pattern: str | None,
    twin_share: float,
) -> None:
    """Append sets with deliberate gaps to a scenarios file; twins copy scenarios the labels file covers."""
    scenarios = read_scenarios(scenarios_path)
    scenarios += append(registry, category_key, scenarios, labelled_ids(labels_path), draw, id_prefix, sets, seed,
                        strategy, pattern, twin_share)
    write_scenarios(scenarios_path, scenarios)


def add_arguments(parser) -> None:
    """The options every category's gaps command takes."""
    parser.add_argument("--sets", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--strategy", choices=STRATEGIES, default=MIXED,
                        help="random: any indicator; targeted: what the situation or a stakeholder cares about; mixed: either, per set")
    parser.add_argument("--pattern", choices=(*PATTERN_WEIGHTS,), help="only this pattern; otherwise drawn by weight")
    parser.add_argument("--twins", type=float, default=0.0, help="share of sets that copy a labelled set, then add gaps")
