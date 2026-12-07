"""Shortlists of composed partitions under contexts and stakeholders: the scenarios sent out for labelling."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from core.registry import Registry
from ingest import gaps, scenarios
from ingest.partition.compose import COMPLETE_PRODUCTS, PLAUSIBLE, PRODUCTS
from ingest.scenarios import COMBINED_CONTEXT_WEIGHTS, CONTEXT_COUNT_WEIGHTS

CATEGORY_KEY = "indoor_partition"
DATASET_DIR = Path("data/partition")
SCENARIOS_FILE = "scenarios.json"
LLM_LABELS_FILE = "llm_labelled_dataset.json"
ID_PREFIX = "partition"

#: Partitions of different typologies compete for the same wall in practice, so half the shortlists mix them.
WITHIN_TYPOLOGY_SHARE = 0.5
#: Contexts that each describe the space beyond the wall; a partition has one other side.
OTHER_SIDE = frozenset({"unit_separation", "noisy_neighbour", "unheated_neighbour"})
MAX_OTHER_SIDE = 2
#: Share of appended sets that carry stretched products.
STRETCHED_SET_SHARE = 0.5
#: How far a stretch pushes a value, low or high side drawn evenly; each value moves alone, clipped to PLAUSIBLE.
FACTORS = {
    "gwp": ((0.3, 0.6), (1.6, 2.5)),
    "wdp": ((0.3, 0.6), (1.6, 3.0)),
    "fwu": ((0.3, 0.6), (1.6, 3.0)),
    "surface_mass": ((0.6, 0.8), (1.3, 1.6)),
    "u_value": ((0.4, 0.7), (1.4, 2.0)),
    "heat_capacity": ((0.5, 0.7), (1.4, 1.8)),
    "thickness": ((0.75, 0.9), (1.2, 1.4)),
    "cost_product": ((0.5, 0.7), (1.5, 2.5)),
    "cost_labour": ((0.5, 0.7), (1.5, 2.5)),
    "cost_maintenance": ((0.4, 0.7), (1.5, 2.5)),
}
SOUND_SHIFT_DB = (5.0, 10.0)
HIGH_SHARE = {"circ_orig": (40.0, 85.0), "fu_recyc": (50.0, 90.0)}
STRETCHABLE = (*FACTORS, "acoustic_reduction_pink", *HIGH_SHARE)
END_OF_LIFE = ("fu_recyc", "fu_incin", "fu_haz", "fu_inert")


def one_other_side(contexts: list[str]) -> bool:
    return len(OTHER_SIDE.intersection(contexts)) <= MAX_OTHER_SIDE


def shortlist(rng: random.Random, pools: scenarios.Pools) -> tuple[str, list[dict]]:
    return scenarios.shortlist(rng, pools, WITHIN_TYPOLOGY_SHARE)


def _clip(key: str, value: float) -> float:
    low, high = PLAUSIBLE[key]
    return round(min(high, max(low, value)), 4)


def stretched(product: dict, rng: random.Random, key: str) -> dict:
    """The product with two or three values pushed towards the edges of what is plausible."""
    variant = {**product, "id_prod": key}
    levers = rng.sample(STRETCHABLE, rng.randint(2, 3))
    for lever in levers:
        if lever in FACTORS:
            variant[lever] = _clip(lever, product[lever] * rng.uniform(*rng.choice(FACTORS[lever])))
        elif lever == "acoustic_reduction_pink":
            variant[lever] = _clip(lever, product[lever] + rng.choice((-1, 1)) * rng.uniform(*SOUND_SHIFT_DB))
        else:
            variant[lever] = round(rng.uniform(*HIGH_SHARE[lever]), 4)
    if "fu_recyc" in levers:
        rest = [k for k in END_OF_LIFE if k != "fu_recyc"]
        scale = (100.0 - variant["fu_recyc"]) / sum(product[k] for k in rest)
        for k in rest:
            variant[k] = round(product[k] * scale, 4)
    return variant


def stretched_shortlist(rng: random.Random, pools: dict[str, list[dict]], external_id: str) -> tuple[str, list[dict]]:
    """A shortlist with one alternative, two in sets of four or five, stretched."""
    kind, alternatives = shortlist(rng, pools)
    alternatives = list(alternatives)
    slots = rng.sample(range(len(alternatives)), 1 if len(alternatives) <= 3 else rng.randint(1, 2))
    for number, slot in enumerate(slots, start=1):
        alternatives[slot] = stretched(alternatives[slot], rng, f"{external_id}_stretch_{number}")
    return kind, alternatives


def drawer(registry: Registry, products: list[dict], stretched_share: float = 0.0,
           counts: dict[int, float] = CONTEXT_COUNT_WEIGHTS) -> scenarios.Draw:
    """Draws one complete scenario from the products under a fresh situation and stakeholders."""
    pools = dict(sorted(scenarios.by_typology(products).items()))

    def draw_shortlist(rng: random.Random, external_id: str) -> tuple[str, list[dict]]:
        if stretched_share and rng.random() < stretched_share:
            return stretched_shortlist(rng, pools, external_id)
        return shortlist(rng, pools)

    return scenarios.drawer(registry, CATEGORY_KEY, draw_shortlist, counts, one_other_side)


def synthesise(registry: Registry, products: list[dict], sets: int, seed: int, first: int = 1,
               stretched_share: float = 0.0) -> list[dict]:
    rng = random.Random(seed)
    draw = drawer(registry, products, stretched_share)
    return [draw(rng, f"{ID_PREFIX}_{index:06d}") for index in range(first, first + sets)]


def extend(registry: Registry, path: Path, products: list[dict], sets: int, seed: int) -> None:
    """Append sets after the last one, leaving every existing set as it was."""
    current = scenarios.read_scenarios(path)
    current += synthesise(registry, products, sets, seed, scenarios.next_number(current), STRETCHED_SET_SHARE)
    scenarios.write_scenarios(path, current)


def extend_with_gaps(registry: Registry, path: Path, products: list[dict], sets: int, seed: int,
                     strategy: str, pattern: str | None, twin_share: float,
                     counts: dict[int, float] = CONTEXT_COUNT_WEIGHTS) -> None:
    """Append sets of complete products that each carry deliberate gaps; a share are twins of labelled sets."""
    gaps.extend_file(registry, CATEGORY_KEY, path, path.with_name(LLM_LABELS_FILE),
                     drawer(registry, products, STRETCHED_SET_SHARE, counts), ID_PREFIX, sets, seed, strategy, pattern,
                     twin_share)


def main() -> None:
    from ingest.labelling import open_registry

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command")
    more = commands.add_parser("extend", help="append sets, half of them holding stretched products")
    more.add_argument("--sets", type=int, required=True)
    more.add_argument("--seed", type=int, required=True)
    gapped = commands.add_parser("gaps", help="append sets that each carry deliberate gaps")
    gaps.add_arguments(gapped)
    gapped.add_argument("--combined", action="store_true", help="three or four contexts in every set")
    parser.add_argument("--sets", type=int, default=4_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    path = DATASET_DIR / SCENARIOS_FILE
    products = json.loads(PRODUCTS.read_text(encoding="utf-8"))
    if args.command == "extend":
        extend(open_registry(), path, products, args.sets, args.seed)
        print(f"appended {args.sets} sets to {path}")
        return
    if args.command == "gaps":
        if not COMPLETE_PRODUCTS.exists():
            raise SystemExit(f"no {COMPLETE_PRODUCTS}; run python -m ingest.partition.compose --complete --seed 1")
        complete = json.loads(COMPLETE_PRODUCTS.read_text(encoding="utf-8"))
        counts = COMBINED_CONTEXT_WEIGHTS if args.combined else CONTEXT_COUNT_WEIGHTS
        extend_with_gaps(open_registry(), path, complete, args.sets, args.seed, args.strategy, args.pattern, args.twins,
                         counts)
        print(f"appended {args.sets} sets with {args.strategy} gaps to {path}")
        return
    if path.exists():
        raise SystemExit(f"{path} exists; labels refer to its scenarios, so it is never rewritten; append with extend")
    drawn = synthesise(open_registry(), products, args.sets, args.seed)
    scenarios.write_scenarios(path, drawn)
    print(f"wrote {len(drawn)} scenarios to {path}")


if __name__ == "__main__":
    main()
