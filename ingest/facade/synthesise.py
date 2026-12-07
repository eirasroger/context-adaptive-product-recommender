"""Write the working facade dataset: EPD-composed products, shortlists and rule labels."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, Sequence

from core.registry import Registry
from eval.metrics import SHORTLIST_UNUSUAL
from ingest import gaps, scenarios
from ingest.facade import compose, variants
from ingest.generators import parametric
from ingest.scenarios import COMBINED_CONTEXT_WEIGHTS, CONTEXT_COUNT_WEIGHTS

CATEGORY_KEY = "facade_system"
DATASET_DIR = Path("data/facade")
SCENARIOS_FILE = "frozen_dataset.json"
LABELS_FILE = "labelled_dataset.json"
LLM_LABELS_FILE = "llm_labelled_dataset.json"
ID_PREFIX = "synthetic"

PRODUCTS_PER_TYPOLOGY = 2_000
WITHIN_TYPOLOGY_SHARE = 0.75
#: Share of variants that sit beside the product they vary, so the levers are the only difference.
PAIRED_VARIANT_SHARE = 0.5

MISSING_QUALITY = 0.3
LABEL_CONFIDENCE = 0.8


def stakeholder_priority(registry: Registry, stakeholder_key: str, indicator_key: str) -> float:
    stakeholder = registry.stakeholders[stakeholder_key]
    priority = stakeholder.indicator_priorities.get(indicator_key)
    if priority is None:
        family = registry.indicator(indicator_key).family_key
        priority = stakeholder.family_priorities.get(family, 0.5)
    return float(priority)


def utility(
    registry: Registry,
    alternative: dict,
    context_keys: Sequence[str],
    stakeholder_keys: Sequence[str],
) -> float:
    """Weighted mean quality; each family's weight is shared among its directed indicators."""
    category = registry.category(CATEGORY_KEY)
    directed = []
    for key in category.token_order:
        indicator = registry.indicator(key)
        if indicator.is_derived:
            continue
        direction, context_priority = registry.resolve_direction(CATEGORY_KEY, key, context_keys)
        if direction != 0:
            directed.append((key, indicator.family_key, abs(direction), context_priority))

    family_size: dict[str, int] = {}
    for _, family, _, _ in directed:
        family_size[family] = family_size.get(family, 0) + 1

    total = weight_sum = 0.0
    for key, family, strength, context_priority in directed:
        stakeholder = sum(stakeholder_priority(registry, s, key) for s in stakeholder_keys) / len(stakeholder_keys)
        weight = stakeholder * strength * (0.5 + 1.5 * context_priority) / family_size[family]
        value = alternative.get(key)
        quality = (
            MISSING_QUALITY
            if value is None
            else parametric.quality_of(registry, CATEGORY_KEY, key, value, context_keys)
        )
        total += weight * quality
        weight_sum += weight
    return total / weight_sum


def rule_labels(utilities: Sequence[float], rng: random.Random) -> list[float]:
    """Order within the shortlist, placed on a band that sits lower when every option is poor."""
    mean = sum(utilities) / len(utilities)
    spread = max(max(utilities) - min(utilities), 0.1)
    labels = []
    for value in utilities:
        relative = min(1.0, max(0.0, 0.5 + (value - mean) / spread))
        absolute = min(1.0, max(0.0, (value - 0.3) / 0.4))
        pref = 0.1 + 0.8 * (0.6 * relative + 0.4 * absolute) + rng.gauss(0, 0.015)
        labels.append(round(min(0.99, max(0.01, pref)), 3))
    return labels


def shortlist(rng: random.Random, pools: scenarios.Pools) -> tuple[str, list[dict]]:
    return scenarios.shortlist(rng, pools, WITHIN_TYPOLOGY_SHARE)


def drawer(registry: Registry, pools: scenarios.Pools, counts: dict[int, float] = CONTEXT_COUNT_WEIGHTS,
           draw_shortlist: Callable[[random.Random, scenarios.Pools, str], tuple[str, list[dict]]] | None = None,
           ) -> scenarios.Draw:
    """Draws one scenario from these products by typology under a fresh situation and stakeholders."""
    pick = draw_shortlist or (lambda rng, products, _: shortlist(rng, products))
    return scenarios.drawer(registry, CATEGORY_KEY, lambda rng, external_id: pick(rng, pools, external_id), counts)


def rule_label(registry: Registry, rng: random.Random, scenario: dict) -> dict:
    alternatives = scenario["alternatives"]
    utilities = [utility(registry, alt, scenario["contexts"], scenario["stakeholders"]) for alt in alternatives]
    return {
        "id": scenario["id"],
        "labelled_alternatives": [
            {"id_prod": alt["id_prod"], "pref": pref, "conf": LABEL_CONFIDENCE, "reason": "Synthetic rule label."}
            for alt, pref in zip(alternatives, rule_labels(utilities, rng))
        ],
    }


def synthesise(
    registry: Registry, library: compose.Library, sets: int, seed: int = 0
) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    pools = {
        typology: [
            compose.product(library, rng, typology, f"{typology}_{index:04d}")
            for index in range(PRODUCTS_PER_TYPOLOGY)
        ]
        for typology in compose.TYPOLOGIES
    }
    draw = drawer(registry, pools)
    drawn, labels = [], []
    for index in range(sets):
        scenario = draw(rng, f"{ID_PREFIX}_{index + 1:06d}")
        drawn.append(scenario)
        labels.append(rule_label(registry, rng, scenario))
    return drawn, labels


def unusual_shortlist(rng: random.Random, pools: dict[str, list[dict]], external_id: str) -> tuple[str, list[dict]]:
    """A shortlist with one or two alternatives replaced by variants, half of them beside the product they vary."""
    kind, alternatives = shortlist(rng, pools)
    alternatives = list(alternatives)
    replaced = rng.sample(range(len(alternatives)), 1 if len(alternatives) <= 3 else rng.randint(1, 2))
    for number, slot in enumerate(replaced, start=1):
        others = [a for i, a in enumerate(alternatives) if i not in replaced]
        parent = rng.choice(others) if others and rng.random() < PAIRED_VARIANT_SHARE else alternatives[slot]
        alternatives[slot] = variants.variant(parent, rng, f"{external_id}_variant_{number}")
    return f"{SHORTLIST_UNUSUAL}:{kind}", alternatives


def extend(registry: Registry, directory: Path, sets: int, seed: int, counts: dict[int, float]) -> int:
    """Append sets drawn from the products already in the dataset, leaving every existing set as it was."""
    return _append(registry, directory, sets, seed, counts, lambda rng, pools, _: shortlist(rng, pools))


def extend_unusual(registry: Registry, directory: Path, sets: int, seed: int) -> int:
    """Append sets that each hold an unusual variant of a product already in the dataset."""
    return _append(registry, directory, sets, seed, CONTEXT_COUNT_WEIGHTS, unusual_shortlist)


def _append(
    registry: Registry, directory: Path, sets: int, seed: int, counts: dict[int, float],
    draw_shortlist: Callable[[random.Random, scenarios.Pools, str], tuple[str, list[dict]]],
) -> int:
    scenarios_path, labels_path = directory / SCENARIOS_FILE, directory / LABELS_FILE
    current = scenarios.read_scenarios(scenarios_path)
    labels = scenarios.read_scenarios(labels_path)
    draw = drawer(registry, product_pools(current), counts, draw_shortlist)
    rng = random.Random(seed)
    first = scenarios.next_number(current)
    for index in range(first, first + sets):
        scenario = draw(rng, f"{ID_PREFIX}_{index:06d}")
        current.append(scenario)
        labels.append(rule_label(registry, rng, scenario))
    scenarios.write_scenarios(scenarios_path, current)
    scenarios.write_scenarios(labels_path, labels)
    return sets


def product_pools(drawn: list[dict]) -> scenarios.Pools:
    """Every composed product in the dataset by typology, variants and sets with deliberate gaps left out."""
    pools: dict[str, dict[str, dict]] = {}
    for scenario in drawn:
        if "gaps" in scenario:
            continue
        for alternative in scenario["alternatives"]:
            if "derived_from" not in alternative:
                pools.setdefault(alternative["typology"], {})[alternative["id_prod"]] = alternative
    return {typology: list(found.values()) for typology, found in sorted(pools.items())}


def extend_with_gaps(registry: Registry, directory: Path, complete: list[dict], sets: int, seed: int,
                     strategy: str, pattern: str | None, twin_share: float) -> int:
    """Append sets of complete products that each carry deliberate gaps; a share are twins of labelled sets."""
    gaps.extend_file(registry, CATEGORY_KEY, directory / SCENARIOS_FILE, directory / LLM_LABELS_FILE,
                     drawer(registry, scenarios.by_typology(complete)), ID_PREFIX, sets, seed, strategy, pattern,
                     twin_share)
    return sets


def write(
    registry: Registry, library: compose.Library, directory: Path, sets: int, seed: int = 0
) -> tuple[Path, Path]:
    drawn, labels = synthesise(registry, library, sets, seed)
    directory.mkdir(parents=True, exist_ok=True)
    scenarios_path, labels_path = directory / SCENARIOS_FILE, directory / LABELS_FILE
    scenarios.write_scenarios(scenarios_path, drawn)
    scenarios.write_scenarios(labels_path, labels)
    return scenarios_path, labels_path


def main() -> None:
    import argparse

    from ingest.labelling import open_registry

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    more = commands.add_parser("extend", help="append sets where three or four contexts combine")
    more.add_argument("--sets", type=int, required=True)
    more.add_argument("--seed", type=int, required=True)
    unusual = commands.add_parser("unusual", help="append sets that each hold an unusual variant of a product")
    unusual.add_argument("--sets", type=int, required=True)
    unusual.add_argument("--seed", type=int, required=True)
    gapped = commands.add_parser("gaps", help="append sets that each carry deliberate gaps")
    gaps.add_arguments(gapped)
    args = parser.parse_args()
    registry = open_registry()
    if args.command == "unusual":
        added = extend_unusual(registry, DATASET_DIR, args.sets, args.seed)
    elif args.command == "gaps":
        if not compose.COMPLETE_PRODUCTS.exists():
            raise SystemExit(f"no {compose.COMPLETE_PRODUCTS}; run python -m ingest.facade.compose")
        complete = json.loads(compose.COMPLETE_PRODUCTS.read_text(encoding="utf-8"))
        added = extend_with_gaps(registry, DATASET_DIR, complete, args.sets, args.seed, args.strategy, args.pattern,
                                 args.twins)
    else:
        added = extend(registry, DATASET_DIR, args.sets, args.seed, COMBINED_CONTEXT_WEIGHTS)
    print(f"appended {added} sets to {DATASET_DIR / SCENARIOS_FILE}")


if __name__ == "__main__":
    main()
