"""Expert study answers: pull them from the live study, and read the labelling answers into the corpus as provenance `expert`.

python -m ingest.expert_answers pull <site> <code> [<code> ...]   codes in the order of docs/expert/codes.md
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from sqlalchemy.orm import Session

from core.registry import Registry
from ingest.corpus import ComposedSource, Labeller, add_labelled_scenarios
from ingest.expert_labelling import SCENARIOS

ANSWERS = Path("data/expert/answers")
LABELLING = "labelling_"
LABELLER = Labeller("expert", "expert:panel", "Expert panel through the expert study page, one expert per scenario.")
SOURCES = {
    category_key: ComposedSource(
        key=f"{category_key.split('_')[0]}_expert",
        category_key=category_key,
        display_name=f"Expert labelling set, {category_key.replace('_', ' ')}",
        citation="Composed by ingest.expert_labelling; scored by the expert panel.",
        adapter_version="expert_v1",
        metadata_fields=frozenset({"id_prod", "typology", "sources"}),
    )
    for category_key in ("facade_system", "indoor_partition")
}


def pull(site: str, codes: list[str]) -> None:
    ANSWERS.mkdir(parents=True, exist_ok=True)
    for number, code in enumerate(codes, start=1):
        request = urllib.request.Request(f"{site.rstrip('/')}/api/study/answers", headers={"x-study-code": code})
        with urllib.request.urlopen(request, timeout=60) as reply:
            responses = json.load(reply)["responses"]
        (ANSWERS / f"expert_{number}.json").write_text(json.dumps(responses, indent=1), encoding="utf-8")
        labelling = sum(key.startswith(LABELLING) for key in responses)
        print(f"expert {number}: {labelling} labelling, {len(responses) - labelling} validation answers")


def labelling_labels(category_key: str) -> list[dict]:
    """Every expert's complete labelling answers for one category, as corpus labels; validation answers never enter."""
    scenarios = {s["id"]: s for s in json.loads(SCENARIOS.read_text(encoding="utf-8"))}
    labels = []
    for path in sorted(ANSWERS.glob("expert_*.json")):
        for scenario_id, answer in json.loads(path.read_text(encoding="utf-8")).items():
            if not scenario_id.startswith(f"{LABELLING}{category_key}_"):
                continue
            products = [p["id_prod"] for p in scenarios[scenario_id]["alternatives"]]
            letters = [chr(65 + i) for i in range(len(products))]
            if sorted(answer["scores"]) != letters or answer["confidence"] is None:
                raise SystemExit(f"{path.name}: {scenario_id} is incomplete")
            labels.append({"id": scenario_id, "labelled_alternatives": [
                {"id_prod": product, "pref": answer["scores"][letter] / 100, "conf": answer["confidence"] / 100,
                 "reason": answer.get("note") or None}
                for letter, product in zip(letters, products)
            ]})
    return labels


def add_dataset(session: Session, registry: Registry, category_key: str) -> dict[str, int]:
    """The category's labelling answers in the corpus; none until answers have been pulled."""
    labels = labelling_labels(category_key)
    if not labels:
        return {}
    labels_path = ANSWERS.parent / f"answers_{category_key}.json"
    labels_path.write_text(json.dumps(labels), encoding="utf-8")
    return add_labelled_scenarios(session, registry, SOURCES[category_key], SCENARIOS, labels_path, LABELLER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pulling = commands.add_parser("pull")
    pulling.add_argument("site")
    pulling.add_argument("codes", nargs="+")
    args = parser.parse_args()
    pull(args.site, args.codes)


if __name__ == "__main__":
    main()
