"""Writing rows to the corpus, and reading a composed category's labelled scenarios into it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session

from core.registry import Registry
from db.models import (
    ComparisonSet,
    ComparisonSetContext,
    ComparisonSetMember,
    ComparisonSetStakeholder,
    DataSource,
    IndicatorValue,
    Label,
    LabelSet,
    Product,
)

CHUNK = 5_000


class IngestError(Exception):
    pass


def file_hash(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def next_id(session: Session, model) -> int:
    highest = session.execute(select(func.max(model.id))).scalar()
    return 1 if highest is None else int(highest) + 1


def insert_rows(session: Session, model, rows: list[dict]) -> None:
    for start in range(0, len(rows), CHUNK):
        session.execute(insert(model.__table__), rows[start : start + CHUNK])


def value_row(registry: Registry, product_id: int, indicator_key: str, raw) -> dict:
    row = {"product_id": product_id, "indicator_key": indicator_key, "present": 0, "value_num": None, "level_key": None}
    if raw is None:
        return row
    if registry.indicator(indicator_key).is_scale:
        return {**row, "present": 1, "level_key": str(raw)}
    return {**row, "present": 1, "value_num": float(raw)}


class Labeller(NamedTuple):
    provenance: str
    key: str
    method: str


@dataclass(frozen=True)
class ComposedSource:
    """A category whose products are composed from EPD layers and whose scenarios are labelled one by one."""

    key: str
    category_key: str
    display_name: str
    citation: str
    adapter_version: str
    #: Fields a product carries beside its indicator values.
    metadata_fields: frozenset[str]


def add_labelled_scenarios(
    session: Session,
    registry: Registry,
    source: ComposedSource,
    scenarios_path: Path,
    labels_path: Path,
    labeller: Labeller,
) -> dict[str, int]:
    """The scenarios the labels file covers, with their products, values and labels; the rest are left out."""
    if session.get(DataSource, source.key) is not None:
        raise IngestError(f"source {source.key!r} is already in this corpus; rebuild it from scratch")

    category_key = source.category_key
    membership = sorted(registry.category(category_key).members)
    now = datetime.now(timezone.utc).isoformat()
    session.add(DataSource(
        key=source.key,
        display_name=source.display_name,
        citation=source.citation,
        doi=None,
        ingested_at=now,
        adapter_version=source.adapter_version,
        content_hash=file_hash(scenarios_path, labels_path),
    ))
    session.flush()

    scenarios = json.loads(scenarios_path.read_text(encoding="utf-8"))
    labels = {entry["id"]: entry for entry in json.loads(labels_path.read_text(encoding="utf-8"))}
    rows: dict[type, list[dict]] = {model: [] for model in (
        ComparisonSet, Product, ComparisonSetMember, ComparisonSetStakeholder,
        ComparisonSetContext, IndicatorValue, LabelSet, Label,
    )}
    product_id, set_id, label_set_id = (next_id(session, m) for m in (Product, ComparisonSet, LabelSet))
    unknown: set[str] = set()

    for scenario in scenarios:
        external_id = scenario["id"]
        if external_id not in labels:
            continue
        rows[ComparisonSet].append({
            "id": set_id, "category_key": category_key, "source_key": source.key, "provenance_key": labeller.provenance,
            "generator_key": scenario["shortlist"], "external_id": external_id,
            "twin_of": scenario.get("twin_of"), "created_at": now,
        })
        rows[ComparisonSetContext] += [{"set_id": set_id, "context_key": key} for key in scenario["contexts"]]
        rows[ComparisonSetStakeholder] += [{"set_id": set_id, "stakeholder_key": key} for key in scenario["stakeholders"]]
        rows[LabelSet].append({
            "id": label_set_id, "comparison_set_id": set_id, "provenance_key": labeller.provenance,
            "labeller_key": labeller.key, "scale_semantics": "within_set_relative", "method_note": labeller.method,
            "created_at": now,
        })
        prefs = {row["id_prod"]: row for row in labels[external_id]["labelled_alternatives"]}
        for position, alternative in enumerate(scenario["alternatives"]):
            local_key = alternative["id_prod"]
            unknown.update(set(alternative) - source.metadata_fields - set(membership))
            rows[Product].append({
                "id": product_id, "category_key": category_key, "source_key": source.key,
                "external_ref": f"{external_id}/{local_key}", "display_name": local_key, "created_at": now,
            })
            rows[ComparisonSetMember].append({
                "set_id": set_id, "product_id": product_id, "category_key": category_key,
                "position": position, "local_key": local_key,
            })
            rows[IndicatorValue] += [value_row(registry, product_id, key, alternative.get(key)) for key in membership]
            label = prefs[local_key]
            rows[Label].append({
                "label_set_id": label_set_id, "product_id": product_id,
                "pref": float(label["pref"]), "conf": float(label["conf"]), "rationale": label.get("reason"),
            })
            product_id += 1
        set_id += 1
        label_set_id += 1

    if unknown:
        raise IngestError(f"fields with no registry indicator in {category_key}: {sorted(unknown)}")
    for model, batch in rows.items():
        insert_rows(session, model, batch)
    return {model.__tablename__: len(batch) for model, batch in rows.items()}
