"""Collect European EN 15804+A2 EPDs from the open soda4LCA nodes, each under the first typology its name matches."""

from __future__ import annotations

import csv
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ingest.epd.soda4lca import FIELDS, details, european, search, text_of

NODES = {
    "EPD International": "https://data.environdec.com",
    "IBU": "https://ibudata.lca-data.com",
    "EPD Norge": "https://epdnorway.lca-data.com",
    "Oekobaudat": "https://oekobaudat.de/OEKOBAU.DAT",
    "EPD Italy": "https://epditaly.lca-data.com",
    "ITB": "https://itb.lca-data.com",
    "Kiwa": "https://kiwa.lca-data.com",
    "GlobalEPD": "https://globalepd.lca-data.com",
    "EPD Ireland": "https://epdireland.lca-data.com",
}

#: Plural and inflected endings across the registries' languages: English, German, Italian and the Nordic ones.
ENDINGS = r"(?:s|es|n|e|i)?"
WORKERS = 8


@dataclass(frozen=True)
class Vocabulary:
    """Name fragments per typology, specific typologies first, and words that rule a name out."""

    terms: dict[str, list[str]]
    excluded: tuple[str, ...]

    def matches(self, term: str, name: str) -> bool:
        lowered = name.lower()
        if any(word in lowered for word in self.excluded):
            return False
        return re.search(rf"(?<!\w){re.escape(term)}{ENDINGS}(?!\w)", lowered) is not None

    def classify(self, name: str) -> str | None:
        """The first typology whose terms the name matches."""
        return next((typology for typology, terms in self.terms.items()
                     if any(self.matches(term, name) for term in terms)), None)


def qualifies(hit: dict, valid_from: int) -> bool:
    if (hit.get("validUntil") or 9999) < valid_from:
        return False
    if not any("15804+A2" in c.get("name", "").replace(" ", "") for c in hit.get("compliance", [])):
        return False
    return european(hit.get("geo", ""))


def _search(job: tuple[str, str]) -> tuple[str, str, list[dict] | Exception]:
    node, term = job
    try:
        return node, term, search(NODES[node], term)
    except Exception as error:
        return node, term, error


def _row(entry: dict) -> dict:
    base, hit = NODES[entry["node"]], entry["hit"]
    record = {
        "typology": entry["typology"],
        "node": entry["node"],
        "name": text_of(hit.get("name")).strip(),
        "uuid": hit["uuid"],
        "geo": hit.get("geo", ""),
        "reg_no": hit.get("regNo", ""),
        "ref_year": hit.get("refYear", ""),
        "valid_until": hit.get("validUntil", ""),
        "standard": "; ".join(c.get("name", "") for c in hit.get("compliance", []) if "15804" in c.get("name", "")),
        "url": f"{base}/datasetdetail/process.xhtml?uuid={hit['uuid']}",
    }
    try:
        record.update(details(base, hit["uuid"]))
    except Exception as error:
        record["declared_unit"] = f"unreadable: {error.__class__.__name__}"
    return record


def collect(vocabulary: Vocabulary, out: Path, valid_from: int) -> Path:
    """Search every node for every term and write the qualifying EPDs to candidates.csv.

    A search that fails leaves the collection incomplete, so the run ends with an error naming each one.
    """
    jobs = [(node, term) for node in NODES for terms in vocabulary.terms.values() for term in terms]
    candidates: dict[tuple[str, str], dict] = {}
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for node, term, hits in pool.map(_search, jobs):
            if isinstance(hits, Exception):
                failures.append(f"{node} {term!r}: {hits.__class__.__name__}: {hits}")
                continue
            for hit in hits:
                typology = vocabulary.classify(text_of(hit.get("name")))
                if typology is None or not qualifies(hit, valid_from):
                    continue
                candidates.setdefault((node, hit["uuid"]), {"typology": typology, "node": node, "hit": hit})
    for node in NODES:
        print(f"{node}: {sum(1 for key in candidates if key[0] == node)} candidates")

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        rows = sorted(pool.map(_row, candidates.values()), key=lambda r: (r["typology"], r["node"], r["name"]))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "candidates.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} EPDs written to {path}")
    if failures:
        raise SystemExit(f"{len(failures)} searches failed, so {path} is incomplete; run again:\n" + "\n".join(failures))
    return path


def add_arguments(parser, out: Path) -> None:
    parser.add_argument("--out", type=Path, default=out)
    parser.add_argument("--valid-from", type=int, default=2026, help="drop EPDs expiring before this year")
