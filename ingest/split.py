"""Assign comparison sets to folds by hash, stratified by category and provenance; a twin joins its original."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict

from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from db.models import ComparisonSet, DatasetSplit
from db.session import create_db_engine, session_scope

DEFAULT_SPLIT = "default"
FOLDS = ("train", "val", "test")


def _fraction(split_key: str, external_id: str) -> float:
    """A stable number in [0, 1) for this set under this split name."""
    digest = hashlib.sha256(f"{split_key}::{external_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def assign(
    session: Session,
    split_key: str = DEFAULT_SPLIT,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    replace: bool = False,
) -> dict[str, int]:
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("validation and test fractions must leave room for training")

    existing = session.execute(
        select(DatasetSplit).where(DatasetSplit.split_key == split_key).limit(1)
    ).first()
    if existing and not replace:
        raise ValueError(
            f"split {split_key!r} already exists; pass replace=True to rewrite it, "
            "bearing in mind that doing so invalidates comparisons with any result "
            "produced under the old assignment"
        )
    if existing:
        session.execute(delete(DatasetSplit).where(DatasetSplit.split_key == split_key))

    rows = session.execute(
        select(
            ComparisonSet.id, ComparisonSet.external_id, ComparisonSet.twin_of,
            ComparisonSet.category_key, ComparisonSet.provenance_key,
        )
    ).all()

    # Ranking within a stratum keeps a small stratum from leaving a fold empty.
    strata: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for set_id, external_id, twin_of, category_key, provenance_key in rows:
        strata[(category_key, provenance_key)][twin_of or external_id].append(set_id)

    assignments: list[dict] = []
    counts = dict.fromkeys(FOLDS, 0)
    for groups in strata.values():
        ranked = sorted(groups.items(), key=lambda item: (_fraction(split_key, item[0]), item[0]))
        total = sum(len(members) for members in groups.values())
        n_val = round(total * val_fraction)
        n_test = round(total * test_fraction)
        placed = 0
        for _, members in ranked:
            if placed < n_val:
                fold = "val"
            elif placed < n_val + n_test:
                fold = "test"
            else:
                fold = "train"
            for set_id in members:
                counts[fold] += 1
                assignments.append(
                    {"comparison_set_id": set_id, "split_key": split_key, "fold": fold}
                )
            placed += len(members)

    for start in range(0, len(assignments), 5_000):
        session.execute(insert(DatasetSplit.__table__), assignments[start : start + 5_000])

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign train/val/test folds.")
    parser.add_argument("--db", default=None)
    parser.add_argument("--split-key", default=DEFAULT_SPLIT)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()

    with session_scope(create_db_engine(args.db)) as session:
        counts = assign(
            session,
            args.split_key,
            args.val_fraction,
            args.test_fraction,
            replace=args.replace,
        )

    print(f"split {args.split_key}:", counts)


if __name__ == "__main__":
    main()
