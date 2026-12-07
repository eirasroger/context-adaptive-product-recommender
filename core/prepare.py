"""Turn a snapshot into arrays the training loop can index cheaply."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from core.encoding import (
    CHANNELS,
    CONTEXT_CHANNEL_IDS,
    CONTEXT_CHANNELS,
    NO_LEVEL,
    N_CHANNELS,
    PRODUCT_CHANNEL_IDS,
    PRODUCT_CHANNELS,
    context_channels,
    product_channels,
)
from core.registry import Registry

CACHE_FILE = "prepared.pkl"

#: Bump when the encoding changes shape or meaning, so stale caches are ignored.
CACHE_VERSION = 3


@dataclass(frozen=True)
class Prepared:
    """A snapshot in array form, addressed by set index."""

    #: category-level token identity, (n_categories, max_tokens)
    token_indicator_slot: np.ndarray
    token_family_slot: np.ndarray
    token_valid: np.ndarray
    category_slot: np.ndarray            # (n_categories,)
    category_keys: tuple[str, ...]

    #: per product, (n_products, max_tokens, len(PRODUCT_CHANNELS))
    product_channels: np.ndarray
    product_level_slot: np.ndarray       # (n_products, max_tokens)

    #: per distinct set of active contexts, (n_combos, max_tokens, 3)
    combo_channels: np.ndarray
    combo_context_slots: tuple[tuple[int, ...], ...]

    #: per comparison set
    set_ids: np.ndarray
    set_external_ids: tuple[str, ...]
    set_category: np.ndarray             # index into category_keys
    set_combo: np.ndarray                # index into combo_channels
    set_start: np.ndarray                # first member row
    set_count: np.ndarray                # number of members
    set_fold: tuple[str, ...]
    set_provenance: tuple[str, ...]
    set_generator: tuple[str | None, ...]
    set_semantics: tuple[str, ...]
    set_stakeholder_slots: tuple[tuple[int, ...], ...]

    #: per member, ordered by (set, position); rows align with product arrays
    member_pref: np.ndarray
    member_conf: np.ndarray
    member_local_key: tuple[str, ...]

    registry_hash: str | None

    @property
    def n_sets(self) -> int:
        return len(self.set_ids)

    @property
    def max_tokens(self) -> int:
        return self.token_valid.shape[1]

    def channels_for(self, set_index: int) -> np.ndarray:
        """The full channel block for one set, (n_alts, n_tokens, C)."""
        start = int(self.set_start[set_index])
        count = int(self.set_count[set_index])
        category = int(self.set_category[set_index])
        n_tokens = int(self.token_valid[category].sum())

        block = np.zeros((count, n_tokens, N_CHANNELS), dtype=np.float32)
        block[:, :, PRODUCT_CHANNEL_IDS] = self.product_channels[
            start : start + count, :n_tokens, :
        ]
        block[:, :, CONTEXT_CHANNEL_IDS] = self.combo_channels[
            int(self.set_combo[set_index]), :n_tokens, :
        ]
        return block


def prepare(registry: Registry, snapshot_dir: Path) -> Prepared:
    sets = pd.read_parquet(snapshot_dir / "sets.parquet")
    members = pd.read_parquet(snapshot_dir / "members.parquet")
    values = pd.read_parquet(snapshot_dir / "values.parquet")

    members = members.sort_values(["set_id", "position"], kind="stable").reset_index(
        drop=True
    )
    sets = sets.sort_values("set_id", kind="stable").reset_index(drop=True)

    category_keys = tuple(sorted(sets["category_key"].unique()))
    category_index = {key: index for index, key in enumerate(category_keys)}
    token_index: dict[str, dict[str, int]] = {
        key: {
            indicator_key: position
            for position, indicator_key in enumerate(
                registry.category(key).token_order
            )
        }
        for key in category_keys
    }
    max_tokens = max(len(mapping) for mapping in token_index.values())

    token_indicator_slot = np.zeros((len(category_keys), max_tokens), dtype=np.int64)
    token_family_slot = np.zeros((len(category_keys), max_tokens), dtype=np.int64)
    token_valid = np.zeros((len(category_keys), max_tokens), dtype=bool)
    category_slot = np.zeros(len(category_keys), dtype=np.int64)

    for key, index in category_index.items():
        category = registry.category(key)
        category_slot[index] = category.slot
        for position, indicator_key in enumerate(category.token_order):
            indicator = registry.indicator(indicator_key)
            token_indicator_slot[index, position] = indicator.slot
            token_family_slot[index, position] = indicator.family_slot
            token_valid[index, position] = True

    set_order = {set_id: index for index, set_id in enumerate(sets["set_id"].tolist())}
    member_set_index = members["set_id"].map(set_order).to_numpy()
    boundaries = np.flatnonzero(np.diff(member_set_index, prepend=-1))
    set_start = np.zeros(len(sets), dtype=np.int64)
    set_count = np.zeros(len(sets), dtype=np.int64)
    ends = np.append(boundaries[1:], len(members))
    for start, end in zip(boundaries, ends):
        index = int(member_set_index[start])
        set_start[index] = start
        set_count[index] = end - start

    set_category = sets["category_key"].map(category_index).to_numpy()

    product_row = {
        product_id: row
        for row, product_id in enumerate(members["product_id"].tolist())
    }
    n_products = len(members)

    encoded_products = np.zeros(
        (n_products, max_tokens, len(PRODUCT_CHANNELS)), dtype=np.float32
    )
    product_level_slot = np.full((n_products, max_tokens), NO_LEVEL, dtype=np.int64)

    member_category = set_category[member_set_index]

    for key, index in category_index.items():
        rows = np.flatnonzero(member_category == index)
        if rows.size == 0:
            continue
        _fill_category_block(
            registry,
            key,
            token_index[key],
            values,
            rows,
            product_row,
            members,
            member_set_index,
            encoded_products,
            product_level_slot,
        )

    combo_labels = (
        sets["category_key"].astype(str) + "@" + sets["context_keys"].astype(str)
    )
    unique_labels = sorted(combo_labels.unique())
    combo_lookup = {label: index for index, label in enumerate(unique_labels)}
    combo_channels = np.zeros(
        (len(unique_labels), max_tokens, len(CONTEXT_CHANNELS)), dtype=np.float32
    )
    combo_context_slots: list[tuple[int, ...]] = []

    for label, index in combo_lookup.items():
        category_key, _, joined = label.partition("@")
        context_keys = [key for key in joined.split("|") if key]
        combo_context_slots.append(
            tuple(registry.contexts[key].slot for key in context_keys)
        )
        block = context_channels(registry, category_key, context_keys)
        combo_channels[index, : len(block)] = block

    set_combo = combo_labels.map(combo_lookup).to_numpy()

    semantics = members.groupby("set_id")["scale_semantics"].first()
    stakeholders = tuple(
        tuple(
            registry.stakeholders[key].slot
            for key in (joined.split("|") if joined else [])
        )
        for joined in sets["stakeholder_keys"].fillna("").tolist()
    )

    return Prepared(
        token_indicator_slot=token_indicator_slot,
        token_family_slot=token_family_slot,
        token_valid=token_valid,
        category_slot=category_slot,
        category_keys=category_keys,
        product_channels=encoded_products,
        product_level_slot=product_level_slot,
        combo_channels=combo_channels,
        combo_context_slots=tuple(combo_context_slots),
        set_ids=sets["set_id"].to_numpy(),
        set_external_ids=tuple(sets["external_id"].astype(str).tolist()),
        set_category=set_category,
        set_combo=set_combo,
        set_start=set_start,
        set_count=set_count,
        set_fold=tuple(sets["fold"].tolist()),
        set_provenance=tuple(sets["provenance_key"].tolist()),
        set_generator=tuple(sets["generator_key"].tolist()),
        set_semantics=tuple(
            sets["set_id"].map(semantics).fillna("within_set_relative").tolist()
        ),
        set_stakeholder_slots=stakeholders,
        member_pref=members["pref"].to_numpy(dtype=np.float32, na_value=np.nan),
        member_conf=members["conf"].to_numpy(dtype=np.float32, na_value=np.nan),
        member_local_key=tuple(members["local_key"].astype(str).tolist()),
        registry_hash=registry.content_hash,
    )


def _fill_category_block(
    registry: Registry,
    category_key: str,
    token_index: dict[str, int],
    values: pd.DataFrame,
    rows: np.ndarray,
    product_row: dict[int, int],
    members: pd.DataFrame,
    member_set_index: np.ndarray,
    product_channels_out: np.ndarray,
    product_level_slot: np.ndarray,
) -> None:
    """Scatter one category's values into the product arrays, then encode them."""
    product_ids = members["product_id"].to_numpy()[rows]
    wanted = set(product_ids.tolist())

    block = values[values["product_id"].isin(wanted)]
    if block.empty:
        return

    target_row = block["product_id"].map(product_row).to_numpy()
    target_col = block["indicator_key"].map(token_index).to_numpy()
    keep = ~pd.isna(target_col)
    target_row = target_row[keep].astype(np.int64)
    target_col = target_col[keep].astype(np.int64)

    raw = np.full(product_channels_out.shape[:2], np.nan, dtype=np.float64)
    present = np.zeros(product_channels_out.shape[:2], dtype=bool)

    numeric = block["value_num"].to_numpy(dtype=np.float64, na_value=np.nan)[keep]
    level_keys = block["level_key"].to_numpy()[keep]
    is_present = block["present"].to_numpy()[keep].astype(bool)

    raw[target_row, target_col] = numeric
    present[target_row, target_col] = is_present

    # An ordinal level's declared position is its scalar; a nominal level has none.
    level_slot_lookup: dict[tuple[str, str], int] = {}
    level_position: dict[tuple[str, str], float] = {}
    for indicator_key in token_index:
        indicator = registry.indicator(indicator_key)
        for level in indicator.levels:
            level_slot_lookup[(indicator_key, level.key)] = level.slot
            if level.normalised_position is not None:
                level_position[(indicator_key, level.key)] = level.normalised_position

    if level_slot_lookup:
        has_level = pd.notna(level_keys)
        if has_level.any():
            pairs = list(
                zip(
                    block["indicator_key"].to_numpy()[keep][has_level],
                    level_keys[has_level],
                )
            )
            slots = np.array(
                [level_slot_lookup.get(pair, NO_LEVEL) for pair in pairs], dtype=np.int64
            )
            positions = np.array(
                [level_position.get(pair, np.nan) for pair in pairs], dtype=np.float64
            )
            product_level_slot[target_row[has_level], target_col[has_level]] = slots
            raw[target_row[has_level], target_col[has_level]] = positions

    n_tokens = len(token_index)
    product_channels_out[rows, :n_tokens] = product_channels(
        registry, category_key, raw[rows, :n_tokens], present[rows, :n_tokens], member_set_index[rows]
    )


def snapshot_hash(snapshot_dir: Path) -> str:
    """The content hash from the manifest; fixtures keep a fixed directory name."""
    import json

    manifest = snapshot_dir / "manifest.json"
    if manifest.exists():
        recorded = json.loads(manifest.read_text(encoding="utf-8")).get("content_hash")
        if recorded:
            return str(recorded)
    return snapshot_dir.name


def cache_key(registry: Registry, snapshot_dir: Path) -> str:
    digest = hashlib.sha256()
    digest.update(str(CACHE_VERSION).encode("utf-8"))
    digest.update((registry.content_hash or "").encode("utf-8"))
    digest.update(snapshot_hash(snapshot_dir).encode("utf-8"))
    digest.update("|".join(CHANNELS).encode("utf-8"))
    return digest.hexdigest()[:16]


def load_or_prepare(registry: Registry, snapshot_dir: Path) -> Prepared:
    """Prepare once and cache, keyed on the snapshot and the registry."""
    import pickle

    path = snapshot_dir / f"{cache_key(registry, snapshot_dir)}-{CACHE_FILE}"
    if path.exists():
        with path.open("rb") as handle:
            return pickle.load(handle)

    prepared = prepare(registry, snapshot_dir)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    with partial.open("wb") as handle:
        pickle.dump(prepared, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(partial, path)  # atomic, so a concurrent run never reads half a file
    return prepared
