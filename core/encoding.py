"""Encode a comparison set as one token per indicator the category holds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from core.registry import RangeSpec, Registry

#: Numeric channels on every token, in order.
CHANNELS: tuple[str, ...] = (
    "v_ref",           # value against the declared reference range
    "v_ref_saturated", # 1 when the raw value fell outside that range
    "v_withinset",     # value against the other alternatives in this set
    "v_withinset_defined",
    "present",         # the product has a value for this indicator
    "relevant",        # this indicator counts under the active context
    "direction",       # signed pull from the registry, -1 to +1
    "priority",        # how hard the active context pulls
    "ideal_distance",  # distance to the declared ideal, where non-monotone
    "has_ideal",
)

N_CHANNELS = len(CHANNELS)
CHANNEL_INDEX = {name: index for index, name in enumerate(CHANNELS)}

#: Channels a product's own values set, and those the situation sets on every product alike.
PRODUCT_CHANNELS = ("v_ref", "v_ref_saturated", "v_withinset", "v_withinset_defined", "present", "ideal_distance",
                    "has_ideal")
CONTEXT_CHANNELS = ("relevant", "direction", "priority")
PRODUCT_CHANNEL_IDS = tuple(CHANNEL_INDEX[name] for name in PRODUCT_CHANNELS)
CONTEXT_CHANNEL_IDS = tuple(CHANNEL_INDEX[name] for name in CONTEXT_CHANNELS)

#: Sentinel for a token whose indicator has no level (continuous or boolean).
NO_LEVEL = -1


@dataclass(frozen=True, slots=True)
class AlternativeInput:
    """One alternative's raw values. An indicator absent from both maps is missing."""

    key: str
    values: Mapping[str, float] = None
    levels: Mapping[str, str] = None

    def __post_init__(self):
        object.__setattr__(self, "values", dict(self.values or {}))
        object.__setattr__(self, "levels", dict(self.levels or {}))


@dataclass(frozen=True, slots=True)
class EncodedSet:
    """A comparison set in the form the model consumes."""

    category_key: str
    category_slot: int
    #: (n_alternatives, n_tokens)
    indicator_slots: np.ndarray
    family_slots: np.ndarray
    level_slots: np.ndarray
    #: (n_alternatives, n_tokens, N_CHANNELS)
    channels: np.ndarray
    stakeholder_slots: tuple[int, ...]
    context_slots: tuple[int, ...]
    token_keys: tuple[str, ...]
    alternative_keys: tuple[str, ...]

    @property
    def n_alternatives(self) -> int:
        return self.channels.shape[0]

    @property
    def n_tokens(self) -> int:
        return self.channels.shape[1]


def normalise_reference(value: float, spec: RangeSpec) -> tuple[float, bool]:
    """Map a raw value into [0, 1] by the declared range, and say whether it was clipped."""
    low, high = spec.ref_low, spec.ref_high
    if spec.scale == "log":
        if value <= 0.0:
            return 0.0, True
        raw = (math.log(value) - math.log(low)) / (math.log(high) - math.log(low))
    else:
        raw = (value - low) / (high - low)
    clipped = min(1.0, max(0.0, raw))
    return clipped, not (0.0 <= raw <= 1.0)


def ideal_distance(normalised, spec: RangeSpec):
    """Normalised distance to the declared ideal point or band, elementwise; None where the range declares neither."""
    if spec.shape == "monotone":
        return None
    if spec.shape == "ideal_point":
        if spec.ideal_value is None:
            return None
        ideal, _ = normalise_reference(spec.ideal_value, spec)
        return np.abs(normalised - ideal)
    if spec.ideal_low is None or spec.ideal_high is None:
        return None
    low, _ = normalise_reference(spec.ideal_low, spec)
    high, _ = normalise_reference(spec.ideal_high, spec)
    return np.maximum(0.0, np.maximum(low - normalised, normalised - high))


def context_channels(registry: Registry, category_key: str, context_keys: Sequence[str]) -> np.ndarray:
    """The channels a situation sets on every token, (n_tokens, len(CONTEXT_CHANNELS))."""
    tokens = registry.category(category_key).token_order
    block = np.zeros((len(tokens), len(CONTEXT_CHANNELS)), dtype=np.float32)
    for position, indicator_key in enumerate(tokens):
        direction, priority = registry.resolve_direction(category_key, indicator_key, context_keys)
        relevant = registry.is_relevant(category_key, indicator_key, context_keys)
        block[position] = (float(relevant), direction, priority)
    return block


def product_channels(
    registry: Registry, category_key: str, raw: np.ndarray, present: np.ndarray, set_index: np.ndarray
) -> np.ndarray:
    """The channels a product's own values set, (n_products, n_tokens, len(PRODUCT_CHANNELS)).

    `raw` holds each value, or an ordinal level's declared position, by the category's token order; NaN where
    there is none. Rows of one set are contiguous and share a `set_index`. Derived columns are computed here.
    """
    category = registry.category(category_key)
    token_index = {key: position for position, key in enumerate(category.token_order)}
    raw = raw.astype(np.float64, copy=True)
    present = present.astype(bool, copy=True)

    for indicator_key, column in token_index.items():
        indicator = registry.indicator(indicator_key)
        if not indicator.is_derived or not indicator.sources:
            continue
        total = np.zeros(raw.shape[0], dtype=np.float64)
        complete = np.ones(raw.shape[0], dtype=bool)
        for source_key, coefficient in indicator.sources:
            source_column = token_index.get(source_key)
            if source_column is None:
                complete[:] = False
                break
            complete &= present[:, source_column]
            total += coefficient * np.nan_to_num(raw[:, source_column])
        raw[:, column] = np.where(complete, total, np.nan)
        present[:, column] = complete

    normalised = np.zeros_like(raw)
    saturated = np.zeros_like(raw)
    distance_to_ideal = np.zeros_like(raw)
    has_ideal = np.zeros_like(raw)

    for indicator_key, column in token_index.items():
        indicator = registry.indicator(indicator_key)
        spec = category.members[indicator_key].reference_range
        values_column = raw[:, column]

        if indicator.is_scale or spec is None:
            normalised[:, column] = np.nan_to_num(values_column)
            continue

        if spec.scale == "log":
            safe = np.where(values_column > 0.0, values_column, np.nan)
            scaled = (np.log(safe) - np.log(spec.ref_low)) / (np.log(spec.ref_high) - np.log(spec.ref_low))
        else:
            scaled = (values_column - spec.ref_low) / (spec.ref_high - spec.ref_low)

        outside = (scaled < 0.0) | (scaled > 1.0) | (np.isnan(scaled) & ~np.isnan(values_column))
        clipped = np.clip(np.nan_to_num(scaled), 0.0, 1.0)
        normalised[:, column] = clipped
        saturated[:, column] = outside.astype(np.float64)

        distance = ideal_distance(clipped, spec)
        if distance is not None:
            distance_to_ideal[:, column] = distance
            has_ideal[:, column] = 1.0

    within, within_defined = _within_set(np.where(present, raw, np.nan), set_index)
    stack = {
        "v_ref": np.where(present, normalised, 0.0),
        "v_ref_saturated": np.where(present, saturated, 0.0),
        "v_withinset": within,
        "v_withinset_defined": within_defined,
        "present": present.astype(np.float64),
        "ideal_distance": np.where(present, distance_to_ideal, 0.0),
        "has_ideal": np.where(present, has_ideal, 0.0),
    }
    return np.stack([stack[name] for name in PRODUCT_CHANNELS], axis=-1).astype(np.float32)


def _within_set(raw: np.ndarray, set_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalise each indicator against the other alternatives in its own set."""
    starts = np.flatnonzero(np.diff(set_index, prepend=-1))
    counts = np.diff(np.append(starts, len(set_index)))

    lows = np.minimum.reduceat(np.nan_to_num(raw, nan=np.inf), starts, axis=0)
    highs = np.maximum.reduceat(np.nan_to_num(raw, nan=-np.inf), starts, axis=0)
    present_counts = np.add.reduceat((~np.isnan(raw)).astype(np.int32), starts, axis=0)

    span = highs - lows
    usable = (present_counts >= 2) & (span > 0.0)

    lows_expanded = np.repeat(lows, counts, axis=0)
    span_expanded = np.repeat(np.where(usable, span, 1.0), counts, axis=0)
    usable_expanded = np.repeat(usable, counts, axis=0)

    values = (raw - lows_expanded) / span_expanded
    defined = usable_expanded & ~np.isnan(raw)
    return np.where(defined, values, 0.0), defined.astype(np.float64)


def encode_set(
    registry: Registry,
    category_key: str,
    alternatives: Sequence[AlternativeInput],
    context_keys: Sequence[str],
    stakeholder_keys: Sequence[str],
) -> EncodedSet:
    category = registry.category(category_key)
    token_keys = category.token_order
    n_alts = len(alternatives)
    n_tokens = len(token_keys)

    if n_alts == 0:
        raise ValueError("a comparison set needs at least one alternative")

    unknown = [key for key in context_keys if key not in category.available_contexts]
    if unknown:
        raise ValueError(
            f"context(s) {unknown} are not available for category {category_key!r}; "
            f"available: {sorted(category.available_contexts)}"
        )

    raw = np.full((n_alts, n_tokens), np.nan, dtype=np.float64)
    present = np.zeros((n_alts, n_tokens), dtype=bool)
    level_slots = np.full((n_alts, n_tokens), NO_LEVEL, dtype=np.int64)
    for token_index, indicator_key in enumerate(token_keys):
        indicator = registry.indicator(indicator_key)
        for alt_index, alternative in enumerate(alternatives):
            if indicator.is_scale:
                level_key = alternative.levels.get(indicator_key)
                if level_key is None:
                    continue
                level = indicator.level(level_key)
                level_slots[alt_index, token_index] = level.slot
                if level.normalised_position is not None:
                    raw[alt_index, token_index] = level.normalised_position
            else:
                value = alternative.values.get(indicator_key)
                if value is None:
                    continue
                raw[alt_index, token_index] = float(value)
            present[alt_index, token_index] = True

    channels = np.zeros((n_alts, n_tokens, N_CHANNELS), dtype=np.float32)
    channels[:, :, PRODUCT_CHANNEL_IDS] = product_channels(
        registry, category_key, raw, present, np.zeros(n_alts, dtype=np.int64)
    )
    channels[:, :, CONTEXT_CHANNEL_IDS] = context_channels(registry, category_key, context_keys)

    indicator_slots = np.array([registry.indicator(key).slot for key in token_keys], dtype=np.int64)
    family_slots = np.array([registry.indicator(key).family_slot for key in token_keys], dtype=np.int64)
    return EncodedSet(
        category_key=category_key,
        category_slot=category.slot,
        indicator_slots=np.tile(indicator_slots, (n_alts, 1)),
        family_slots=np.tile(family_slots, (n_alts, 1)),
        level_slots=level_slots,
        channels=channels,
        stakeholder_slots=tuple(registry.stakeholders[key].slot for key in stakeholder_keys),
        context_slots=tuple(registry.contexts[key].slot for key in context_keys),
        token_keys=token_keys,
        alternative_keys=tuple(alternative.key for alternative in alternatives),
    )
