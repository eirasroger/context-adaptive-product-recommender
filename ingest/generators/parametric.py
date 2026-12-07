"""Control cases from the registry: every indicator ideal but one, which is swept and labelled."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Sequence

from core.encoding import AlternativeInput
from core.registry import Registry

#: Preference band width for the least and the most interested stakeholder.
MIN_BAND = 0.12
MAX_BAND = 0.55

#: Width a context declaring an indicator at priority 1 widens the band towards.
CONTEXT_MAX_BAND = 0.9

#: Band ceiling when the best alternative is ideal.
TOP_ANCHOR = 1.0


@dataclass(frozen=True)
class ProbeCase:
    """One generated comparison set with its labels."""

    category_key: str
    indicator_key: str
    context_keys: tuple[str, ...]
    stakeholder_key: str
    alternatives: tuple[AlternativeInput, ...]
    varied: tuple[float | str, ...]
    #: 0 worst to 1 best on the varied indicator
    quality: tuple[float, ...]
    prefs: tuple[float, ...]


def ideal_for(
    registry: Registry,
    category_key: str,
    indicator_key: str,
    context_keys: Sequence[str],
) -> float | str | None:
    """The best value an indicator can take under the declared direction and range."""
    indicator = registry.indicator(indicator_key)
    member = registry.category(category_key).members.get(indicator_key)
    if member is None:
        return None

    if indicator.is_scale:
        positioned = [
            level for level in indicator.levels if level.normalised_position is not None
        ]
        if not positioned:
            return indicator.levels[0].key if indicator.levels else None
        direction, _ = registry.resolve_direction(
            category_key, indicator_key, context_keys
        )
        best = max if direction >= 0 else min
        return best(positioned, key=lambda level: level.normalised_position).key

    spec = member.reference_range
    if spec is None:
        return None

    declared_ideal = registry.declared_ideal(category_key, indicator_key, context_keys)
    if declared_ideal is not None:
        return declared_ideal

    direction, _ = registry.resolve_direction(category_key, indicator_key, context_keys)
    if direction > 0:
        return spec.ref_high
    if direction < 0:
        return spec.ref_low
    return 0.5 * (spec.ref_low + spec.ref_high)


def ideal_alternative(
    registry: Registry,
    category_key: str,
    context_keys: Sequence[str],
    exclude: Iterable[str] = (),
    jitter: float = 0.0,
    rng: random.Random | None = None,
) -> AlternativeInput:
    """An alternative that is ideal on every indicator but the excluded ones."""
    rng = rng or random.Random(0)
    excluded = set(exclude)
    values: dict[str, float] = {}
    levels: dict[str, str] = {}

    category = registry.category(category_key)
    for indicator_key in category.token_order:
        if indicator_key in excluded:
            continue
        indicator = registry.indicator(indicator_key)
        if indicator.is_derived:
            continue
        best = ideal_for(registry, category_key, indicator_key, context_keys)
        if best is None:
            continue
        if indicator.is_scale:
            levels[indicator_key] = str(best)
            continue
        value = float(best)
        if jitter:
            spec = category.members[indicator_key].reference_range
            width = (spec.ref_high - spec.ref_low) * jitter
            value = min(spec.ref_high, max(spec.ref_low, value + rng.uniform(-width, width)))
        values[indicator_key] = value

    return AlternativeInput(key="ideal", values=values, levels=levels)


def quality_of(
    registry: Registry,
    category_key: str,
    indicator_key: str,
    value: float | str,
    context_keys: Sequence[str],
) -> float:
    """How good a value is on this indicator, 0 worst to 1 best."""
    indicator = registry.indicator(indicator_key)
    direction, _ = registry.resolve_direction(category_key, indicator_key, context_keys)

    if indicator.is_scale:
        position = indicator.level(str(value)).normalised_position
        if position is None:
            return 0.5
        return position if direction >= 0 else 1.0 - position

    spec = registry.category(category_key).members[indicator_key].reference_range
    if spec is None:
        return 0.5

    from core.encoding import normalise_reference

    normalised, _ = normalise_reference(float(value), spec)

    if spec.shape != "monotone":
        from core.encoding import ideal_distance

        distance = ideal_distance(normalised, spec)
        return 1.0 if distance is None else max(0.0, 1.0 - 2.0 * float(distance))

    if direction > 0:
        return normalised
    if direction < 0:
        return 1.0 - normalised
    return 1.0 - abs(normalised - 0.5) * 2.0


def band_width(
    registry: Registry, stakeholder_key: str, indicator_key: str
) -> float:
    """Band width from the stakeholder's priority for the indicator, else for its family."""
    stakeholder = registry.stakeholders[stakeholder_key]
    indicator = registry.indicator(indicator_key)

    priority = stakeholder.indicator_priorities.get(indicator_key)
    if priority is None:
        priority = stakeholder.family_priorities.get(indicator.family_key, 0.5)

    return MIN_BAND + (MAX_BAND - MIN_BAND) * float(priority)


def widened(width: float, context_priority: float) -> float:
    """The stakeholder's band, widened towards CONTEXT_MAX_BAND in proportion to the context's priority for the indicator."""
    return width + (CONTEXT_MAX_BAND - width) * context_priority


def labels_for(
    qualities: Sequence[float], width: float
) -> tuple[float, ...]:
    """Map qualities into a band that sits lower when the best quality is lower."""
    if not qualities:
        return ()
    best = max(qualities)
    ceiling = TOP_ANCHOR - (1.0 - best) * (1.0 - width)
    floor = max(0.0, ceiling - width)
    span = ceiling - floor
    best_quality = best if best > 0 else 1.0
    return tuple(
        round(min(1.0, max(0.0, floor + span * (q / best_quality))), 4)
        for q in qualities
    )


def sweep_values(
    registry: Registry, category_key: str, indicator_key: str, steps: int
) -> list[float | str]:
    """Values spanning the indicator's declared range or its declared levels."""
    indicator = registry.indicator(indicator_key)
    if indicator.is_scale:
        return [level.key for level in indicator.levels]

    spec = registry.category(category_key).members[indicator_key].reference_range
    if spec is None:
        raise ValueError(f"{indicator_key} has no reference range in {category_key}")
    if steps < 2:
        raise ValueError("a sweep needs at least two steps")

    step = (spec.ref_high - spec.ref_low) / (steps - 1)
    return [spec.ref_low + step * index for index in range(steps)]


def make_case(
    registry: Registry,
    category_key: str,
    indicator_key: str,
    values: Sequence[float | str],
    context_keys: Sequence[str],
    stakeholder_key: str,
    jitter: float = 0.0,
    rng: random.Random | None = None,
) -> ProbeCase:
    """Build one control case varying a single indicator."""
    rng = rng or random.Random(0)
    base = ideal_alternative(
        registry, category_key, context_keys, exclude={indicator_key}, jitter=jitter, rng=rng
    )
    indicator = registry.indicator(indicator_key)

    alternatives = []
    qualities = []
    disqualified = []
    for position, value in enumerate(values):
        values_copy = dict(base.values)
        levels_copy = dict(base.levels)
        if indicator.is_scale:
            levels_copy[indicator_key] = str(value)
        else:
            values_copy[indicator_key] = float(value)
        alternatives.append(
            AlternativeInput(
                key=f"alt_{position + 1}", values=values_copy, levels=levels_copy
            )
        )
        qualities.append(
            quality_of(registry, category_key, indicator_key, value, context_keys)
        )
        disqualified.append(
            indicator.is_scale and indicator.level(str(value)).is_disqualifying
        )

    _, context_priority = registry.resolve_direction(category_key, indicator_key, context_keys)
    width = widened(band_width(registry, stakeholder_key, indicator_key), context_priority)
    banded = labels_for(qualities, width)
    return ProbeCase(
        category_key=category_key,
        indicator_key=indicator_key,
        context_keys=tuple(context_keys),
        stakeholder_key=stakeholder_key,
        alternatives=tuple(alternatives),
        varied=tuple(values),
        quality=tuple(qualities),
        prefs=tuple(0.0 if out else pref for pref, out in zip(banded, disqualified)),
    )


def varied_indicators(
    registry: Registry, category_key: str, context_keys: Sequence[str]
) -> list[str]:
    """Sweepable, relevant indicators with a declared direction under these contexts."""
    category = registry.category(category_key)
    out = []
    for indicator_key in category.token_order:
        if registry.indicator(indicator_key).is_derived:
            continue
        if not category.members[indicator_key].is_sweepable:
            continue
        if not registry.is_relevant(category_key, indicator_key, context_keys):
            continue
        direction, _ = registry.resolve_direction(
            category_key, indicator_key, context_keys
        )
        if direction != 0:
            out.append(indicator_key)
    return out
