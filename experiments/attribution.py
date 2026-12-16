"""Which indicators drive the shipped model's scores, measured by withholding them."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from core.dataset import collate
from core.encoding import AlternativeInput, encode_set
from core.registry import Registry
from eval.figure_style import (
    GRID, INK, INK_MUTED, INK_SECONDARY, NEGATIVE, NEUTRAL, POSITIVE, SURFACE,
    blues, ink_on, pyplot, title as figure_title,
)

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "tests" / "fixtures" / "snapshot"
CHECKPOINT = ROOT / "serve" / "release" / "model.pt"
OUTPUT = ROOT / "experiments" / "figures"
SUMMARY = "summary.json"
SHAP_RECORD = "shap-agreement.json"
SHAP_COMMAND = "python -m experiments.attribution --shap"


@dataclass(frozen=True)
class Shortlist:
    category_key: str
    alternatives: tuple[AlternativeInput, ...]
    contexts: tuple[str, ...]
    stakeholders: tuple[str, ...]


@dataclass(frozen=True)
class Family:
    key: str
    display_name: str
    sort_order: int


@dataclass(frozen=True)
class Effect:
    """One indicator under one condition, summarised over many alternatives."""

    condition: str
    indicator: str
    importance: float
    direction: float
    alternatives: int

    @property
    def signed(self) -> float:
        return self.importance * self.direction


def _item(registry: Registry, shortlist: Shortlist) -> dict:
    encoded = encode_set(
        registry,
        shortlist.category_key,
        shortlist.alternatives,
        shortlist.contexts,
        shortlist.stakeholders,
    )
    n = len(shortlist.alternatives)
    return {
        "index": 0,
        "channels": encoded.channels,
        "level_slots": encoded.level_slots,
        "indicator_slots": encoded.indicator_slots[0],
        "family_slots": encoded.family_slots[0],
        "category_slot": encoded.category_slot,
        "category_key": shortlist.category_key,
        "stakeholder_slots": encoded.stakeholder_slots,
        "context_slots": encoded.context_slots,
        "pref": np.full(n, np.nan, dtype=np.float32),
        "conf": np.full(n, np.nan, dtype=np.float32),
        "provenance": "control",
    }


@torch.no_grad()
def score_shortlists(
    model,
    registry: Registry,
    shortlists: Sequence[Shortlist],
    device: str = "cpu",
    chunk: int = 512,
) -> list[np.ndarray]:
    model.eval()
    out: list[np.ndarray] = []
    for start in range(0, len(shortlists), chunk):
        window = shortlists[start : start + chunk]
        scores = model(collate([_item(registry, s) for s in window]).to(device)).cpu().numpy()
        out.extend(row[: len(s.alternatives)] for row, s in zip(scores, window))
    return out


def withhold(alternative: AlternativeInput, indicator_key: str) -> AlternativeInput:
    values = {k: v for k, v in alternative.values.items() if k != indicator_key}
    levels = {k: v for k, v in alternative.levels.items() if k != indicator_key}
    return AlternativeInput(key=alternative.key, values=values, levels=levels)


def supplied_indicators(registry: Registry, shortlist: Shortlist) -> list[str]:
    """Indicators some alternative has a value for, excluding derived ones."""
    return [
        key
        for key in registry.category(shortlist.category_key).token_order
        if not registry.indicator(key).is_derived
        and any(key in a.values or key in a.levels for a in shortlist.alternatives)
    ]


def attribute_many(
    model, registry: Registry, shortlists: Sequence[Shortlist], device: str = "cpu"
) -> list[dict[str, np.ndarray]]:
    """Per shortlist and indicator, the score shift from withholding it from every alternative."""
    variants: list[Shortlist] = []
    plan: list[list[str]] = []
    for shortlist in shortlists:
        keys = supplied_indicators(registry, shortlist)
        plan.append(keys)
        variants.append(shortlist)
        variants.extend(
            replace(
                shortlist,
                alternatives=tuple(withhold(a, key) for a in shortlist.alternatives),
            )
            for key in keys
        )

    scores = iter(score_shortlists(model, registry, variants, device))
    results = []
    for keys in plan:
        baseline = next(scores)
        results.append({key: baseline - next(scores) for key in keys})
    return results


def attribution(
    model, registry: Registry, shortlist: Shortlist, device: str = "cpu"
) -> dict[str, np.ndarray]:
    return attribute_many(model, registry, [shortlist], device)[0]


def _comparable(registry: Registry, alternative: AlternativeInput, key: str) -> float | None:
    if key in alternative.levels:
        return registry.indicator(key).level(alternative.levels[key]).normalised_position
    return alternative.values.get(key)


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values))
    for value in np.unique(values):
        tied = values == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return 0.0
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def summarise(
    registry: Registry,
    condition: str,
    shortlists: Sequence[Shortlist],
    attributions: Sequence[dict[str, np.ndarray]],
) -> list[Effect]:
    """Importance is the mean absolute shift; direction, the rank correlation of value and shift."""
    pooled: dict[str, tuple[list[float], list[float]]] = {}
    for shortlist, shifts in zip(shortlists, attributions):
        for key, delta in shifts.items():
            values, deltas = pooled.setdefault(key, ([], []))
            for alternative, shift in zip(shortlist.alternatives, delta):
                value = _comparable(registry, alternative, key)
                if value is not None:
                    values.append(float(value))
                    deltas.append(float(shift))

    return [
        Effect(
            condition=condition,
            indicator=key,
            importance=float(np.mean(np.abs(deltas))),
            direction=rank_correlation(np.array(values), np.array(deltas)),
            alternatives=len(deltas),
        )
        for key, (values, deltas) in pooled.items()
    ]


def effects_by(
    model,
    registry: Registry,
    shortlists: Sequence[Shortlist],
    field: str,
    conditions: Sequence[str],
    device: str = "cpu",
) -> list[Effect]:
    """Re-score every shortlist with ``field`` set to each condition in turn."""
    effects: list[Effect] = []
    for condition in conditions:
        varied = [replace(s, **{field: (condition,)}) for s in shortlists]
        effects.extend(
            summarise(registry, condition, varied, attribute_many(model, registry, varied, device))
        )
    return effects


def load_shortlists(
    snapshot_dir: Path, provenances: Sequence[str] = ("llm", "expert")
) -> list[Shortlist]:
    import pandas as pd

    sets = pd.read_parquet(snapshot_dir / "sets.parquet")
    sets = sets[sets["provenance_key"].isin(provenances)]
    members = pd.read_parquet(snapshot_dir / "members.parquet")
    values = pd.read_parquet(snapshot_dir / "values.parquet")

    products: dict[int, tuple[dict, dict]] = {}
    known = values[values["present"] == 1]
    for product_id, key, number, level in zip(
        known["product_id"], known["indicator_key"], known["value_num"], known["level_key"]
    ):
        numbers, levels = products.setdefault(int(product_id), ({}, {}))
        if isinstance(level, str):
            levels[key] = level
        else:
            numbers[key] = float(number)

    by_set = members.sort_values("position").groupby("set_id")["product_id"].apply(list)
    return [
        Shortlist(
            category_key=row.category_key,
            alternatives=tuple(
                AlternativeInput(f"p{pid}", *products.get(int(pid), ({}, {})))
                for pid in by_set[row.set_id]
            ),
            contexts=tuple(k for k in row.context_keys.split("|") if k),
            stakeholders=tuple(k for k in row.stakeholder_keys.split("|") if k),
        )
        for row in sets.itertuples()
        if row.set_id in by_set.index
    ]


#: With health masked as a veto, the family holds only safety indicators such as fire reaction.
NAMES_WITHOUT_HEALTH = {"health_safety": "Safety"}


def vetoes(registry: Registry) -> dict[str, str]:
    """Indicators with a level the registry declares never selectable, with that level's name."""
    return {
        key: ", ".join(level.display_name for level in indicator.levels if level.is_disqualifying)
        for key, indicator in registry.indicators.items()
        if any(level.is_disqualifying for level in indicator.levels)
    }


def masking_note(registry: Registry, masked: dict[str, str]) -> str:
    if not masked:
        return ""
    return "".join(
        f" {registry.indicator(key).display_name} is masked: {value.lower()} is "
        "declared never selectable, and its effect would swamp every other indicator."
        for key, value in sorted(masked.items())
    )


def shap_samples(shortlists: Sequence[Shortlist], size: int = 60) -> list[dict]:
    rows = [
        {**a.values, **a.levels} for s in shortlists for a in s.alternatives
    ]
    return random.Random(0).sample(rows, min(size, len(rows)))


def _indicator_order(
    registry: Registry, families: dict[str, Family], keys: set[str]
) -> list[str]:
    return sorted(
        keys,
        key=lambda k: (
            families[registry.indicator(k).family_key].sort_order,
            registry.indicator(k).display_name,
        ),
    )


def heatmap(
    registry: Registry,
    families: dict[str, Family],
    effects: Sequence[Effect],
    conditions: Sequence[str],
    labels: dict[str, str],
    title: str,
    subtitle: str,
    path: Path,
    declared: dict[tuple[str, str], int] | None = None,
) -> None:
    plt = pyplot()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    rows = _indicator_order(registry, families, {e.indicator for e in effects})
    grid = np.full((len(rows), len(conditions)), np.nan)
    for effect in effects:
        grid[rows.index(effect.indicator), list(conditions).index(effect.condition)] = effect.signed
    limit = float(np.nanmax(np.abs(grid))) or 1.0

    import textwrap

    width = 4.5 + 1.05 * len(conditions)
    fig, ax = plt.subplots(figsize=(width, 2.4 + 0.26 * len(rows)))
    fig.subplots_adjust(left=2.7 / width, right=1 - 1.5 / width, top=0.86, bottom=0.2)
    cmap = LinearSegmentedColormap.from_list("signed", [NEGATIVE, NEUTRAL, POSITIVE])
    mesh = ax.pcolormesh(
        grid, cmap=cmap, norm=TwoSlopeNorm(0.0, -limit, limit),
        edgecolors=SURFACE, linewidth=2,
    )
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(rows)) + 0.5, [registry.indicator(k).display_name for k in rows])
    ax.set_xticks(
        np.arange(len(conditions)) + 0.5,
        [textwrap.fill(labels[c], 13, break_long_words=False) for c in conditions],
        fontsize=8,
    )
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)

    family_of = [registry.indicator(k).family_key for k in rows]
    for index in range(1, len(rows)):
        if family_of[index] != family_of[index - 1]:
            ax.axhline(index, color=INK_MUTED, linewidth=0.8)

    edge = len(conditions) + 0.2
    start = 0
    for end in range(1, len(rows) + 1):
        if end < len(rows) and family_of[end] == family_of[start]:
            continue
        ax.plot([edge, edge], [start + 0.15, end - 0.15], color=INK_MUTED, linewidth=1, clip_on=False)
        ax.text(
            edge + 0.15, (start + end) / 2, families[family_of[start]].display_name,
            ha="left", va="center", fontsize=8, color=INK_MUTED, clip_on=False,
        )
        start = end

    if declared:
        for (key, condition), sign in declared.items():
            if key in rows and condition in conditions and sign:
                ax.text(
                    list(conditions).index(condition) + 0.5, rows.index(key) + 0.5,
                    "+" if sign > 0 else "−", ha="center", va="center",
                    fontsize=9, color=INK,
                )

    bar = fig.colorbar(
        mesh, cax=fig.add_axes([0.45, 0.06, 0.4, 0.018]), orientation="horizontal",
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label("higher values lower the score  ←   →  higher values raise it", fontsize=8)
    figure_title(fig, title, subtitle)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def family_shares(
    registry: Registry,
    families_by_key: dict[str, Family],
    groups: Sequence[tuple[str, Sequence[Effect], Sequence[str], dict[str, str]]],
    title: str,
    subtitle: str,
    path: Path,
) -> list[dict]:
    plt = pyplot()

    families = sorted(families_by_key, key=lambda k: families_by_key[k].sort_order)
    colours = dict(zip(families, blues(len(families))))
    present = {
        registry.indicator(e.indicator).family_key
        for _, effects, _, _ in groups
        for e in effects
    }
    families = [f for f in families if f in present]
    rows_out: list[dict] = []

    heights = [len(conditions) for _, _, conditions, _ in groups]
    fig, axes = plt.subplots(
        len(groups), 1, figsize=(7.6, 1.6 + 0.3 * sum(heights)),
        gridspec_kw={"height_ratios": heights},
    )
    fig.subplots_adjust(left=0.27, right=0.97, top=0.76, bottom=0.06, hspace=0.35)
    for letter, ax, (heading, effects, conditions, labels) in zip("abc", np.atleast_1d(axes), groups):
        for y, condition in enumerate(conditions):
            totals = {f: 0.0 for f in families}
            for e in effects:
                if e.condition == condition:
                    totals[registry.indicator(e.indicator).family_key] += e.importance
            whole = sum(totals.values()) or 1.0
            left = 0.0
            for family in families:
                share = totals[family] / whole
                rows_out.append({"group": heading, "condition": condition, "family": family, "share": round(share, 4)})
                ax.barh(y, share, left=left, height=0.62, color=colours[family], edgecolor=SURFACE, linewidth=2)
                if share >= 0.09:
                    ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center", fontsize=8,
                            color=ink_on(colours[family]))
                left += share
        ax.set_yticks(range(len(conditions)), [labels[c] for c in conditions])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(f"({letter}) {heading}", loc="left", fontsize=9, color=INK_SECONDARY, pad=4)

    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[f]) for f in families]
    fig.legend(
        handles, [families_by_key[f].display_name for f in families],
        loc="upper left", bbox_to_anchor=(0.01, 0.855), ncol=len(families),
        frameon=False, fontsize=8, handlelength=1.0, columnspacing=1.2,
    )
    figure_title(fig, title, subtitle)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return rows_out


def agreement(pairs: Sequence[dict], title: str, path: Path) -> dict[str, float]:
    """Plot withholding against SHAP with a least-squares line; return the fit and the rank correlation."""
    plt = pyplot()

    x = np.array([p["withholding"] for p in pairs])
    y = np.array([p["shap"] for p in pairs])
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    r2 = 1.0 - float(residual @ residual) / float(((y - y.mean()) ** 2).sum())

    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    fig.subplots_adjust(left=0.15, right=0.96, top=0.92, bottom=0.12)
    ax.axhline(0, color=GRID, linewidth=1, zorder=0)
    ax.axvline(0, color=GRID, linewidth=1, zorder=0)
    ax.scatter(x, y, s=22, color=POSITIVE, edgecolors=SURFACE, linewidths=1, zorder=2)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.plot(xlim, [slope * end + intercept for end in xlim], color=POSITIVE, linewidth=0.8,
            linestyle=(0, (4, 3)), zorder=1)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    sign = "+" if intercept >= 0 else "−"
    _label_below_line(
        fig, ax, np.column_stack([x, y]), slope, intercept,
        f"y = {slope:.2f}x {sign} {abs(intercept):.3f},  R² = {r2:.2f}",
    )
    ax.set_xlabel("Shift in score when the indicator is withheld")
    ax.set_ylabel("SHAP contribution")
    ax.tick_params(length=0)
    figure_title(fig, title)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return {
        "rank_correlation": rank_correlation(x, y),
        "r2": r2, "slope": float(slope), "intercept": float(intercept),
    }


def _label_below_line(fig, ax, points: np.ndarray, slope: float, intercept: float, text: str) -> None:
    """Write the label just below the line, at the first spot from its upper end that covers no point."""
    renderer = fig.canvas.get_renderer()
    shown = ax.transData.transform(points)
    x0, x1 = ax.get_xlim()
    for share in np.linspace(0.95, 0.05, 19):
        anchor = x0 + share * (x1 - x0)
        label = ax.annotate(text, (anchor, slope * anchor + intercept), xytext=(4, -4),
                            textcoords="offset points", va="top", color=INK_SECONDARY)
        box = label.get_window_extent(renderer).padded(5)
        inside = ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
        if inside and not any(box.contains(px, py) for px, py in shown):
            return
        label.remove()


def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _effect_rows(registry: Registry, effects: Sequence[Effect]) -> list[dict]:
    return [
        {
            "condition": e.condition,
            "indicator": e.indicator,
            "family": registry.indicator(e.indicator).family_key,
            "importance": round(e.importance, 5),
            "direction": round(e.direction, 3),
            "signed": round(e.signed, 5),
            "alternatives": e.alternatives,
        }
        for e in effects
    ]


def family_table(checkpoint: Path) -> dict[str, Family]:
    """Family names and order, read from the checkpoint's registry blob."""
    import yaml

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    rows = yaml.safe_load(payload["registry_blob"])["indicator_family"]
    return {
        row["key"]: Family(row["key"], row["display_name"], int(row["sort_order"]))
        for row in rows
    }


def _relative(path: Path) -> str:
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def run(
    checkpoint: Path = CHECKPOINT,
    snapshot_dir: Path = SNAPSHOT,
    out: Path = OUTPUT,
    sets: int = 300,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """The withholding figures; promotion runs this."""
    from model import checkpoint as checkpoint_module
    from serve.release import digest

    model, meta, _ = checkpoint_module.load(checkpoint, device=device)
    registry = checkpoint_module.load_registry(checkpoint)
    families = family_table(checkpoint)
    everything = load_shortlists(Path(snapshot_dir))
    masked = vetoes(registry)
    note = masking_note(registry, masked)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "checkpoint": _relative(checkpoint),
        "model_sha256": digest(Path(checkpoint)),
        "registry_version": meta.registry_version,
        "snapshot": _relative(snapshot_dir),
        "seed": seed,
        "masked": masked,
        "categories": {},
    }

    for category_key in sorted({s.category_key for s in everything}):
        pool = [s for s in everything if s.category_key == category_key]
        chosen = random.Random(seed).sample(pool, min(sets, len(pool)))
        category = registry.category(category_key)
        contexts = list(category.context_presentation)
        stakeholders = sorted(registry.stakeholders)
        context_names = {k: shown.display_name for k, shown in category.context_presentation.items()}
        stakeholder_names = {k: registry.stakeholders[k].display_name for k in stakeholders}
        basis = f"{len(chosen)} test shortlists labelled by a language model or an expert"

        by_context = effects_by(model, registry, chosen, "contexts", contexts, device)
        by_stakeholder = effects_by(model, registry, chosen, "stakeholders", stakeholders, device)
        _write_csv(out / f"{category_key}-by-context.csv", _effect_rows(registry, by_context))
        _write_csv(out / f"{category_key}-by-stakeholder.csv", _effect_rows(registry, by_stakeholder))

        shown_by_context = [e for e in by_context if e.indicator not in masked]
        shown_by_stakeholder = [e for e in by_stakeholder if e.indicator not in masked]
        declared = {
            (key, context): int(np.sign(registry.resolve_direction(category_key, key, [context])[0]))
            for key in category.token_order
            for context in contexts
            if registry.is_relevant(category_key, key, [context])
        }
        heatmap(
            registry, families, shown_by_context, contexts, context_names,
            "What each indicator does to the score, by context",
            f"Colour: importance times learned direction, over {basis}. "
            "+ and − mark the direction the registry declares." + note,
            out / f"{category_key}-by-context.png", declared,
        )
        heatmap(
            registry, families, shown_by_stakeholder, stakeholders, stakeholder_names,
            "What each indicator does to the score, by stakeholder",
            f"Colour: importance times learned direction, over {basis}." + note,
            out / f"{category_key}-by-stakeholder.png",
        )
        shares = family_shares(
            registry,
            {key: replace(family, display_name=NAMES_WITHOUT_HEALTH.get(key, family.display_name))
             for key, family in families.items()},
            [
                ("By context", shown_by_context, contexts, context_names),
                ("By stakeholder", shown_by_stakeholder, stakeholders, stakeholder_names),
            ],
            "Share of the score each indicator family accounts for",
            f"Mean absolute shift when withheld, summed per family, over {basis}."
            " Health is left out in every category: its hazardous level is a veto.",
            out / f"{category_key}-family-share.png",
        )
        _write_csv(out / f"{category_key}-family-share.csv", shares)

        report["categories"][category_key] = {"shortlists": len(chosen)}

    (out / SUMMARY).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_shap(
    checkpoint: Path = CHECKPOINT,
    snapshot_dir: Path = SNAPSHOT,
    out: Path = OUTPUT,
    sets: int = 300,
    explained: int = 30,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """Withholding against SHAP, run on request, recorded with the model it describes."""
    from datetime import date

    from model import checkpoint as checkpoint_module
    from serve.release import digest

    model, meta, _ = checkpoint_module.load(checkpoint, device=device)
    registry = checkpoint_module.load_registry(checkpoint)
    everything = load_shortlists(Path(snapshot_dir))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    record: dict = {
        "model_sha256": digest(Path(checkpoint)),
        "registry_version": meta.registry_version,
        "computed": date.today().isoformat(),
        "categories": {},
    }
    for category_key in sorted({s.category_key for s in everything}):
        pool = [s for s in everything if s.category_key == category_key]
        chosen = random.Random(seed).sample(pool, min(sets, len(pool)))
        record["categories"][category_key] = _shap_agreement(
            model, registry, checkpoint, chosen, explained, seed, device, out, category_key,
        )
    (out / SHAP_RECORD).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def shap_status(checkpoint: Path = CHECKPOINT, out: Path = OUTPUT) -> str:
    """Whether the SHAP figures describe this model."""
    from serve.release import digest

    path = Path(out) / SHAP_RECORD
    if not path.exists():
        return f"SHAP figures: none yet; {SHAP_COMMAND}"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["model_sha256"] == digest(Path(checkpoint)):
        return f"SHAP figures: match this model (computed {record['computed']})"
    return (
        f"SHAP figures: from an older model (computed {record['computed']}, registry "
        f"{record['registry_version']}); {SHAP_COMMAND} to refresh, about 30 minutes"
    )


_worker: dict = {}


def _load_worker(checkpoint: Path, device: str) -> None:
    from model import checkpoint as checkpoint_module

    torch.set_num_threads(1)
    _worker["model"] = checkpoint_module.load(checkpoint, device=device)[0]
    _worker["registry"] = checkpoint_module.load_registry(checkpoint)
    _worker["device"] = device


def _explain(job: tuple) -> list[dict]:
    from experiments import shap_slices

    number, category_key, shortlist, target, background = job
    np.random.seed(number)  # KernelExplainer samples coalitions from numpy's global generator
    return shap_slices.explain(
        _worker["model"], _worker["registry"], category_key, shortlist.alternatives, target,
        shortlist.contexts, shortlist.stakeholders,
        background_samples=background, background_origin="test fold", device=_worker["device"],
    )["indicators"]


def _shap_agreement(
    model, registry, checkpoint, chosen, count, seed, device, out, category_key
) -> dict[str, float]:
    from concurrent.futures import ProcessPoolExecutor

    rng = random.Random(seed)
    background = shap_samples(chosen)
    picked = [(s, rng.randrange(len(s.alternatives))) for s in rng.sample(chosen, min(count, len(chosen)))]
    jobs = [(number, category_key, s, target, background) for number, (s, target) in enumerate(picked)]
    with ProcessPoolExecutor(os.cpu_count(), initializer=_load_worker, initargs=(checkpoint, device)) as pool:
        explanations = list(pool.map(_explain, jobs))
    pairs: list[dict] = []
    for (shortlist, target), explained in zip(picked, explanations):
        withheld = attribution(model, registry, shortlist, device)
        for entry in explained:
            if entry["indicator"] in withheld:
                pairs.append({
                    "indicator": entry["indicator"],
                    "withholding": round(float(withheld[entry["indicator"]][target]), 5),
                    "shap": entry["contribution"],
                })
    _write_csv(out / f"{category_key}-shap-agreement.csv", pairs)
    return agreement(pairs, "Withholding compared with SHAP", out / f"{category_key}-shap-agreement.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--sets", type=int, default=300, help="shortlists sampled per category")
    parser.add_argument("--shap", action="store_true", help="only the SHAP comparison, about 30 minutes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.shap:
        report = run_shap(args.checkpoint, args.snapshot, args.out, args.sets, seed=args.seed, device=args.device)
    else:
        report = run(args.checkpoint, args.snapshot, args.out, args.sets, args.seed, args.device)
    print(json.dumps(report, indent=2))
    print(f"figures and tables in {args.out}")
    print(shap_status(args.checkpoint, args.out))


if __name__ == "__main__":
    main()
