"""The manuscript's figures, drawn at the text width into docs/figures as fig1 to fig8: PNG at 600 dpi, PDF, and SVG for Word."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from experiments import validation
from eval.figure_style import GRID, INK, INK_MUTED, INK_SECONDARY, NEGATIVE, NEUTRAL, POSITIVE, POSITIVE_TINT, SURFACE, blues, pyplot

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / "figures"
RELEASE_MANIFEST = ROOT / "serve" / "release" / "manifest.json"
PAPER_FIGURES = ROOT / "docs" / "figures"
SCREENSHOTS = ROOT / "media"
RUNS = ROOT / "runs"
PRECURSOR_STUDY = sorted(RUNS.glob("generic-vs-precursor-*/comparison.json"))[-1]
TEST_FRACTION = 0.15
FIRST_LABELLED_RUN = "baseline-20261116T144421Z"  # earlier runs used a prototype facade corpus (docs/PLAN.md section 10)
NEW_CATEGORIES = (("facade_system", "Facade system"), ("indoor_partition", "Indoor partition"))
EFFECT_CATEGORIES = (("concrete", "Concrete"), ("facade_system", "Facade system"), ("indoor_partition", "Indoor partition"))

KEPT, ELSEWHERE, DROPPED = "Kept", "Assigned elsewhere", "Dropped"
#: Pilot decisions, recorded in docs/CONTEXTS.md section 4 and docs/PARTITIONS.md section 8.3.
PILOTS = {
    "Facade system": ("context-influence.csv", {
        "cold_winter": ("Cold winter", KEPT), "hot_summer": ("Hot summer", KEPT), "noisy": ("Noisy site", KEPT),
        "wildfire": ("Wildfire edge", KEPT), "seismic": ("Seismic zone", KEPT), "high_rise": ("High rise", KEPT),
        "tight_thickness": ("No room outwards", KEPT), "limited_support": ("Limited support", ELSEWHERE),
        "carbon_regulated": ("Embodied-carbon limit", ELSEWHERE), "retrofit": ("Retrofit", ELSEWHERE),
        "school_healthcare": ("School or healthcare", DROPPED), "office": ("Office", DROPPED),
        "occupied_works": ("Occupied renovation", DROPPED),
    }),
    "Indoor partition": ("partition-context-influence.csv", {
        "unit_separation": ("Separates two units", KEPT), "noisy_neighbour": ("Next to a noisy room", KEPT),
        "unheated_neighbour": ("Next to an unheated space", KEPT), "heavy_use": ("Rooms in hard use", KEPT),
        "hot_summer": ("Hot summer", KEPT), "limited_support": ("Light or existing floor", KEPT),
        "seismic": ("Seismic zone", KEPT), "tight_plan": ("Small floor plan", DROPPED),
        "cold_winter": ("Cold winter", DROPPED), "occupied_renovation": ("Occupied renovation", DROPPED),
        "high_rise": ("High rise", DROPPED),
    }),
}
PAGE_WIDTH_IN = 8504 / 1440
LEARNED_FILL = POSITIVE_TINT
WHITE = SURFACE


def box(ax, x, y, w, h, heading="", lines=(), fill=NEUTRAL, edge=INK_SECONDARY, size=8.5):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", linewidth=0.8,
        facecolor=fill, edgecolor=edge,
    ))
    text = "\n".join(lines)
    if heading:
        ax.text(x + w / 2, y + h - 0.12, heading, ha="center", va="top", fontsize=size, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.42, text, ha="center", va="top", fontsize=size - 1, color=INK_SECONDARY,
                linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size - 1, color=INK_SECONDARY,
                linespacing=1.35)


def arrow(ax, start, end, label="", style="-|>", colour=INK_SECONDARY, rad=0.0, label_offset=(0.0, 0.0), dashed=False):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=9, linewidth=0.8, color=colour,
        connectionstyle=f"arc3,rad={rad}", linestyle="--" if dashed else "-", shrinkA=1, shrinkB=1,
    ))
    if label:
        mid = ((start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1])
        ax.text(*mid, label, ha="center", va="center", fontsize=7, color=INK_MUTED, style="italic",
                backgroundcolor=WHITE)


def canvas(plt, width, height, bottom=0.0):
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH_IN, PAGE_WIDTH_IN * (height - bottom) / width))
    ax.set_xlim(0, width)
    ax.set_ylim(bottom, height)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def method_figure(plt):
    fig, ax = canvas(plt, 13.5, 4.15)
    steps = [
        ("1. Category", ("Functional unit", "Indicators, directions", "and reference ranges", "Stakeholders"),
         "Governing standards,\nEN 15804+A2"),
        ("2. Contexts", ("Long list, screening", "Prevalence", "Influence pilot", "Expert review"),
         "Building codes,\nframeworks, literature"),
        ("3. Data set", ("Products from EPDs", "Shortlists with gaps", "Control, language-", "model and expert labels"),
         "EPD registries,\ncost databases"),
        ("4. Training", ("One model for", "every category", "Source-weighted loss"), ""),
        ("5. Evaluation", ("Metrics, assertions", "Precursor comparison", "Expert validation", "Regression gate"), ""),
    ]
    width, height, gap, base = 2.5, 1.7, 0.22, 1.25
    for index, (heading, lines, sources) in enumerate(steps):
        x = 0.05 + index * (width + gap)
        learned = index == 3
        box(ax, x, base, width, height, heading, lines, fill=LEARNED_FILL if learned else NEUTRAL,
            edge=POSITIVE if learned else INK_SECONDARY, size=8.5)
        if index:
            arrow(ax, (x - gap, base + height / 2), (x, base + height / 2))
        if sources:
            ax.text(x + width / 2, base - 0.2, sources, ha="center", va="top", fontsize=7.5, color=INK_MUTED,
                    style="italic", linespacing=1.3)

    registry_y = base + height + 0.55
    ax.add_patch(FancyBboxPatch((0.05, registry_y), 5 * width + 4 * gap, 0.5,
                                boxstyle="round,pad=0,rounding_size=0.08", linewidth=0.8,
                                facecolor=WHITE, edgecolor=INK_SECONDARY))
    ax.text(0.05 + (5 * width + 4 * gap) / 2, registry_y + 0.25, "Registry: declared domain knowledge, read by every step",
            ha="center", va="center", fontsize=8, color=INK)
    for index in range(5):
        x = 0.05 + index * (width + gap) + width / 2
        if index < 2:
            arrow(ax, (x, base + height), (x, registry_y))
        else:
            arrow(ax, (x, registry_y), (x, base + height))

    third = 0.05 + 2 * (width + gap) + width - 0.2
    fifth = 0.05 + 4 * (width + gap) + width / 2
    loop_y = 0.3
    ax.plot([fifth, fifth, third], [base, loop_y, loop_y], color=INK_SECONDARY, linewidth=0.8, linestyle="--")
    arrow(ax, (third, loop_y), (third, base), dashed=True)
    ax.text((third + fifth) / 2, loop_y, "labelling rounds until error levels off", ha="center", va="center",
            fontsize=7.5, color=INK_MUTED, style="italic", backgroundcolor=WHITE)
    return fig


def stack(ax, x, y, w, h, depth=2, offset=0.09, **kwargs):
    for layer in range(depth, 0, -1):
        ax.add_patch(FancyBboxPatch((x + layer * offset, y + layer * offset), w, h,
                                    boxstyle="round,pad=0,rounding_size=0.06", linewidth=0.6,
                                    facecolor=kwargs.get("fill", NEUTRAL), edgecolor=INK_MUTED))
    box(ax, x, y, w, h, **kwargs)


def architecture_figure(plt):
    fig, ax = canvas(plt, 13.4, 6.4, bottom=0.6)
    top = 3.0

    token_x, token_w, token_h = 0.2, 2.6, 2.7
    stack(ax, token_x, top, token_w, token_h, heading="Indicator tokens",
          lines=("one per indicator", "of the category,", "for each alternative", "", "identity: family", "+ indicator", "+ level",
                 "+ numeric channels"))

    encoder_x = 3.35
    stack(ax, encoder_x, top, 2.3, token_h, heading="Encoder", lines=("self-attention", "among an alternative's", "tokens", "",
                                                                       "pooling with a", "conditioned query"),
          fill=LEARNED_FILL, edge=POSITIVE)
    arrow(ax, (token_x + token_w, top + token_h / 2), (encoder_x, top + token_h / 2))

    embeddings_x = 6.2
    for slot, label in enumerate(("$a_1$", "$a_2$", "...", "$a_n$")):
        y = top + token_h - 0.55 - slot * 0.6
        if label != "...":
            ax.add_patch(FancyBboxPatch((embeddings_x, y), 0.6, 0.42, boxstyle="round,pad=0,rounding_size=0.05",
                                        linewidth=0.6, facecolor=WHITE, edgecolor=INK_SECONDARY))
        ax.text(embeddings_x + 0.3, y + 0.21, label, ha="center", va="center", fontsize=8, color=INK)
    arrow(ax, (encoder_x + 2.3 + 0.18, top + token_h / 2), (embeddings_x, top + token_h / 2))

    comparator_x = 7.35
    box(ax, comparator_x, top, 2.3, token_h, heading="Comparator",
        lines=("self-attention", "across the alternatives", "of the shortlist", "", "sees no indicator:", "shared by every",
               "category"), fill=LEARNED_FILL, edge=POSITIVE)
    arrow(ax, (embeddings_x + 0.6, top + token_h / 2), (comparator_x, top + token_h / 2))

    head_x = 10.2
    box(ax, head_x, top, 1.9, token_h, heading="Scoring head",
        lines=("alternative", "+ shortlist mean", "+ conditioning", "", "sigmoid"), fill=LEARNED_FILL, edge=POSITIVE)
    arrow(ax, (comparator_x + 2.3, top + token_h / 2), (head_x, top + token_h / 2))

    ax.text(12.75, top + token_h / 2, "$s_1, \\ldots, s_n$\nin [0, 1]", ha="center", va="center", fontsize=8.5, color=INK)
    arrow(ax, (head_x + 1.9, top + token_h / 2), (12.25, top + token_h / 2))

    conditioning_y = 0.75
    box(ax, 4.6, conditioning_y, 5.0, 1.25, heading="Conditioning",
        lines=("category, mean of stakeholders, mean of contexts", "embedded and projected"), fill=LEARNED_FILL, edge=POSITIVE)
    for x in (encoder_x + 1.15, comparator_x + 1.15, head_x + 0.95):
        arrow(ax, (min(max(x, 4.75), 9.45), conditioning_y + 1.25), (x, top))

    box(ax, 0.2, conditioning_y, 3.6, 1.25, heading="Registry",
        lines=("active contexts set relevance,", "direction and strength"))
    arrow(ax, (0.2 + 1.8, conditioning_y + 1.25), (token_x + token_w / 2, top), label="context channels",
          label_offset=(0.0, 0.0))

    ax.text(0.2, 6.15, "Shortlist of 2 to 5 alternatives under contexts and stakeholders", fontsize=8, color=INK_SECONDARY,
            va="center", style="italic")
    return fig


def pilot_rows(filename: str, names: dict) -> list[tuple[str, str, float, float, float]]:
    with open(OUTPUT / filename, encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("reference", "baseline") == "baseline"]
    return sorted(
        ((*names[row["context"]], float(row["discordance"]), float(row["discordance_low"]),
          float(row["discordance_high"])) for row in rows),
        key=lambda row: row[2],
    )


def context_pilot_figure(plt):
    styles = {
        KEPT: dict(color=POSITIVE, markerfacecolor=POSITIVE),
        ELSEWHERE: dict(color=POSITIVE, markerfacecolor=SURFACE),
        DROPPED: dict(color=INK_MUTED, markerfacecolor=SURFACE),
    }
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 3.1), sharex=True)
    for letter, ax, (category, (filename, names)) in zip("abc", axes, PILOTS.items()):
        rows = pilot_rows(filename, names)
        for position, (label, status, value, low, high) in enumerate(rows):
            style = styles[status]
            ax.plot([low, high], [position, position], color=style["color"], linewidth=1.0)
            ax.plot(value, position, "o", markersize=4.2, markeredgewidth=1.0, markeredgecolor=style["color"],
                    markerfacecolor=style["markerfacecolor"])
        ax.set_yticks(range(len(rows)), [row[0] for row in rows], fontsize=8)
        ax.tick_params(axis="y", length=0)
        ax.axvline(0, color=INK_MUTED, linewidth=0.7)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_title(f"({letter}) {category}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Excess pair discordance", fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
    handles = [Line2D([], [], marker="o", linestyle="-", linewidth=1.0, markersize=4.2, markeredgecolor=style["color"],
                      color=style["color"], markerfacecolor=style["markerfacecolor"], label=status)
               for status, style in styles.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    return fig


def shipped_history() -> list[dict]:
    run = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8"))["run"]
    return json.loads((ROOT / "runs" / run / "history.json").read_text(encoding="utf-8"))


def training_figure(plt):
    history = shipped_history()
    epochs = [entry["epoch"] for entry in history]
    fig, (overall, by_source) = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 2.6))
    training, validation = blues(2)
    overall.plot(epochs, [entry["train_loss"] for entry in history], color=training, linewidth=1.2, label="Training")
    overall.plot(epochs, [entry["val_loss"] for entry in history], color=validation, linewidth=1.2, label="Validation")
    overall.set_ylabel("Loss", fontsize=8)
    overall.set_title("(a) Total loss", fontsize=9, loc="left", color=INK)
    sources = (("control", "Control"), ("llm", "Language model"), ("expert", "Expert"))
    finals = {key: history[-1]["by_provenance"][key] for key, _ in sources}
    for colour, (key, label) in zip(blues(len(sources)), sources):
        losses = [entry["by_provenance"][key] for entry in history]
        by_source.plot(epochs, losses, color=colour, linewidth=1.2)
        crowded_above = any(finals[key] < other < 2 * finals[key] for other in finals.values())
        by_source.text(epochs[-1], losses[-1] / 1.3 if crowded_above else losses[-1] * 1.3, label, color=INK,
                       fontsize=8, ha="right", va="top" if crowded_above else "bottom")
    by_source.set_yscale("log")
    by_source.set_ylabel("Training pointwise loss", fontsize=8)
    by_source.set_title("(b) By label source", fontsize=9, loc="left", color=INK)
    for ax in (overall, by_source):
        ax.set_xlabel("Epoch", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    overall.legend(frameon=False, fontsize=8)
    fig.tight_layout(w_pad=2.0)
    return fig


def labelling_history() -> list[dict]:
    """Language-model test strata per category, for each run from the first facade labels to the last before expert labels."""
    history = []
    for run in sorted(RUNS.glob("baseline-*")):
        metrics = run / "metrics.json"
        if run.name < FIRST_LABELLED_RUN or not metrics.exists():
            continue
        strata = json.loads(metrics.read_text(encoding="utf-8"))["stratified"].get("category_provenance", {})
        if "facade_system/expert" in strata:
            break
        history.append({key.split("/")[0]: strata[key] for key in strata if key.endswith("/llm")})
    return history


def labels_of(stratum: dict) -> int:
    return round(stratum["n_sets"] / TEST_FRACTION / 100) * 100


def _error_bars(ax, points: dict, colour: str, label: str) -> None:
    x = sorted(points)
    ax.errorbar(x, [points[n]["gap_fidelity"] for n in x], yerr=[1.96 * points[n]["gap_fidelity_se"] for n in x],
                color=colour, marker="o", markersize=3, linewidth=1.2, capsize=2, label=label)


def learning_figure(plt):
    """(a) Each new category's language-model test error as labels were added; (b) concrete's on its fixed fold."""
    history = labelling_history()
    fig, (curves, concrete) = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 2.6))
    for colour, (key, name) in zip(blues(2), NEW_CATEGORIES):
        first = {}
        for entry in history:
            if key in entry:
                first.setdefault(labels_of(entry[key]), entry[key])
        _error_bars(curves, first, colour, name)
    curves.set_xlabel("Language-model labels in the category", fontsize=8)
    curves.set_ylabel("Gap fidelity", fontsize=8)
    curves.set_title("(a) Facade systems and indoor partitions", fontsize=9, loc="left", color=INK)

    reference = json.loads(PRECURSOR_STUDY.read_text(encoding="utf-8"))["llm"]["generic_concrete"]
    points = {}
    for entry in history:
        points.setdefault(sum(labels_of(entry[key]) for key, _ in NEW_CATEGORIES if key in entry), entry["concrete"])
    _error_bars(concrete, points, blues(2)[0], "Trained with the new categories")
    concrete.axhline(sum(seed["gap"] for seed in reference.values()) / len(reference),
                     color=INK_SECONDARY, linewidth=0.8, linestyle="--", label="Trained on concrete alone")
    concrete.set_xlabel("Language-model labels in the new categories", fontsize=8)
    concrete.set_ylabel("Gap fidelity", fontsize=8)
    concrete.set_title("(b) Concrete", fontsize=9, loc="left", color=INK)
    for ax in (curves, concrete):
        ax.legend(frameon=False, fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.0)
    return fig


def effects_figure(plt):
    """Indicator effects by context for each category, from the shipped model's attribution run, on one colour scale."""
    import textwrap

    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    from experiments import attribution
    from model import checkpoint as checkpoint_module

    registry = checkpoint_module.load_registry(attribution.CHECKPOINT)
    families = attribution.family_table(attribution.CHECKPOINT)
    masked = attribution.vetoes(registry)
    panels = []
    for key, name in EFFECT_CATEGORIES:
        rows = [r for r in csv.DictReader((OUTPUT / f"{key}-by-context.csv").open(encoding="utf-8")) if r["indicator"] not in masked]
        category = registry.category(key)
        conditions = list(category.context_presentation)
        indicators = attribution._indicator_order(registry, families, {r["indicator"] for r in rows})
        grid = np.full((len(indicators), len(conditions)), np.nan)
        for row in rows:
            grid[indicators.index(row["indicator"]), conditions.index(row["condition"])] = float(row["signed"])
        declared = {
            (k, c): registry.resolve_direction(key, k, [c])[0]
            for k in indicators for c in conditions if registry.is_relevant(key, k, [c])
        }
        labels = [category.context_presentation[c].display_name for c in conditions]
        panels.append((name, indicators, conditions, labels, grid, declared))
    limit = max(float(np.nanmax(np.abs(grid))) for *_, grid, _ in panels)
    heights = [len(indicators) + 4.2 for _, indicators, *_ in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(PAGE_WIDTH_IN, 0.142 * sum(heights) + 0.5),
                             gridspec_kw={"height_ratios": heights})
    cmap = LinearSegmentedColormap.from_list("signed", [NEGATIVE, NEUTRAL, POSITIVE])
    norm = TwoSlopeNorm(0.0, -limit, limit)
    for letter, ax, (name, indicators, conditions, labels, grid, declared) in zip("abc", axes, panels):
        mesh = ax.pcolormesh(grid, cmap=cmap, norm=norm, edgecolors=SURFACE, linewidth=1.2)
        ax.invert_yaxis()
        ax.set_yticks(np.arange(len(indicators)) + 0.5, [registry.indicator(k).display_name for k in indicators], fontsize=7)
        ax.set_xticks(np.arange(len(conditions)) + 0.5,
                      [textwrap.fill(label, 11, break_long_words=False) for label in labels], fontsize=6.5)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        family_of = [registry.indicator(k).family_key for k in indicators]
        for index in range(1, len(indicators)):
            if family_of[index] != family_of[index - 1]:
                ax.axhline(index, color=INK_MUTED, linewidth=0.6)
        for (k, c), sign in declared.items():
            if sign:
                ax.text(conditions.index(c) + 0.5, indicators.index(k) + 0.5, "+" if sign > 0 else "\u2212",
                        ha="center", va="center", fontsize=7, color=INK)
        ax.set_title(f"({letter}) {name}", fontsize=9, loc="left", color=INK)
    fig.tight_layout(h_pad=0.6, rect=(0, 0.05, 1, 1))
    bar = fig.colorbar(mesh, cax=fig.add_axes([0.35, 0.018, 0.4, 0.012]), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=7)
    bar.set_label("Higher values lower the score  \u2190   \u2192  higher values raise it", fontsize=7)
    return fig


def interface_figure(plt):
    """The comparison page as the README screenshots show it: the set-up and shortlist, then the result."""
    panels = (("inputs.png", "(a) Set-up and shortlist"), ("ranking-by-application.png", "(b) Result and ranking by situation"))
    images = [plt.imread(SCREENSHOTS / name) for name, _ in panels]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 3.2), width_ratios=[i.shape[1] / i.shape[0] for i in images])
    for ax, image, (_, title) in zip(axes, images, panels):
        ax.imshow(image, interpolation="lanczos")
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.axis("off")
    fig.tight_layout(w_pad=1.0)
    return fig


def main() -> None:
    plt = pyplot()
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    drawings = (
        ("fig1", method_figure),
        ("fig2", architecture_figure),
        ("fig3", context_pilot_figure),
        ("fig4", training_figure),
        ("fig5", learning_figure),
        ("fig6", effects_figure),
        ("fig7", validation.figure),
        ("fig8", interface_figure),
    )
    for name, draw in drawings:
        fig = draw(plt)
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(PAPER_FIGURES / f"{name}.{suffix}", dpi=600, facecolor=WHITE)
        plt.close(fig)
        print(PAPER_FIGURES / f"{name}.png")


if __name__ == "__main__":
    main()
