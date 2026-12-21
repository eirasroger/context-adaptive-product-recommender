"""The manuscript's figures, drawn at the text width into docs/figures as fig1 to fig8: PNG at 600 dpi, PDF, and SVG for Word."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from experiments import validation
from eval.figure_style import BLUES, GRID, INK, INK_MUTED, INK_SECONDARY, NEGATIVE, NEUTRAL, POSITIVE, POSITIVE_TINT, SURFACE, blues, pyplot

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


METHOD_STEPS = (
    ("Category", ("Functional unit", "Indicators and ranges", "Stakeholders"), "Governing standards,\nEN 15804+A2"),
    ("Contexts", ("Long list, screening", "Prevalence, pilot", "Expert review"), "Codes, frameworks,\nliterature"),
    ("Data set", ("Products from EPDs", "Shortlists with gaps", "Three label sources"), "EPD registries,\ncost databases"),
    ("Training", ("One joint model", "Source-weighted loss"), ""),
    ("Evaluation", ("Metrics, assertions", "Precursor comparison", "Expert validation", "Regression gate"), ""),
)


def method_figure(plt):
    fig, ax = canvas(plt, 13.5, 4.2, bottom=0.1)
    spacing, first = 2.7, 1.35
    xs = [first + index * spacing for index in range(len(METHOD_STEPS))]
    line_y, radius = 2.85, 0.28
    band_y, band_h = 3.6, 0.42

    block(ax, 0.1, band_y, 13.3, band_h, fill=NEUTRAL, edge=INK_MUTED)
    label(ax, 6.75, band_y + band_h / 2, "Registry", fontweight="bold")

    for index, (x, (title, items, sources)) in enumerate(zip(xs, METHOD_STEPS)):
        learned = title == "Training"
        ax.add_patch(Circle((x, line_y), radius, facecolor=LEARNED_FILL if learned else WHITE,
                            edgecolor=POSITIVE if learned else INK_SECONDARY, linewidth=0.9, zorder=3))
        label(ax, x, line_y, str(index + 1), size=9, fontweight="bold", colour=POSITIVE if learned else INK)
        if index:
            arrow(ax, (xs[index - 1] + radius, line_y), (x - radius, line_y))
        if index < 2:
            arrow(ax, (x, line_y + radius), (x, band_y))
        else:
            arrow(ax, (x, band_y), (x, line_y + radius))
        label(ax, x, 2.32, title, fontweight="bold")
        for row, item in enumerate(items):
            label(ax, x, 2.03 - row * 0.25, item, size=7.5, colour=INK_SECONDARY)
        if sources:
            label(ax, x, 1.28, sources, size=7, colour=INK_MUTED, style="italic", va="top", linespacing=1.2)

    loop_y, dashes = 0.38, (0, (3, 2))
    ax.plot([xs[4], xs[4], xs[2]], [1.08, loop_y, loop_y], color=INK_MUTED, linewidth=0.8, linestyle=dashes)
    arrow(ax, (xs[2], loop_y), (xs[2], 0.74), colour=INK_MUTED, dashed=True)
    label(ax, xs[3], loop_y, "labelling rounds until test error levels off", size=7,
          colour=INK_MUTED, style="italic", backgroundcolor=WHITE)
    return fig


FAMILIES = ("Environmental impact", "Circularity", "Life-cycle cost", "Health", "Technical performance")
TOKEN_FAMILIES = (0, 0, 1, 1, 2, 3, 4, 4)
DECLARED_EDGE = INK_MUTED


def block(ax, x, y, w, h, fill=LEARNED_FILL, edge=POSITIVE, dashed=False, radius=0.08, linewidth=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", linewidth=linewidth,
                                facecolor=fill, edgecolor=edge, linestyle=(0, (2.5, 1.5)) if dashed else "-"))


def token(ax, x, y, size, family, missing=False):
    if missing:
        block(ax, x, y, size, size, fill=WHITE, edge=INK_MUTED, dashed=True, radius=0.03, linewidth=0.6)
    else:
        colour = BLUES[family]
        block(ax, x, y, size, size, fill=colour, edge=BLUES[0] if family == 4 else colour, radius=0.03, linewidth=0.6)


def label(ax, x, y, text, size=8.5, colour=INK, **kwargs):
    ax.text(x, y, text, ha=kwargs.pop("ha", "center"), va=kwargs.pop("va", "center"), fontsize=size, color=colour,
            **kwargs)


def vdots(ax, x, y):
    label(ax, x, y, r"$\vdots$", size=10, colour=INK_MUTED)


def link(ax, start, end, rad, colour=POSITIVE):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-", connectionstyle=f"arc3,rad={rad}", linewidth=0.55,
                                 color=colour, alpha=0.7, shrinkA=0, shrinkB=0, zorder=2))


def node(ax, x, y, radius=0.05, colour=POSITIVE):
    ax.add_patch(Circle((x, y), radius, facecolor=WHITE, edgecolor=colour, linewidth=0.7, zorder=3))


def strip(ax, x, y, cells, fill, cell=0.14, gap=0.03, height=0.26):
    for k in range(cells):
        block(ax, x + k * (cell + gap), y - height / 2, cell, height, fill=fill, edge=fill, radius=0.02)
    return x + cells * (cell + gap) - gap


def legend_row(fig, ax, entries, centre, y, swatch_w, size=7.5, gap=0.12, spacing=0.5):
    """Swatches with their names in one row, centred, spaced by the rendered width of each name."""
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    widths = []
    for _, name in entries:
        probe = ax.text(0, 0, name, fontsize=size)
        box = probe.get_window_extent(renderer)
        widths.append(to_data.transform((box.x1, 0))[0] - to_data.transform((box.x0, 0))[0])
        probe.remove()
    total = sum(swatch_w + gap + width for width in widths) + spacing * (len(entries) - 1)
    x = centre - total / 2
    for (draw, name), width in zip(entries, widths):
        draw(x, y)
        label(ax, x + swatch_w + gap, y, name, size=size, colour=INK_SECONDARY, ha="left")
        x += swatch_w + gap + width + spacing


def architecture_figure(plt):
    fig, ax = canvas(plt, 12.6, 5.65, bottom=-0.12)
    rows = (4.55, 3.8, 2.85)
    dots_y = 3.35
    heading_y = 5.38
    top, bottom = 5.0, 2.15
    cell, step = 0.17, 0.215
    missing = (1, 5)

    grid_x = 0.15
    for row, y in enumerate(rows):
        for column in range(len(TOKEN_FAMILIES)):
            colour = WHITE if (row, column) == missing else NEUTRAL
            block(ax, grid_x + column * step, y - cell / 2, cell, cell, fill=colour, edge=DECLARED_EDGE,
                  dashed=(row, column) == missing, radius=0.02, linewidth=0.6)
    grid_end = grid_x + len(TOKEN_FAMILIES) * step - (step - cell)
    vdots(ax, (grid_x + grid_end) / 2, dots_y)
    label(ax, (grid_x + grid_end) / 2, heading_y, "Shortlist", fontweight="bold")

    registry_x, registry_w = 2.2, 1.55
    block(ax, registry_x, bottom, registry_w, top - bottom, fill=NEUTRAL, edge=DECLARED_EDGE)
    centre = registry_x + registry_w / 2
    for y, text in ((4.35, "Indicators of\nthe category"), (3.65, "Reference\nranges"), (2.9, "Context\ndeclarations")):
        label(ax, centre, y, text, size=7.5, colour=INK_SECONDARY, linespacing=1.15)
    label(ax, centre, heading_y, "Registry", fontweight="bold")
    for y in rows:
        arrow(ax, (grid_end + 0.06, y), (registry_x, y))

    tokens_x = registry_x + registry_w + 0.35
    for row, y in enumerate(rows):
        for index, family in enumerate(TOKEN_FAMILIES):
            token(ax, tokens_x + index * step, y - cell / 2, cell, family, missing=(row, index) == missing)
        arrow(ax, (registry_x + registry_w, y), (tokens_x - 0.06, y))
    tokens_end = tokens_x + len(TOKEN_FAMILIES) * step - (step - cell)
    vdots(ax, (tokens_x + tokens_end) / 2, dots_y)
    label(ax, (tokens_x + tokens_end) / 2, heading_y, "Tokens $t_{ij}$", fontweight="bold")

    encoder_x, encoder_w = tokens_end + 0.35, 1.45
    block(ax, encoder_x, bottom, encoder_w, top - bottom)
    xs = [encoder_x + 0.25 + k * 0.32 for k in range(4)]
    for y in rows:
        for a in range(4):
            for b in range(a + 1, 4):
                link(ax, (xs[a], y - 0.05), (xs[b], y - 0.05), rad=0.55)
        for x in xs:
            node(ax, x, y - 0.05)
        arrow(ax, (tokens_end + 0.06, y), (encoder_x, y))
    vdots(ax, encoder_x + encoder_w / 2, dots_y)
    label(ax, encoder_x + encoder_w / 2, heading_y, "Encoder", fontweight="bold")

    vector_x = encoder_x + encoder_w + 0.3
    for i, y in zip("12n", rows):
        vector_end = strip(ax, vector_x, y, 3, BLUES[1], cell=0.1, gap=0.025, height=0.32)
        label(ax, (vector_x + vector_end) / 2, y + 0.3, f"$a_{i}$", size=8)
        arrow(ax, (encoder_x + encoder_w, y), (vector_x - 0.04, y))
    vdots(ax, (vector_x + vector_end) / 2, dots_y)

    comparator_x, comparator_w = vector_end + 0.3, 1.25
    block(ax, comparator_x, bottom, comparator_w, top - bottom)
    column_x = comparator_x + 0.4
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            link(ax, (column_x, rows[a]), (column_x, rows[b]), rad=-0.35)
    for y in rows:
        node(ax, column_x, y, radius=0.07)
        arrow(ax, (vector_end + 0.04, y), (comparator_x, y))
    label(ax, comparator_x + comparator_w / 2, heading_y, "Comparator", fontweight="bold")

    head_x, head_w = comparator_x + comparator_w + 0.45, 0.8
    block(ax, head_x, bottom, head_w, top - bottom)
    for y in rows:
        label(ax, head_x + head_w / 2, y, r"$\sigma$", size=10, colour=POSITIVE)
        arrow(ax, (comparator_x + comparator_w, y), (head_x, y))
    arrow(ax, (comparator_x + comparator_w, 2.36), (head_x, 2.36))
    label(ax, comparator_x + comparator_w + 0.225, 2.55, r"$\bar{h}$", size=8)
    vdots(ax, head_x + head_w / 2, dots_y)
    label(ax, head_x + head_w / 2, heading_y, "Head", fontweight="bold")

    score_x = head_x + head_w + 0.35
    for i, y in zip("12n", rows):
        arrow(ax, (head_x + head_w, y), (score_x, y))
        label(ax, score_x + 0.06, y, f"$s_{i}$", ha="left")
    vdots(ax, score_x + 0.2, dots_y)

    inputs = (("Category", 1.65), ("Contexts", 1.15), ("Stakeholders", 0.65))
    chip_x, chip_w = 0.15, 1.6
    bus_x = centre
    embed_x = tokens_x + 0.25
    for name, y in inputs:
        block(ax, chip_x, y - 0.17, chip_w, 0.34, fill=WHITE, edge=DECLARED_EDGE, radius=0.06, linewidth=0.7)
        label(ax, chip_x + chip_w / 2, y, name, size=8)
        arrow(ax, (chip_x + chip_w, y), (embed_x - 0.06, y))
        strip(ax, embed_x, y, 4, BLUES[3])
    for _, y in inputs[:2]:
        ax.add_patch(Circle((bus_x, y), 0.035, facecolor=INK_SECONDARY, edgecolor="none", zorder=4))
    arrow(ax, (bus_x, inputs[1][1]), (bus_x, bottom))

    embed_end = embed_x + 4 * 0.17 - 0.03
    merge_x, vector_c = embed_end + 0.3, embed_end + 0.6
    for _, y in inputs:
        ax.plot([embed_end + 0.05, merge_x], [y, inputs[1][1]], color=INK_SECONDARY, linewidth=0.8)
    arrow(ax, (merge_x, inputs[1][1]), (vector_c - 0.04, inputs[1][1]))
    c_end = strip(ax, vector_c, inputs[1][1], 4, BLUES[1])
    c_mid = (vector_c + c_end) / 2
    label(ax, c_end + 0.15, inputs[1][1], "$c$", ha="left")

    bus_y = 1.88
    targets = (encoder_x + encoder_w / 2, comparator_x + comparator_w / 2, head_x + head_w / 2)
    ax.plot([min(c_mid, targets[0]), targets[-1]], [bus_y, bus_y], color=INK_SECONDARY, linewidth=0.8)
    ax.plot([c_mid, c_mid], [inputs[1][1] + 0.13, bus_y], color=INK_SECONDARY, linewidth=0.8)
    for x in targets:
        arrow(ax, (x, bus_y), (x, bottom))

    swatch_w, swatch_h = 0.34, 0.2

    def learned(x, y):
        block(ax, x, y - swatch_h / 2, swatch_w, swatch_h, radius=0.03)

    def declared(x, y):
        block(ax, x, y - swatch_h / 2, swatch_w, swatch_h, fill=NEUTRAL, edge=DECLARED_EDGE, radius=0.03)

    def families(x, y):
        bar = swatch_w / len(FAMILIES)
        for k in range(len(FAMILIES)):
            ax.add_patch(Rectangle((x + k * bar, y - swatch_h / 2), bar, swatch_h, facecolor=BLUES[k], edgecolor="none"))
        ax.add_patch(Rectangle((x, y - swatch_h / 2), swatch_w, swatch_h, facecolor="none", edgecolor=BLUES[0],
                               linewidth=0.6))

    def missing_value(x, y):
        block(ax, x, y - swatch_h / 2, swatch_w, swatch_h, fill=WHITE, edge=INK_MUTED, dashed=True, radius=0.03,
              linewidth=0.6)

    legend_row(fig, ax, ((learned, "Learned"), (declared, "Declared"), (families, "Indicator family"),
                         (missing_value, "Missing value")), centre=6.3, y=0.12, swatch_w=swatch_w)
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
    """(a) Each new category's language-model test error as its labels were added; (b) concrete's on its fixed fold. One error scale."""
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    history = labelling_history()
    fig, (curves, concrete) = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 2.6), sharey=True)
    for colour, (key, name) in zip(blues(2), NEW_CATEGORIES):
        first = {}
        for entry in history:
            if key in entry:
                first.setdefault(labels_of(entry[key]), entry[key])
        _error_bars(curves, first, colour, name)
    curves.set_xlabel("Language-model labels in the category", fontsize=8)
    curves.set_title("(a) Facade systems and indoor partitions", fontsize=9, loc="left", color=INK)
    curves.set_xlim(-300, 10500)
    curves.xaxis.set_major_locator(MultipleLocator(2500))

    reference = json.loads(PRECURSOR_STUDY.read_text(encoding="utf-8"))["llm"]["generic_concrete"]
    points = {}
    for entry in history:
        points.setdefault(sum(labels_of(entry[key]) for key, _ in NEW_CATEGORIES if key in entry), entry["concrete"])
    _error_bars(concrete, points, blues(2)[0], "All categories")
    concrete.axhline(sum(seed["gap"] for seed in reference.values()) / len(reference),
                     color=INK_SECONDARY, linewidth=0.8, linestyle="--", label="Baseline")
    concrete.set_xlabel("Language-model labels in the new categories", fontsize=8)
    concrete.set_title("(b) Concrete", fontsize=9, loc="left", color=INK)
    concrete.set_xlim(-600, 21000)
    concrete.xaxis.set_major_locator(MultipleLocator(5000))

    curves.set_ylabel("Gap fidelity", fontsize=8)
    curves.set_ylim(0.06, 0.17)
    curves.yaxis.set_major_locator(MultipleLocator(0.02))
    curves.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}"))
    for ax in (curves, concrete):
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.legend(frameon=False, fontsize=8, loc="upper right")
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
