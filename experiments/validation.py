"""The shipped model against the expert panel on the held-out validation set, with the experts' own agreement as reference."""

from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from eval.figure_style import BLUES, GRID, INK, INK_SECONDARY, blues
from experiments.attribution import AlternativeInput, Shortlist, score_shortlists
from model import checkpoint as checkpoint_module

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "serve" / "release" / "model.pt"
PRODUCTS = ROOT / "data" / "expert" / "holdout_products.json"
SCENARIOS = ROOT / "frontend" / "src" / "expert" / "holdout.json"
ANSWERS = ROOT / "data" / "expert" / "answers"
OUTPUT = Path(__file__).with_name("figures")
PAGE_WIDTH_IN = 8504 / 1440
CATEGORIES = (("facade_system", "Facade system"), ("indoor_partition", "Indoor partition"))
CLEAR_GAP = 0.10


def expert_scores() -> dict[str, np.ndarray]:
    """Per validation scenario, experts by products on 0 to 1; only scenarios every expert answered."""
    answers = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(ANSWERS.glob("expert_*.json"))]
    shared = set.intersection(*({k for k in a if k.startswith("validation_")} for a in answers))
    return {
        scenario: np.array([[a[scenario]["scores"][letter] / 100 for letter in sorted(a[scenario]["scores"])] for a in answers])
        for scenario in sorted(shared)
    }


def model_scores(scenario_ids) -> dict[str, np.ndarray]:
    model, _, _ = checkpoint_module.load(CHECKPOINT)
    registry = checkpoint_module.load_registry(CHECKPOINT)
    products = json.loads(PRODUCTS.read_text(encoding="utf-8"))
    scenarios = {s["id"]: s for s in json.loads(SCENARIOS.read_text(encoding="utf-8"))["scenarios"]}

    def alternative(category: str, product: dict) -> AlternativeInput:
        members = registry.category(category).members
        values = {k: v for k, v in product.items() if k in members and v is not None}
        levels = {k: v for k, v in values.items() if registry.indicator(k).is_scale}
        numbers = {k: float(v) for k, v in values.items() if k not in levels}
        return AlternativeInput(product["id_prod"], numbers, levels)

    shortlists = []
    for scenario_id in scenario_ids:
        scenario = scenarios[scenario_id]
        category = scenario["category"]
        shortlists.append(Shortlist(
            category_key=category,
            alternatives=tuple(alternative(category, p) for p in products[category]),
            contexts=tuple(scenario["contexts"]) or (registry.category(category).default_context_key,),
            stakeholders=tuple(scenario["stakeholders"]),
        ))
    return dict(zip(scenario_ids, score_shortlists(model, registry, shortlists)))


def top_match(scores: np.ndarray, reference: np.ndarray) -> float:
    return float(reference[int(np.argmax(scores))] >= reference.max() - 1e-9)


def clear_pairs(experts: np.ndarray) -> list[tuple[int, int]]:
    """Product pairs every expert orders the same way, with a mean gap of at least CLEAR_GAP; the better first."""
    pairs = []
    for i, j in combinations(range(experts.shape[1]), 2):
        gaps = experts[:, i] - experts[:, j]
        if (np.all(gaps > 0) or np.all(gaps < 0)) and abs(gaps.mean()) >= CLEAR_GAP:
            pairs.append((i, j) if gaps.mean() > 0 else (j, i))
    return pairs


def agreement(scores: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    tau = kendalltau(scores, reference).statistic
    return {"mae": float(np.abs(scores - reference).mean()), "tau": 0.0 if np.isnan(tau) else float(tau),
            "top1": top_match(scores, reference)}


def summarise(experts: dict[str, np.ndarray], model: dict[str, np.ndarray], category: str) -> dict[str, float]:
    ids = [s for s in experts if s.startswith(f"validation_{category}_")]
    model_rows, human_rows, inside, clear, clear_kept = [], [], 0, 0, 0
    for s in ids:
        panel, predicted = experts[s], model[s]
        model_rows.append(agreement(predicted, panel.mean(axis=0)))
        for k in range(len(panel)):
            others = np.delete(panel, k, axis=0).mean(axis=0)
            human_rows.append(agreement(panel[k], others))
        inside += int(np.sum((predicted >= panel.min(axis=0) - 1e-9) & (predicted <= panel.max(axis=0) + 1e-9)))
        for better, worse in clear_pairs(panel):
            clear += 1
            clear_kept += int(predicted[better] > predicted[worse])
    mean = lambda rows, key: float(np.mean([r[key] for r in rows]))
    spread = np.mean([experts[s].std(axis=0, ddof=0).mean() for s in ids])
    return {
        "scenarios": len(ids),
        "model_mae": mean(model_rows, "mae"), "expert_mae": mean(human_rows, "mae"),
        "model_tau": mean(model_rows, "tau"), "expert_tau": mean(human_rows, "tau"),
        "model_top1": mean(model_rows, "top1"), "expert_top1": mean(human_rows, "top1"),
        "inside_range": inside / (5 * len(ids)), "spread": float(spread),
        "clear_pairs": clear, "clear_kept": clear_kept / clear if clear else float("nan"),
    }


def per_product(experts, model, category: str) -> list[dict]:
    ids = [s for s in experts if s.startswith(f"validation_{category}_")]
    panel = np.stack([experts[s] for s in ids])
    predicted = np.stack([model[s] for s in ids])
    return [
        {"category": category, "product": chr(65 + p),
         "expert_mean": round(float(panel[:, :, p].mean()), 3), "model_mean": round(float(predicted[:, p].mean()), 3),
         "mean_difference": round(float((predicted[:, p] - panel[:, :, p].mean(axis=1)).mean()), 3),
         "expert_spread": round(float(panel[:, :, p].std(axis=1).mean()), 3)}
        for p in range(panel.shape[2])
    ]


def figure(plt):
    """Per product, the model's score less the panel mean beside each expert's score less the other experts' mean."""
    experts = expert_scores()
    model = model_scores(list(experts))
    fig, axes = plt.subplots(1, len(CATEGORIES), figsize=(PAGE_WIDTH_IN, 2.8), sharey=True)
    reach = 0.0
    for letter, ax, (category, name) in zip("abc", axes, CATEGORIES):
        ids = [s for s in experts if s.startswith(f"validation_{category}_")]
        by_model = np.stack([model[s] - experts[s].mean(axis=0) for s in ids])
        by_expert = np.concatenate([
            np.stack([panel[k] - np.delete(panel, k, axis=0).mean(axis=0) for k in range(len(panel))])
            for panel in (experts[s] for s in ids)
        ])
        positions = np.arange(1, by_model.shape[1] + 1)
        for offset, data, colour, mean_colour in zip((-0.19, 0.19), (by_model, by_expert), blues(2), (BLUES[0], BLUES[2])):
            parts = ax.violinplot(data, positions + offset, widths=0.36, showextrema=False, showmeans=True)
            for body in parts["bodies"]:
                body.set_facecolor(colour)
                body.set_edgecolor(colour)
                body.set_alpha(0.45)
            parts["cmeans"].set_color(mean_colour)
            parts["cmeans"].set_linewidth(1.2)
        reach = max(reach, float(np.abs(by_model).max()), float(np.abs(by_expert).max()))
        ax.axhline(0, color=INK_SECONDARY, linewidth=0.6)
        ax.set_xticks(positions, [chr(64 + p) for p in positions])
        ax.set_title(f"({letter}) {name}", fontsize=9, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
    limit = np.ceil(reach * 10) / 10
    axes[0].set_ylim(-limit, limit)
    axes[0].set_ylabel("Difference from the panel", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colour, edgecolor=colour, alpha=0.45) for colour in blues(2)]
    fig.legend(handles, ["Model", "Experts"], loc="upper right", frameon=False, fontsize=8, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def main() -> None:
    experts = expert_scores()
    model = model_scores(list(experts))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {category: summarise(experts, model, category) for category, _ in CATEGORIES}
    (OUTPUT / "validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = [row for category, _ in CATEGORIES for row in per_product(experts, model, category)]
    with (OUTPUT / "validation-products.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
