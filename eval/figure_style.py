"""Colours and matplotlib styling shared by every figure the project draws."""

from __future__ import annotations

SURFACE = "#ffffff"
INK = "#1a1a1a"
INK_SECONDARY = "#404040"
INK_MUTED = "#7f7f7f"
GRID = "#d9d9d9"
POSITIVE = "#1f4e79"
NEGATIVE = "#9e2a2b"
NEUTRAL = "#f2f2f2"
#: Tint of POSITIVE, for filled areas such as learned components in diagrams.
POSITIVE_TINT = "#dce6f0"
#: Categorical hues in fixed order: muted, print-safe and distinct under colour-vision deficiency.
SERIES = ("#1f4e79", "#c55a11", "#548235", "#7f6000", "#5b3f86", "#2e75b6", "#9e2a2b", "#595959")


def pyplot():
    """matplotlib's pyplot, off-screen, with the project's styling applied."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 9,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def title(fig, heading: str, subtitle: str = "") -> None:
    fig.text(0.01, 0.985, heading, fontsize=12, fontweight="semibold", va="top")
    if subtitle:
        fig.text(0.01, 0.95, subtitle, fontsize=9, color=INK_SECONDARY, va="top", wrap=True)
