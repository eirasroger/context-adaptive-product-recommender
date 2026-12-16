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
#: Categorical hues in fixed order, muted for print. Any two of the first five stay apart under colour-vision
#: deficiency (worst ΔE 12.4) and in normal vision (worst 15.9).
SERIES = ("#1f4e79", "#c55a11", "#76b7b2", "#e6b422", "#a86b9b", "#2e75b6", "#9e2a2b", "#595959")
#: One blue from dark to pale, each step at least 0.13 apart in OKLab lightness, so series stay apart in
#: greyscale and under any colour-vision deficiency. The palest is for filled areas only.
BLUES = ("#0b2c4f", "#1f5f99", "#4a8cc7", "#8fbbe0", "#cfe2f2")


def blues(count: int) -> tuple[str, ...]:
    """Evenly spaced steps of BLUES; lines and outlines stop short of the palest unless all five are needed."""
    if count >= len(BLUES):
        return BLUES[:count]
    last = len(BLUES) - 2
    return tuple(BLUES[round(i * last / max(count - 1, 1))] for i in range(count))


def ink_on(fill: str) -> str:
    """Text colour that reads on a fill: white on the two darkest blues, ink otherwise."""
    return SURFACE if fill in BLUES[:2] else INK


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
