"""Report figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src import config

BLUE, ORANGE, GREEN, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
INK, INK2 = "#191919", "#666666"
# one fixed colour per persona, in PLAYBOOK order
PERSONA_COLORS = {"Salaried planner": BLUE, "Debt-free digital saver": GREEN, "Stretched digital borrower": ORANGE,
                  "Community borrower": YELLOW, "Offline and left out": GREY}

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name)
    plt.close(fig)


def choose_k(t: pd.DataFrame, chosen: int, fname="01_choosing_k.png"):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ax = axes[0]
    ax.plot(t.index, t["mixture_stability_ari"], color=BLUE, marker="o", markersize=6, label="Latent class model")
    ax.plot(t.index, t["kmeans_stability_ari"], color=ORANGE, marker="o", markersize=6, label="k-means")
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("Stability (mean ARI, bootstrap)")
    ax.set_title("Segments stay stable up to 5")
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[1]
    ax.plot(t.index, t["mixture_smallest_segment_share"] * 100, color=BLUE, marker="o", markersize=6, label="Smallest segment (% of adults)")
    ax.plot(t.index, t["mixture_mean_max_posterior"] * 100, color=GREEN, marker="o", markersize=6, label="Assignment confidence (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Bigger k gives small, fuzzy segments")
    ax.legend(fontsize=8, loc="center right")
    for a in axes:
        a.axvline(chosen, color=GREY, linestyle="--", linewidth=1)
        a.set_xlabel("Number of segments (k)")
    _save(fig, fname)


def heatmap(prof: pd.DataFrame, overall: pd.Series, fname="02_persona_profiles.png"):
    """Rows: behaviours; columns: personas. Cell = share doing it; colour = vs the national average."""
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#f6f6f6", BLUE])
    diff = prof.sub(overall, axis=0)
    fig, ax = plt.subplots(figsize=(8.6, 0.3 * len(prof) + 1.8))
    ax.grid(False)
    ax.imshow(diff, cmap=cmap, vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_xticks(range(prof.shape[1]), [c.replace(" ", "\n", 1) for c in prof.columns], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(prof)), [f"{r}  ({overall[r]:.0%})" for r in prof.index], fontsize=8)
    for i in range(prof.shape[0]):
        for j in range(prof.shape[1]):
            v = prof.iat[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(diff.iat[i, j]) > 0.4 else INK)
    ax.set_title("What each persona does with money (blue: above the national average, shown in brackets)",
                 pad=36, fontsize=10)
    _save(fig, fname)


def sizes(s: pd.Series, fname="03_persona_sizes.png"):
    s = s.sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.barh(s.index, s.values / 1e6, color=[PERSONA_COLORS[i] for i in s.index], height=0.62)
    for i, v in enumerate(s.values):
        ax.text(v / 1e6 + 0.1, i, f"{v / 1e6:.1f}M ({v / s.sum():.0%})", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, s.max() / 1e6 * 1.3)
    ax.set_xlabel("Kenyan adults (millions), survey-weighted")
    ax.set_title("Five personas cover 28 million adults")
    ax.grid(axis="y", visible=False)
    _save(fig, fname)


def who(t: pd.DataFrame, fname="04_who_they_are.png"):
    """Small multiples: one panel per descriptor, one bar per persona."""
    cols = list(t.columns)
    fig, axes = plt.subplots(1, len(cols), figsize=(2.15 * len(cols), 2.9), sharey=True)
    for ax, c in zip(axes, cols):
        v = t[c] * (1 if c == "Median age" else 100)
        ax.barh(t.index, v, color=[PERSONA_COLORS[i] for i in t.index], height=0.62)
        for i, x in enumerate(v):
            ax.text(x, i, f" {x:.0f}" + ("" if c == "Median age" else "%"), va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, (v.max() * 1.35))
        ax.set_title(c, fontsize=9)
        ax.set_xticks([])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("Who they are (not used to build the segments)", x=0.01, ha="left", fontweight="bold", fontsize=11, color=INK)
    fig.tight_layout()
    _save(fig, fname)


def quiz_accuracy(cm: pd.DataFrame, acc: float, fname="05_quiz_confusion.png"):
    share = cm.div(cm.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.grid(False)
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("seq", ["#ffffff", BLUE]), vmin=0, vmax=1)
    short = [n.replace(" ", "\n", 1) for n in cm.columns]
    ax.set_xticks(range(len(short)), short, fontsize=7.5)
    ax.set_yticks(range(len(short)), short, fontsize=7.5)
    for i in range(len(short)):
        for j in range(len(short)):
            ax.text(j, i, f"{share.iat[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if share.iat[i, j] > 0.6 else INK)
    ax.set_xlabel("Persona from the quiz")
    ax.set_ylabel("Persona from the full model")
    ax.set_title(f"The short quiz agrees with the full model {acc:.0%} of the time")
    _save(fig, fname)
