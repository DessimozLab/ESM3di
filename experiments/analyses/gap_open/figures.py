"""Figures for the gap-open sweep, in the shared benchmark style (benchmarks/pub_style.py).

Each method keeps the colour it has in every other figure of the project: ESM3Di blue-violet, ProstT5 burnt
orange, structure-derived 3Di near-black (the structural reference). Run after the three sweep scripts.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "benchmarks"))
from pub_style import (DATA_LINEWIDTH, METHOD_COLOURS, MM, MUTED_TEXT, REFERENCE_LINEWIDTH,  # noqa: E402
                       WIDTH_DOUBLE, use_pub_style)

RESULTS = HERE / "results"
FIGURES = HERE / "figures"
COLOUR = {"ESM3Di": METHOD_COLOURS["ESM3Di"], "ProstT5": METHOD_COLOURS["ProstT5"],
          "structure 3Di": METHOD_COLOURS["ColabFold"]}
MARKER = {"ESM3Di": "o", "ProstT5": "s", "structure 3Di": "^"}
DEFAULT, PROPOSED = 10, 12


def save(fig, name):
    """Write one figure as PDF and PNG. Kept separate from the figure functions so that a notebook can
    call them for an inline figure without writing files, and `main()` can write them for the README."""
    FIGURES.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{suffix}", dpi=400, bbox_inches="tight")
    print(f"  wrote figures/{name}.pdf and .png")
    return fig


def mark_default(ax):
    """A thin rule at the proposed default, so every panel is read against the same reference."""
    ax.axvline(PROPOSED, color=MUTED_TEXT, lw=REFERENCE_LINEWIDTH, ls=(0, (2, 2)), zorder=0)


def lines(ax, frame, value, group="method"):
    for name, d in frame.groupby(group):
        d = d.sort_values("gap open")
        ax.plot(d["gap open"], d[value], marker=MARKER.get(name, "o"), markersize=2.6,
                lw=DATA_LINEWIDTH, color=COLOUR.get(name, "#8C8C8C"), label=name, clip_on=False)


def family_figure():
    """Sensitivity and spurious cross-protein hits against gap-open, four families."""
    f = pd.read_csv(RESULTS / "family_sweep.csv")
    families = list(dict.fromkeys(f["family"]))
    fig, axes = plt.subplots(2, len(families), figsize=(WIDTH_DOUBLE, 85 * MM), sharex=True)
    fig.subplots_adjust(wspace=0.45)
    for col, family in enumerate(families):
        d = f[f["family"] == family]
        top, bottom = axes[0, col], axes[1, col]
        lines(top, d, "sensitivity to 1st FP")
        top.set_title(family.replace("viridae", "viridae"), style="italic")
        mark_default(top)
        lines(bottom, d, "cross-protein pairs E<1e-3")
        mark_default(bottom)
        bottom.set_xlabel("gap-open penalty")
        peak = d["cross-protein pairs E<1e-3"].max()
        if peak > 0:                       # counts reach zero, so a symlog floor rather than a log axis
            bottom.set_yscale("symlog", linthresh=1)
            bottom.set_ylim(0, peak * 2)
            bottom.set_yticks([0, 1, 10, 100])
            bottom.set_yticklabels(["0", "1", "10", "100"])
        else:
            bottom.set_ylim(-0.05, 1)
            bottom.set_yticks([0, 1])
        for ax in (top, bottom):
            ax.set_xticks(sorted(d["gap open"].unique()))
        if col == 0:
            top.set_ylabel("distant-homologue sensitivity\nto the first false positive")
            bottom.set_ylabel("spurious cross-protein\nhits at E < 1e-3")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, handlelength=1.4,
               loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return fig


def alignment_figure():
    """What the fold-tree pipeline consumes: fident, and how far alignments run between unrelated proteins."""
    f = pd.read_csv(RESULTS / "family_sweep.csv")
    families = list(dict.fromkeys(f["family"]))
    fig, axes = plt.subplots(2, len(families), figsize=(WIDTH_DOUBLE, 85 * MM), sharex=True)
    fig.subplots_adjust(wspace=0.45)
    for col, family in enumerate(families):
        d = f[f["family"] == family]
        top, bottom = axes[0, col], axes[1, col]
        lines(top, d, "mean fident, distant")
        top.set_title(family, style="italic")
        mark_default(top)
        lines(bottom, d, "alnlen ratio, cross-protein / distant")
        mark_default(bottom)
        bottom.set_xlabel("gap-open penalty")
        for ax in (top, bottom):
            ax.set_xticks(sorted(d["gap open"].unique()))
        if col == 0:
            top.set_ylabel("mean fident,\ndistant homologues")
            bottom.set_ylabel("median alignment length,\ncross-protein / distant")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, handlelength=1.4,
               loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return fig


def tree_figure():
    """Monophyly and root-to-tip CV of the Flaviviridae glycoprotein fold trees."""
    t = pd.read_csv(RESULTS / "tree_sweep.csv")
    datasets = list(dict.fromkeys(t["dataset"]))
    fig, axes = plt.subplots(3, len(datasets), figsize=(WIDTH_DOUBLE, 120 * MM), sharex=True)
    for col, dataset in enumerate(datasets):
        d = t[t["dataset"] == dataset]
        for row, (value, label) in enumerate([
                ("monophyly fraction", "monophyly fraction"),
                ("root-to-tip CV", "root-to-tip CV\n(lower is more clock-like)"),
                ("RF to gap-open 10", "Robinson-Foulds distance\nto the gap-open 10 tree")]):
            ax = axes[row, col]
            lines(ax, d, value)
            mark_default(ax)
            ax.set_xticks(sorted(d["gap open"].unique()))
            if row == 0:
                ax.set_title(dataset)
            if row == 2:
                ax.set_xlabel("gap-open penalty")
            if col == 0:
                ax.set_ylabel(label)
                if row == 0:
                    ax.legend(frameon=False, loc="best", handlelength=1.4)
    return fig


def scope_figure():
    """The general regression guard. Prefers the full 15,966-domain run when it exists, else the subset."""
    full = RESULTS / "scope_sweep.csv"
    s = pd.read_csv(full if full.exists() else RESULTS / "scope_sweep_subset.csv")
    levels = [("SCOPe family sensitivity", "family"), ("SCOPe superfamily sensitivity", "superfamily"),
              ("SCOPe fold sensitivity", "fold")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_DOUBLE, 55 * MM))
    fig.subplots_adjust(wspace=0.32)
    for i, (ax, (value, label)) in enumerate(zip(axes, levels)):
        lines(ax, s, value)
        mark_default(ax)
        ax.set_xticks(sorted(s["gap open"].unique()))
        ax.set_xlabel("gap-open penalty")
        ax.set_title(label)
        if i == 0:                      # one shared label; three would collide with the next panel
            ax.set_ylabel("sensitivity to the first false positive")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, frameon=False, ncol=3, handlelength=1.4,
               loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return fig


def main():
    use_pub_style()
    for names, fn, slug in [(["family_sweep.csv"], family_figure, "gap_open_family"),
                            (["family_sweep.csv"], alignment_figure, "gap_open_alignment"),
                            (["tree_sweep.csv"], tree_figure, "gap_open_trees"),
                            (["scope_sweep.csv", "scope_sweep_subset.csv"], scope_figure,
                             "gap_open_scope")]:
        if any((RESULTS / n).exists() for n in names):
            fig = fn()
            save(fig, slug)
            plt.close(fig)
        else:
            print(f"  skipped {fn.__name__}: none of {names} written yet")


if __name__ == "__main__":
    main()
