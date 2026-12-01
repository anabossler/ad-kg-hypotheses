#!/usr/bin/env python3
"""Experiment I, figure: predicted vs measured BMP on the test studies (2025 or later), one panel per model.

Reads bmp_llm/predictions.csv (kg_bmp_llm.py) and bmp_bench/baselines/predictions.csv (kg_bmp_baselines.py).
Panels: the four language-model configurations and the curated median by substrate class (the reference).
Each point is a test case; colour and marker give the substrate class; the dashed line is predicted = measured.
No model calls. Writes <out>.png (300 dpi) and <out>.pdf.

Usage: python3 kg_bmp_figura.py [--out fig_bmp_test]
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PANELS = [("llm", "LLM alone"), ("rag", "LLM + excerpts (RAG)"), ("agent_full_nograph", "Agent without graph"),
          ("graph_agent_full", "Agent with graph"), ("curated|median_class", "Reference: class median")]
# validated categorical slots 1-5 (light surface); markers give a second encoding for print and colour-vision deficiency
CLASSES = [("manure_slurry", "Manure / slurry", "#257de0", "o"), ("lignocellulosic", "Lignocellulosic", "#f47230", "s"),
           ("carbohydrate_rich", "Carbohydrate-rich", "#00b894", "^"), ("mixed_complex", "Mixed / complex", "#f2a600", "D"),
           ("protein_rich", "Protein-rich", "#ee7fac", "v")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="bmp_llm/predictions.csv")
    ap.add_argument("--baselines", default="bmp_bench/baselines/predictions.csv")
    ap.add_argument("--out", default="fig_bmp_test")
    a = ap.parse_args()

    rows = [r for r in csv.DictReader(open(a.pred, encoding="utf-8")) if r["split"] == "test_temporal"]
    base = {r["case_id"]: r for r in csv.DictReader(open(a.baselines, encoding="utf-8"))}
    for r in rows:
        r["curated|median_class"] = base[r["case_id"]]["curated|median_class"]
    hi = max(max(float(r["bmp"]) for r in rows), max(float(r[k]) for r in rows for k, _ in PANELS)) * 1.06
    hi = 100 * (int(hi // 100) + 1)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(13.5, 3.3), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes, PANELS):
        ax.plot([0, hi], [0, hi], ls="--", lw=1, color=TEXT2, zorder=1)
        for cls, label, col, mk in CLASSES:
            pts = [(float(r["bmp"]), float(r[key])) for r in rows if r["substrate_class"] == cls]
            if pts:
                ax.scatter(*zip(*pts), s=30, marker=mk, color=col, edgecolor="white", linewidth=0.8, zorder=3,
                           label=f"{label} ({len(pts)})")
        mae = sum(abs(float(r[key]) - float(r["bmp"])) for r in rows) / len(rows)
        ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
        ax.text(0.04, 0.95, f"MAE {mae:.0f}", transform=ax.transAxes, va="top", color=TEXT, fontsize=9)
        ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        ax.grid(True, color=GRID, lw=0.6, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Predicted BMP (mL CH$_4$/g VS)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.supxlabel("Measured BMP (mL CH$_4$/g VS)", fontsize=9, color=TEXT, y=0.1)
    fig.legend(h, lab, loc="lower center", ncol=len(CLASSES), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), labelcolor=TEXT, handletextpad=0.3, columnspacing=1.6)
    fig.suptitle(f"Test studies published in 2025 or later ({len(rows)} cases, "
                 f"{len({r['study_key'] for r in rows})} studies): predicted vs measured BMP",
                 x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print(f"written: {a.out}.png, {a.out}.pdf")


if __name__ == "__main__":
    main()
