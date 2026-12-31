"""Charts of the v1.4 report (vector PDF, Arial). make_overview.py and make_photos.py draw the other figures. Run: python docs/drafts/v1.4/figures/make_figures.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6})
PURPLE, BLUE, ORANGE = "#483e8c", "#1b76d2", "#dc8969"


def transfer() -> None:
    """Fig. 2: offline gain with 95% CI vs the gain on Test, for every change that has an offline CI below 5 points."""
    rows = [  # label, offline delta, lo, hi, test delta (worklog 2026-12-24 .. 2026-12-28)
        ("trained 2B\nreranker, top 20", 0.95, -0.48, 2.41, -1.41),
        ("trained 2B\nreranker, top 50", 2.62, 1.19, 4.04, -0.93),
        ("enlarged view,\n2B system", 1.76, 0.50, 2.97, 0.79),
        ("second look", 1.42, 0.85, 2.06, -0.15),
        ("enlarged view,\n8B system", 0.48, -0.05, 1.09, 0.37),
        ("statement check", -0.07, -0.33, 0.13, 0.20),
    ]
    fig, ax = plt.subplots(figsize=(3.25, 2.45))
    fig.subplots_adjust(left=0.33, right=0.985, top=0.91, bottom=0.155)
    for i, (_, d, lo, hi, t) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y + 0.13] * 2, color=BLUE, lw=1.2, solid_capstyle="butt")
        ax.plot(d, y + 0.13, "o", color=BLUE, ms=4, label="Real val (95% CI)" if i == 0 else None)
        ax.plot(t, y - 0.17, "D", color=ORANGE, ms=4, mec="black", mew=0.4, label="Test" if i == 0 else None)
    ax.axvline(0, color="black", lw=0.7)
    ax.axhline(2.5, color="0.45", ls=(0, (4, 3)), lw=0.7)
    for y, s in ((2.56, "reported half"), (2.44, "one-frame")):
        ax.text(4.36, y, s, ha="right", va="bottom" if y > 2.5 else "top", fontsize=7, color="0.35")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xticks([-2, 0, 2, 4]), ax.set_xlim(-2, 4.4), ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("← worse   change in mAP (points)   better →", x=0.47)
    ax.grid(axis="x", ls="--", lw=0.4, color="0.8"), ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.62, 1.015), handletextpad=0.2, columnspacing=1.2)
    fig.savefig(OUT / "transfer.pdf")  # exact column width, so 8 pt stays 8 pt in the paper
    plt.close(fig)


def ladder() -> None:
    """Score on Test after each step; grey = score before the step, blue = gain of the step."""
    rows = [("Released SigLIP2", None, 42.37), ("+ training, text input", 42.37, 76.69), ("+ appearance, action heads", 76.69, 78.08),
            ("+ 2B reranker", 78.08, 91.02), ("+ matching", 91.02, 92.60), ("+ 50 candidates, not 20", 92.60, 93.01),
            ("+ enlarged view", 93.01, 93.80), ("8B system", None, 96.17), ("+ enlarged view (ORTHO-CAS)", 96.17, 96.54)]  # fmt: skip
    fig, ax = plt.subplots(figsize=(3.25, 2.55))
    fig.subplots_adjust(left=0.475, right=0.995, top=0.93, bottom=0.14)
    for i, (_, before, after) in enumerate(rows):
        y = -i - (0.55 if i >= 7 else 0)
        ax.barh(y, before or after, 0.62, color="#cfd2d8")
        if before:
            ax.barh(y, after - before, 0.62, left=before, color=BLUE)
        ax.text(after + 1.5, y, f"{after:.2f}" + (f"  (+{after - before:.2f})" if before else ""), va="center", fontsize=7)
    ax.axhline(-6.78, color="0.45", ls=(0, (4, 3)), lw=0.7)
    ax.set_yticks([-i - (0.55 if i >= 7 else 0) for i in range(len(rows))], [r[0] for r in rows], fontsize=7.2)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0, 162), ax.set_ylim(-9.0, 0.5), ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("mAP on Test (100 = perfect)", x=0.31)
    ax.tick_params(length=2, width=0.6), ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right"]].set_visible(False), ax.spines["bottom"].set_bounds(0, 100)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#cfd2d8", BLUE)]
    fig.legend(h, ["score before the step", "gain of the step"], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.025),
               fontsize=7.5, handlelength=1, handleheight=0.8, handletextpad=0.4, columnspacing=1.5)
    fig.savefig(OUT / "ladder.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ladder()
    transfer()
