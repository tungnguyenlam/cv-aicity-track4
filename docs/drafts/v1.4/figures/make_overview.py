"""Fig. 1: Gemini-generated artwork (overview_gen/final_notext.png) with vector labels and full-resolution dataset photos.

Run from the repository root (needs the gated data in data/PAB2025): python docs/drafts/v1.4/figures/make_overview.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3] / "data" / "PAB2025"
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
PURPLE, BLUE, ORANGE, INK = "#483e8c", "#1b76d2", "#dc8969", "#222222"
TOP, BOTTOM = 80, 474  # visible rows of the artwork


def photo(name: str, cx: float = 0.5, trim: tuple[int, int] = (0, 0)) -> Image.Image:
    """Square crop around the horizontal position ``cx``, without black bars and camera captions."""
    im = Image.open(DATA / name).convert("RGB")
    rows = np.where(np.asarray(im).mean(axis=(1, 2)) > 15)[0]
    im = im.crop((0, rows[0] + trim[0], im.width, rows[-1] + 1 - trim[1]))
    s = min(im.size)
    x = int(np.clip(cx * im.width - s / 2, 0, im.width - s))
    return im.crop((x, 0, x + s, s)).resize((min(s, 480),) * 2, Image.Resampling.LANCZOS)


def main() -> None:
    art = np.asarray(Image.open(HERE / "overview_gen/final_notext.png").convert("RGB")).astype(int)
    h, w, _ = art.shape
    # remove compression noise: flatten the page, the three stage boxes (header and body) and the white panel
    light = (np.ptp(art, axis=2) < 14) & (art.min(axis=2) > 225)
    fill = np.full((h, w), 255)
    for x0, x1 in ((229, 548), (593, 818), (864, 1112)):
        fill[90:410, x0:x1] = 246
        fill[90:128, x0:x1] = 236
    fill[149:366, 881:1094] = 255
    art[light] = fill[light][:, None]
    # erase the badges and the small axes of the artwork, which are redrawn below at a readable size
    art[152:229, 251:412] = (239, 234, 248)
    art[168:202, 605:690] = 246
    art[94:126, 984:1072] = 236
    art[263:291, 600:812] = 246
    art[291:302, 600:700] = 246
    art[140:398, 600:812] = 246  # stage 2 is drawn as two passes below
    art[170:348, 889:958] = 255  # query boxes of stage 3
    fig = plt.figure(figsize=(6.75, 6.75 * (BOTTOM - TOP) / w))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(art.astype(np.uint8), extent=(0, w, h, 0), interpolation="none")

    fall, ride = photo("test/1197.jpg", 0.56), photo("test/1196.jpg", 0.28)
    run, walk = photo("ucc/Normal/1056_4.jpg", 0.52, (24, 20)), photo("ucc/Normal/937_1.jpg")
    ped, street = photo("ucc/Normal/973_4.jpg"), photo("ucc/Normal/915_3.jpg")
    cards = [
        (walk, 25, 241, 80), (run, 52, 258, 80), (ride, 78, 276, 80), (fall, 104, 293, 80),
        (street, 478, 220, 42), (ped, 483, 224, 42), (walk, 488, 228, 42), (fall, 492, 233, 42),
        (fall, 611, 224, 44), (fall, 601, 322, 64),
        (fall, 991, 164, 54), (run, 991, 231, 54), (walk, 991, 298, 54), (fall, 1158, 184, 128),
    ]  # fmt: skip
    for z, (im, x, y, s) in enumerate(cards, start=2):
        ax.imshow(np.asarray(im), extent=(x, x + s, y + s, y), interpolation="none", zorder=z)
        ax.add_patch(Rectangle((x, y), s, s, fc="none", ec="#444444", lw=0.6, zorder=z))

    def text(x, y, s, size=7.0, **kw):
        ax.text(x, y, s, fontsize=size, color=kw.pop("color", INK), va="center", zorder=40, **{"ha": "center", **kw})

    def pill(x, y, width, s, color, size=6.8):
        ax.add_patch(FancyBboxPatch((x, y - 11), width, 22, boxstyle="round,pad=0,rounding_size=11", fc=color, ec="none", lw=0, zorder=31))
        text(x + width / 2, y + 0.5, s, size, color="black" if color == ORANGE else "white")

    text(104, 181, "“A person in a red\nshirt is falling on\nthe street.”", 7.2, linespacing=1.15)
    text(104, 392, "36,773 real images", 7.5)
    text(388, 109, "1. Shortlist", 9, weight="bold")
    text(705, 109, "2. Rerank", 9, weight="bold")
    text(936, 109, "3. Assign", 9, weight="bold")

    arrow = dict(arrowstyle="-|>", lw=0.8, color=INK, shrinkA=0, shrinkB=0, mutation_scale=6)
    ax.annotate("", (352, 172), (352, 211), arrowprops=arrow, zorder=41)
    ax.annotate("", (396, 211), (352, 211), arrowprops=arrow, zorder=41)
    text(367, 162, "appearance", 6.5)
    text(374, 221, "action", 6.5)
    pill(255, 208, 72, "trained", PURPLE)
    text(255, 182, "SigLIP2", 8.2, ha="left", weight="bold")
    pill(255, 277, 84, "released", BLUE)
    text(255, 316, "Qwen3-VL-\nEmbedding-8B", 8.2, ha="left", weight="bold", linespacing=1.1)
    text(440, 246, "+", 9)
    text(506, 291, "top 50", 7.5)

    def model(x, y, w, s):
        ax.add_patch(FancyBboxPatch((x, y - 13), w, 26, boxstyle="round,pad=0,rounding_size=6", fc="#e6f0fc", ec="#2f6396", lw=0.8, zorder=31))
        text(x + w / 2, y + 0.5, s, 6.6)

    text(705, 152, "Qwen3-VL-Reranker", 8.2, weight="bold")
    pill(663, 181, 84, "released", BLUE)
    for y, s, first in ((211, "first pass: original size", "8B: all 50"), (309, "second pass: enlarged", "8B: top 10")):
        text(705, y, s, 6.8, style="italic")
        model(692, y + 23, 112, first)
        model(692, y + 53, 112, "2B: top 10")
        ax.annotate("", (689, y + 38), (668, y + 38), arrowprops=arrow, zorder=41)

    for y, s in ((190, "query A"), (257, "query B"), (324, "query C")):
        ax.add_patch(FancyBboxPatch((891, y - 13), 66, 26, boxstyle="round,pad=0,rounding_size=6", fc="white", ec="#444444", lw=0.8, zorder=31))
        text(924, y + 0.5, s, 6.6)
    pill(1004, 110, 94, "no model", ORANGE)
    pill(1047, 191, 48, "price", ORANGE, 6.2)
    text(988, 389, "one-to-one matching", 7.5)
    text(1222, 331, "rank 1", 7.5)
    for x, s in ((516, "trained"), (629, "released"), (753, "no model")):
        text(x, 453, s, 7.5, ha="left")

    ax.set_xlim(0, w), ax.set_ylim(BOTTOM, TOP), ax.set_aspect("equal"), ax.axis("off")
    fig.savefig(HERE / "overview.pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
