"""Photo figures of the v1.4 report (task, matching example, error examples): dataset images with vector text.

Run from the repository root (needs the gated data in data/): python docs/drafts/v1.4/figures/make_photos.py
Scores in ``matching`` are those of the 8B system before prices on paired Real val (runs/twin, queries of video Normal/1058).
"""

import io
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3] / "data"
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
INK, MUTED, GOOD, BAD, PANEL = "#1f1f1f", "#5a5a5a", "#0a8a1f", "#dc3c3d", "#f4f4f6"


# recognizable faces, blurred for publication: centre x, centre y, radius (fractions of the original width)
FACES = {"test/1196.jpg": [(0.257, 0.104, 0.022)], "ucc/Normal/1058_4.jpg": [(0.61, 0.565, 0.036)], "ucc/Normal/1058_3.jpg": [(0.722, 0.242, 0.028), (0.872, 0.222, 0.03)]}


def load(name: str, ratio: float, cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    """Image without black borders, cropped to width/height = ``ratio`` around (cx, cy)."""
    if name.startswith("syn:"):
        with zipfile.ZipFile(DATA / "zips/train_coreset_200k.zip") as z:
            im = Image.open(io.BytesIO(z.read(f"images/{name[4:]}.webp"))).convert("RGB")
    else:
        im = Image.open(DATA / "PAB2025" / name).convert("RGB")
        for fx, fy, fr in FACES.get(name, []):
            mask = Image.new("L", im.size)
            box = [(fx - fr) * im.width, fy * im.height - fr * im.width, (fx + fr) * im.width, fy * im.height + fr * im.width]
            ImageDraw.Draw(mask).ellipse(box, fill=255)
            im = Image.composite(im.filter(ImageFilter.GaussianBlur(fr * im.width / 2.2)), im, mask)
        g = np.asarray(im).max(axis=2)
        r, c = np.where((g > 40).mean(1) > 0.25)[0], np.where((g > 40).mean(0) > 0.25)[0]
        im = im.crop((c[0], r[0], c[-1] + 1, r[-1] + 1))
    w, h = min(im.width, im.height * ratio), min(im.height, im.width / ratio)
    x, y = np.clip(cx * im.width - w / 2, 0, im.width - w), np.clip(cy * im.height - h / 2, 0, im.height - h)
    im = im.crop((round(x), round(y), round(x + w), round(y + h)))
    if im.width > 700:
        im = im.resize((700, round(700 * im.height / im.width)), Image.Resampling.LANCZOS)
    return np.asarray(im)


class Canvas:
    """A figure measured in points, origin at the top left, so font sizes and boxes share one unit."""

    def __init__(self, width_in: float, height_pt: float) -> None:
        self.w, self.h = width_in * 72, height_pt
        self.fig = plt.figure(figsize=(width_in, height_pt / 72))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, self.w), self.ax.set_ylim(height_pt, 0), self.ax.axis("off")

    def photo(self, im: np.ndarray, x, y, w, h, frame="#555555", lw=0.6) -> None:
        self.ax.imshow(im, extent=(x, x + w, y + h, y), aspect="auto", interpolation="none", zorder=3)
        self.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=frame, lw=lw, zorder=4))

    def box(self, x, y, w, h, fc="white", ec="#9a9a9a", r=3, lw=0.6, z=2) -> None:
        self.ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, zorder=z))

    def text(self, x, y, s, size=7.5, **kw) -> None:
        kw = {"ha": "left", "va": "center", "color": INK, "linespacing": 1.2, "zorder": 6, **kw}
        self.ax.text(x, y, s, fontsize=size, **kw)

    def arrow(self, a, b, color=INK, lw=0.9, ls="-") -> None:
        self.ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7), zorder=6)

    def save(self, name: str) -> None:
        self.fig.savefig(HERE / name, dpi=400)
        plt.close(self.fig)


def task() -> None:
    c = Canvas(6.75, 166)
    c.box(0.5, 0.5, 184, 165, fc=PANEL, ec="none")
    c.box(196, 0.5, 289.5, 165, fc=PANEL, ec="none")
    c.text(92, 11, "Training: computer-generated images", 8, weight="bold", ha="center")
    c.text(341, 11, "Test: real images", 8, weight="bold", ha="center")
    # training pair
    for x, name, cap in ((8, "syn:5_11592", "Image that fits\nthe description"), (96, "syn:5_2913", "Counterfactual: similar\nlook, other action")):
        c.photo(load(name, 1), x, 60, 81, 81)
        c.text(x + 40.5, 153, cap, 7, ha="center")
    c.box(8, 22, 169, 31)
    c.text(92.5, 37.5, "“A person wearing a blue shirt [...] is lying\non the ground next to a fallen bicycle.”", 7.2, ha="center")
    # test query and gallery
    c.box(203, 22, 275, 31)
    c.text(340.5, 37.5, "Query: “A person wearing a red shirt and blue jeans is\nfalling forward off his bicycle toward the ground.”", 7.2, ha="center")
    gallery = [
        ("test/1197.jpg", 0.52, "Correct image", GOOD), ("test/1196.jpg", 0.36, "Wrong: same scene,\na moment earlier", BAD),
        ("test/54.jpg", 0.5, "Wrong: other person\nand action", BAD), ("test/114.jpg", 0.45, "Wrong: other person\nand action", BAD),
    ]  # fmt: skip
    w = 65
    for k, (name, cx, cap, col) in enumerate(gallery):
        x = 203 + k * (w + 5)
        c.photo(load(name, w / 81, cx), x, 60, w, 81, col, 1.6)
        c.text(x + w / 2, 153, cap, 6.6, ha="center")
    c.save("task.pdf")


def matching() -> None:
    c = Canvas(3.25, 237)
    x1, x2, w, h = 82, 160, 72, 54
    for x, name, s in ((x1, "ucc/Normal/1058_3.jpg", "Image 1"), (x2, "ucc/Normal/1058_4.jpg", "Image 2")):
        c.text(x + w / 2, 6, s, 8, ha="center", weight="bold")
        c.photo(load(name, w / h), x, 13, w, h)
    rows = [("Query A", "“... a man in a black\nshirt and shorts is\nstanding in front of it”", 74, ("3.98", "2.20")),
            ("Query B", "“A third person [...] is\npartially visible on\nthe right side”", 116, ("2.90", "2.51"))]  # fmt: skip
    for (q, s, y, sc), right in zip(rows, (0, 1)):
        c.text(0, y + 5, q, 8, weight="bold")
        c.text(0, y + 24, s, 6.6)
        for k, x in enumerate((x1, x2)):
            ok = k == right
            c.box(x + 8, y + 4, w - 16, 28, fc="#e3f3e5" if ok else "white", ec=GOOD if ok else "#b5b5b5", lw=1.2 if ok else 0.6)
            c.text(x + w / 2, y + 18, sc[k], 9, ha="center", weight="bold" if ok else "normal")
    c.text(x1 + w + 3, 154, "Scores: higher means a better match", 6.8, ha="center", color=MUTED)
    c.ax.plot([0, c.w], [163, 163], color="#c4c4c4", lw=0.6)
    c.text(0, 173, "Each query on its own", 8, weight="bold")
    c.text(0, 185, "A takes image 1 (3.98), and B also takes image 1 (2.90).", 7.2)
    c.text(0, 195.5, "B is wrong.", 7.2, color=BAD, weight="bold")
    c.text(0, 210, "One-to-one matching", 8, weight="bold")
    c.text(0, 222, "A to 1, B to 2:  3.98 + 2.51 = 6.49", 7.2, weight="bold")
    c.text(134, 222, "Both are correct.", 7.2, color=GOOD, weight="bold")
    c.text(0, 232.5, "A to 2, B to 1:  2.20 + 2.90 = 5.10", 7.2)
    c.save("matching.pdf")


def errors() -> None:
    c = Canvas(6.75, 145)
    cols = [
        ("Right clothes, wrong action", "“... A man in a red shirt is walking\ntowards the center of the store”", "ucc/Shoplifting/726_5.jpg", "ucc/Robbery/525_5.jpg", "Another store, where the person\nin red stands at the counter."),
        ("Two moments of one video", "“... a person in the store, wearing a\ndark-colored shirt, [...] near the counter”", "ucc/Fighting/326_1.jpg", "ucc/Fighting/326_5.jpg", "The description fits both images."),
        ("The same image twice", "“... a busy street scene on a sunny day.\nSeveral people are walking and running”", "ucc/Normal/1056_4.jpg", "ucc/Normal/1057_4.jpg", "The video occurs twice\nunder different names."),
    ]  # fmt: skip
    W, gap = 154, 12
    w = (W - 4) / 2
    for k, (title, q, right, wrong, note) in enumerate(cols):
        x = k * (W + gap)
        c.text(x, 6, f"({'abc'[k]}) {title}", 8, weight="bold")
        c.box(x, 14, W, 28, ec="#9a9a9a")
        c.text(x + W / 2, 28, q, 7, ha="center")
        for j, (n, s, col) in enumerate(((right, "Correct image", GOOD), (wrong, "Ranked first", BAD))):
            c.photo(load(n, w / 58), x + j * (w + 4), 50, w, 58, col, 1.6)
            c.text(x + j * (w + 4) + w / 2, 116, s, 7.2, ha="center", color=col, weight="bold")
        c.text(x + W / 2, 133, note, 7.2, ha="center", color=INK)
    c.save("errors.pdf")


if __name__ == "__main__":
    task()
    matching()
    errors()
