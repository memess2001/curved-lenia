"""Draw results/step1/flat_plane.png from the CSV files written by step1_flat_plane.py."""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from glider import reference_glider

OUT = ROOT / "results" / "step1"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"cell": "#257de0", "point": "#f47230", "sharp": "#00b894"}
NAME = {"point": "one sample per pixel", "cell": "pixel average", "sharp": "pixel average, blur undone"}
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlelocation": "left", "axes.titlesize": 11,
    "axes.titlepad": 10, "xtick.major.size": 0, "ytick.major.size": 0, "lines.solid_capstyle": "round"})


def read(name):
    with open(OUT / name) as f:
        return list(csv.DictReader(f))


summary, paths = read("summary.csv"), read("paths.csv")
fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")

u = reference_glider()
half = u.shape[0] / 2 / 36
blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9cc6f5", "#257de0", "#0b3a75"])
im = a.imshow(u, origin="lower", cmap=blues, vmin=0, vmax=1, extent=(-half, half, -half, half))
a.annotate("", (1.45, 0), (0.95, 0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
a.text(1.2, 0.12, "moves", ha="center", color=INK)
a.set(title="The glider", xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), xlabel="x / R", ylabel="y / R")
a.grid(False)
fig.colorbar(im, ax=a, label="u", shrink=0.8).outline.set_visible(False)

for sampling in ("point", "cell", "sharp"):
    for heading in sorted({p["heading"] for p in paths if p["test"] == "grid"}, key=float):
        rows = [p for p in paths if (p["test"], p["sampling"], p["R"], p["heading"]) == ("grid", sampling, "36", heading)]
        b.plot([float(p["distance_R"]) for p in rows], [float(p["heading_change_deg"]) for p in rows],
               color=COLOR[sampling], lw=2, label=NAME[sampling] if heading == "0" else None)
b.set(title="Change of heading at R = 36 pixels, 9 launch directions", xlabel="distance travelled / R", ylabel="degrees")
b.legend(title="Kernel sampling", frameon=False, loc="upper left", alignment="left")

for sampling in ("point", "cell", "sharp"):
    R = [18, 36, 72]
    worst = [max(float(s["worst_change_deg"]) for s in summary
                 if (s["test"], s["sampling"], int(s["R"])) == ("grid", sampling, r)) for r in R]
    c.plot(R, worst, color=COLOR[sampling], lw=2, marker="o", ms=8, mec="white", mew=2, label=NAME[sampling])
    for r, w in zip(R, worst):
        below = sampling == "sharp"
        c.annotate(f"{w:.2g}°", (r, w), (0, -18 if below else 10), textcoords="offset points", ha="center", color=INK)
c.set(title="Worst change of heading after about 60 R", xlabel="kernel radius R (pixels)", ylabel="degrees",
      xscale="log", yscale="log", xlim=(15, 86), ylim=(0.015, 30))
c.set_xticks(R, [str(r) for r in R])
c.set_xticks([], minor=True)
c.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
c.set_yticks([], minor=True)
c.legend(title="Kernel sampling", frameon=False, loc="lower left", alignment="left")

for kick in ("0.05", "0.1", "0.2"):
    rows = [p for p in paths if p["test"] == "kick" and p["kick"] == kick and float(p["distance_R"]) < 10]
    x, y = [0.0] + [float(p["distance_R"]) for p in rows], [float(p["heading_change_deg"]) for p in rows]
    d.plot(x[1:], y, color=INK, lw=2)
    d.text(10.2, y[-1], f"{float(kick):.0%} kick", va="center", color=INK)
d.set(title="A one-sided kick turns it, then it goes straight again", xlabel="distance travelled / R",
      ylabel="degrees", xlim=(0, 13), ylim=(0, 21), yticks=range(0, 21, 5))
fig.savefig(OUT / "flat_plane.png", dpi=150, facecolor="white")
