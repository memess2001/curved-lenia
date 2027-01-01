"""Draw results/step2/one_bump.png and speed.png from the CSV files written by step2_one_bump.py and speed_step2.py."""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from curved import geodesic_deflection

OUT = ROOT / "results" / "step2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {0: "#257de0", 1: "#f47230"}
NAME = {0: "glider, plain kernel", 1: "glider, kernel normalised at each point"}
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlelocation": "left", "axes.titlesize": 11,
    "axes.titlepad": 10, "xtick.major.size": 0, "ytick.major.size": 0, "lines.solid_capstyle": "round"})


def read(name):
    with open(OUT / name) as f:
        return [{k: v if k == "status" else float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def pick(rows, **want):
    keep = [r for r in rows if all(r[k] == v for k, v in want.items())]
    return sorted(keep, key=lambda r: r["b_over_s"])


def column(rows, key):
    return np.array([r[key] for r in rows])


scan, tracks = read("scan.csv"), read("tracks.csv")
fig, axes = plt.subplots(4, 2, figsize=(10, 15), layout="constrained", height_ratios=[1.15, 1, 0.8, 0.8])

for ax, normalise in zip(axes[0], (0, 1)):
    x = np.linspace(-3.5, 3.5, 400)
    X, Y = np.meshgrid(x, x)
    ax.contour(X, Y, np.exp(-X**2 - Y**2), levels=[0.1, 0.3, 0.5, 0.7, 0.9], colors="#c9c9c9", linewidths=0.8)
    for b in (0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5):
        t = [r for r in tracks if (r["h_over_s"], r["normalise"], r["b_over_s"]) == (1.0, normalise, b)]
        ax.plot(column(t, "x"), column(t, "y"), color=COLOR[normalise], lw=2)
    ax.set(title=f"Paths over the bump, h = σ: {'normalised at each point' if normalise else 'plain kernel'}",
           xlim=(-3.3, 3.3), ylim=(-3.3, 2.1), aspect="equal", xlabel="x / σ", ylabel="y / σ")
    ax.grid(False)

for ax, H in zip(axes[1], (0.5, 1.0)):
    for normalise in (1, 0):
        r = pick(scan, h_over_s=H, R=36, normalise=normalise)
        ax.plot(column(r, "b_over_s"), column(r, "glider_deg"), color=COLOR[normalise], lw=2, marker="o", ms=7,
                mec="white", mew=1.5, label=NAME[normalise])
    ax.plot(column(r, "b_over_s"), column(r, "geodesic_deg"), color=INK, lw=1.5, ls=(0, (4, 3)), label="geodesic (point)", zorder=5)
    ax.set(title=f"Turn angle, h = {'σ' if H == 1 else 'σ / 2'}", xlabel="offset of the incoming path b / σ", ylabel="degrees (negative: toward the bump)")
axes[1, 0].set_ylim(-40, 5)
axes[1, 0].legend(frameon=False, loc="lower right")

# The large departure: the same gain on a flat plane does most of it.
gain = read("gain_only.csv")
for ax, H in zip(axes[2], (0.5, 1.0)):
    r, g = pick(scan, h_over_s=H, R=36, normalise=1), pick(gain, h_over_s=H)
    ax.axhline(0, color=MUTED, lw=1)
    ax.plot(column(g, "b_over_s"), column(g, "turn_deg"), color=INK, lw=1.5, ls=(0, (1, 1.5)), label="same gain on a flat plane", zorder=5)
    ax.plot(column(r, "b_over_s"), column(r, "difference_deg"), color=COLOR[1], ls="none", marker="o", ms=7, mec="white", mew=1,
            label="normalised glider minus geodesic")
    ax.set(title=f"Normalised kernel minus geodesic, h = {'σ' if H == 1 else 'σ / 2'}", xlabel="offset b / σ", ylabel="degrees")
axes[2, 0].legend(frameon=False, loc="lower right")

# The small departure. One number, c, fitted on the lower bump only and then used for both.
plain = {H: pick(scan, h_over_s=H, R=36, normalise=0) for H in (0.5, 1.0)}
ratio2 = plain[0.5][0]["R_over_s"] ** 2
cs = np.r_[0, np.arange(-0.1, 0, 0.002)]
rms = {H: np.sqrt(np.mean((geodesic_deflection(H, column(plain[H], "b_over_s"), cs[:, None] * ratio2)
                           - column(plain[H], "glider_deg")) ** 2, axis=1)) for H in plain}
best = np.argmin(rms[0.5])
c = cs[best]
print(f"c = {c:.3f} from h = sigma/2; rms misfit {rms[0.5][best]:.3f} deg there and {rms[1.0][best]:.3f} deg at h = sigma "
      f"(without the correction {rms[0.5][0]:.3f} and {rms[1.0][0]:.3f})")
finer = [r for name in ("checks.csv", "finest.csv") if (OUT / name).exists() for r in read(name)]
for ax, H in zip(axes[3], (0.5, 1.0)):
    dense = np.linspace(0, 1.5, 76)
    ax.axhline(0, color=MUTED, lw=1)
    ax.plot(dense, geodesic_deflection(H, dense, c * ratio2) - geodesic_deflection(H, dense), color=INK, lw=1.5, ls=(0, (4, 3)),
            label=f"steering term, c = {c:.3f}".replace("-", "−") + (" (fitted here)" if H == 0.5 else " (from the left panel)"))
    for R, face, size in ((27, "white", 6), (36, COLOR[0], 7), (54, "#00b894", 9), (72, "#f2a600", 9)):
        r = [q for q in scan + finer if (q["h_over_s"], q["R"], q["normalise"], q["dt"], q["approach"]) == (H, R, 0, 0.1, 0)]
        if r:
            ax.plot(column(r, "b_over_s"), column(r, "difference_deg"), ls="none", marker={54: "D", 72: "s"}.get(R, "o"), ms=size,
                    mfc=face, mec=COLOR[0] if R == 27 else "white", mew=1.5 if R == 27 else 1, label=f"R = {R} pixels")
    ax.set(title=f"Plain kernel minus geodesic, h = {'σ' if H == 1 else 'σ / 2'}", xlabel="offset b / σ", ylabel="degrees",
           ylim=(-0.15, 0.6) if H == 0.5 else (-0.5, 2))
    ax.legend(frameon=False, loc="upper right", alignment="left")
fig.savefig(OUT / "one_bump.png", dpi=150, facecolor="white")

# Speed along the surface, against the distance travelled from the point closest to the top.
speed = read("speed.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
for ax, b in zip(axes, (0.0, 0.3)):
    ax.axhline(0, color=MUTED, lw=1)
    for m, name in ((1, "kernel normalised at each point"), (0, "plain kernel")):
        for R in (27, 36):
            r = pick(speed, b_over_s=b, R=R, normalise=m)
            x, y, v = (column(r, k) for k in ("x", "y", "speed_ratio"))
            z = np.exp(-x**2 - y**2)
            s = np.r_[0, np.cumsum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2))]
            s -= s[np.argmin(x**2 + y**2)]
            if R == 36:
                ax.plot(s, 100 * (v - 1), color=COLOR[m], lw=2.5, label=name)
            else:
                ax.plot(s[::2], 100 * (v[::2] - 1), ls="none", marker="o", ms=4, mfc="white", mec=COLOR[m], mew=1.2)
    ax.set(title="Speed along the surface, h = σ, b = " + (f"{b:g} σ" if b else "0"), xlabel="distance from the closest point to the top / σ", xlim=(-2.5, 2.5), ylim=(-2.2, 6))
axes[0].set_ylabel("change from the flat speed (%)")
axes[0].plot([], [], ls="none", marker="o", ms=4, mfc="white", mec=MUTED, mew=1.2, label="same at R = 27 pixels")
axes[0].legend(frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.0))
fig.savefig(OUT / "speed.png", dpi=150, facecolor="white")
