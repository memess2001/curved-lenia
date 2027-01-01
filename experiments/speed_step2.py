"""Speed along the surface while crossing the bump (h = sigma, R = sigma / 4).

The mean of the map coordinates is a poor centre on a slope, because parts of the body on
steeper ground look closer together. This uses the intrinsic centre instead: the point from
which the mass-weighted average of the geodesic directions to the body vanishes.

    python3 experiments/speed_step2.py          writes results/step2/speed.csv
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from curved import CurvedLenia, follow_geodesic

H, R_OVER_S, EVERY = 1.0, 0.25, 4


def directions(p, x, y):
    """Initial velocities of the unit-time geodesics from p to the points (x, y)."""
    o, e = 0 * x, 1e-5
    end = lambda a, b: follow_geodesic(np.array([p[0] + o, p[1] + o, a, b]), H, 1.0, 10)[:2]
    a, b = x - p[0], y - p[1]
    for _ in range(8):
        X, Y = end(a, b)
        ex, ey = x - X, y - Y
        if max(abs(ex).max(), abs(ey).max()) < 1e-9:
            return a, b
        X1, Y1 = end(a + e, b)
        X2, Y2 = end(a, b + e)
        m, n, k, l = (X1 - X) / e, (Y1 - Y) / e, (X2 - X) / e, (Y2 - Y) / e
        det = m * l - n * k
        a, b = a + (l * ex - k * ey) / det, b + (m * ey - n * ex) / det
    raise RuntimeError("did not converge")


def centre(frame):
    """Intrinsic centre (x, y) of the mass w at the points (x, y)."""
    x, y, w = frame
    p = np.array([(w * x).sum(), (w * y).sum()]) / w.sum()
    for _ in range(12):
        a, b = directions(p, x, y)
        move = np.array([(w * a).sum(), (w * b).sum()]) / w.sum()
        p = follow_geodesic(np.array([*p, *move]), H, 1.0, 10)[:2]
        if np.hypot(*move) < 1e-9:
            break
    return p


def measure(R):
    sim = CurvedLenia(H, R_OVER_S, R=R, store=False)
    i = (np.arange(sim.n) - sim.c) / sim.sigma
    rows = []

    def one(case):
        b, normalise = case
        frames, times = [], []

        def watch(t, u):
            if t % EVERY == 0:
                ys, xs = np.nonzero(u > 1e-3)
                frames.append((i[xs], i[ys], u[ys, xs] * sim.area[ys, xs]))
                times.append(t)
        sim.run(b, normalise, watch=watch)
        return times, np.array([centre(f) for f in frames])
    cases = [(b, m) for b in (0.0, 0.3) for m in (False, True)]
    with ThreadPoolExecutor(4) as pool:
        for (b, m), (t, p) in zip(cases, pool.map(one, cases)):
            z = H * np.exp(-(p**2).sum(1))
            step = np.sqrt((np.diff(p, axis=0) ** 2).sum(1) + np.diff(z) ** 2) / np.diff(t)
            base = step[:6].mean()
            rows += [dict(R=R, b_over_s=b, normalise=int(m), x=f"{x:.4f}", y=f"{y:.4f}", r=f"{np.hypot(x, y):.4f}", speed_ratio=f"{v / base:.5f}")
                     for (x, y), v in zip((p[1:] + p[:-1]) / 2, step)]
    return rows


def main():
    rows = measure(27) + measure(36)
    with open(ROOT / "results" / "step2" / "speed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
