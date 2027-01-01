"""Step 2: send one glider over one bump and compare its turn with the geodesic's.

    python3 experiments/step2_one_bump.py scan      all offsets at two resolutions
    python3 experiments/step2_one_bump.py checks    finer grid, finer time step, other approach angles
    python3 experiments/step2_one_bump.py finest    a few key cases at R = 72 (needs about 6 GB of memory)

Each part writes its own CSV files to results/step2/.
"""
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from curved import CurvedLenia, geodesic_deflection

OUT = ROOT / "results" / "step2"
R_OVER_S = 0.25
OFFSETS = np.round(np.arange(0, 1.55, 0.1), 2)


def groups(part):
    """(simulator settings, list of (b, normalise, approach angle))"""
    both = (False, True)
    if part == "scan":
        for R in (27, 36):
            for H in (0.5, 1.0):
                yield dict(H=H, R=R), [(b, m, 0.0) for b in OFFSETS for m in both]
    elif part == "checks":
        few = (0.3, 0.9)
        for H in (0.5, 1.0):
            yield dict(H=H, R=36), [(b, m, a) for a in (10.0, 22.5, 37.5) for b in few for m in both]
            yield dict(H=H, R=27, dt=0.05), [(b, m, 0.0) for b in few for m in both]
            yield dict(H=H, R=54, store=False, workers=4), [(b, m, 0.0) for b in few for m in both]
    elif part == "finest":
        yield dict(H=1.0, R=72, store=False, workers=3), [(0.3, False, 0.0), (0.9, False, 0.0), (0.4, True, 0.0)]
        yield dict(H=1.0, R=72, store=False, workers=2), [(0.2, False, 0.0), (0.7, False, 0.0)]
        yield dict(H=1.0, R=54, store=False, workers=2), [(0.2, False, 0.0), (0.7, False, 0.0)]
    else:
        raise SystemExit(__doc__)


def main(part):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, tracks, t0 = [], [], time.time()
    for setting, jobs in groups(part):
        sim = CurvedLenia(R_over_s=R_OVER_S, **setting)
        geodesic = dict(zip(sorted({j[0] for j in jobs}), geodesic_deflection(sim.H, sorted({j[0] for j in jobs}))))
        with ThreadPoolExecutor(sim.workers) as pool:
            results = list(pool.map(lambda j: sim.run(*j), jobs))
        for (b, normalise, approach), r in zip(jobs, results):
            key = dict(h_over_s=sim.H, R_over_s=R_OVER_S, R=sim.R, dt=sim.dt, normalise=int(normalise), approach=approach, b_over_s=b)
            rows.append(dict(key, status=r["status"], glider_deg=f"{r['deflection']:.4f}", geodesic_deg=f"{geodesic[b]:.4f}",
                             difference_deg=f"{r['deflection'] - geodesic[b]:.4f}",
                             mass_min=f"{r['mass'].min():.4f}", mass_max=f"{r['mass'].max():.4f}"))
            if part == "scan" and sim.R == 36:
                k = np.r_[0:len(r["t"]):3]
                tracks += [dict(h_over_s=sim.H, normalise=int(normalise), b_over_s=b, t=f"{t:g}", x=f"{x:.5f}", y=f"{y:.5f}", mass=f"{m:.5f}")
                           for t, x, y, m in zip(r["t"][k], r["x"][k], r["y"][k], r["mass"][k])]
        print(f"{setting} done, {time.time() - t0:.0f} s", flush=True)
        for name, data in ((part, rows), ("tracks", tracks)):
            if data:
                with open(OUT / f"{name}.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, data[0].keys())
                    w.writeheader()
                    w.writerows(data)
        del sim


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
