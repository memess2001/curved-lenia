"""Step 1: on a flat plane, how much does the grid alone bend a glider's path?

A perfect simulation would keep every glider on its launch heading, so any change
of heading here is numerical error. Writes results/step1/*.csv.

    python3 experiments/step1_flat_plane.py
"""
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"          # one thread per worker process

import csv
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from glider import launch, reference_glider, track
from lenia import FlatLenia

OUT = ROOT / "results" / "step1"
TIME = 640                          # about 60 R of travel
# The grid repeats every 90 degrees and is mirror symmetric, so 0-45 covers all
# directions; 100 lies outside that range and must agree with its image, 10.
HEADINGS = (0, 5, 10, 15, 22.5, 30, 37.5, 45, 100)
BASE = dict(R=36, dt=0.1, scheme="euler", sampling="cell", kick=0.0, n_over_R=4)


def cases():
    for sampling in ("point", "cell", "sharp"):
        for R in (18, 36, 72):
            for h in HEADINGS:
                yield dict(BASE, test="grid", sampling=sampling, R=R, heading=h)
    for h in HEADINGS:
        yield dict(BASE, test="grid", sampling="exact", heading=h)
    for dt, scheme in ((0.05, "euler"), (0.1, "rk4")):
        for h in (10, 30):
            yield dict(BASE, test="time step", dt=dt, scheme=scheme, heading=h)
    yield dict(BASE, test="box size", n_over_R=6, heading=30)
    for k in (0.05, 0.1, 0.2):
        yield dict(BASE, test="kick", sampling="exact", kick=k, heading=0)


def run(c):
    n = c["n_over_R"] * c["R"]
    sim = FlatLenia(c["R"], n, c["dt"], c["scheme"], c["sampling"])
    u, dist, heading = track(sim, launch(c["R"], n, c["heading"], c["kick"]), TIME)
    change = heading - c["heading"]
    change = change - 360 * np.round(change[0] / 360)
    summary = dict(c, distance_R=dist[-1], heading_change_deg=change[-1],
                   worst_change_deg=abs(change).max(), speed_R=dist[-1] / (TIME - 1),
                   alive=bool(u.max() > 0.5))
    return summary, dist, change


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference_glider()
    todo = sorted(cases(), key=lambda c: -c["R"] * c["n_over_R"])
    with mp.Pool(min(6, mp.cpu_count())) as pool:
        done = pool.map(run, todo, chunksize=1)
    fmt = lambda v: f"{v:.6g}" if isinstance(v, (float, np.floating)) else v
    write(OUT / "summary.csv", [{k: fmt(v) for k, v in s.items()} for s, _, _ in done])
    write(OUT / "paths.csv", [
        dict(test=s["test"], sampling=s["sampling"], R=s["R"], heading=s["heading"], kick=s["kick"],
             distance_R=f"{d:.4f}", heading_change_deg=f"{h:.6f}")
        for s, dist, change in done if s["test"] in ("grid", "kick")
        for d, h in list(zip(dist, change))[:: 1 if s["test"] == "kick" else 5]])
    print("worst heading change over the run, any direction (degrees)")
    for sampling in ("point", "cell", "sharp", "exact"):
        for R in (18, 36, 72):
            v = [s["worst_change_deg"] for s, _, _ in done
                 if (s["test"], s["sampling"], s["R"]) == ("grid", sampling, R)]
            if v:
                speed = np.mean([s["speed_R"] for s, _, _ in done if (s["test"], s["sampling"], s["R"]) == ("grid", sampling, R)])
                print(f"  {sampling:5}  R={R:2}  {max(v):.5f}   mean speed {speed:.5f} R")
    for s, _, _ in done:
        if s["test"] != "grid":
            print(f"  {s['test']:9} n={s['n_over_R']}R dt={s['dt']} {s['scheme']:5} kick={s['kick']} heading={s['heading']}: "
                  f"change {s['heading_change_deg']:+.4f}  speed {s['speed_R']:.5f} R")
    for s, dist, change in done:
        if s["test"] == "kick":
            late = np.flatnonzero(abs(change - change[-1]) > 0.1)
            print(f"  kick {s['kick']}: within 0.1 degrees of its final heading after {dist[late[-1] + 1]:.1f} R")
    print("  10 vs 100 degrees:", *(f"{s['heading_change_deg']:+.5f}" for s, _, _ in done
          if s["test"] == "grid" and s["R"] == 36 and s["sampling"] == "cell" and s["heading"] in (10, 100)))
    print("  all alive:", all(s["alive"] for s, _, _ in done), " shortest run:", round(min(s["distance_R"] for s, _, _ in done), 1), "R")


if __name__ == "__main__":
    main()
