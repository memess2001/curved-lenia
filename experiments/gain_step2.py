"""How much of the turn comes from the gain that pointwise normalisation applies?

Dividing by the local kernel mass Z(r) multiplies the input of the glider by 1 / Z(r). Here the
same gain is applied on a flat plane, where a point would go straight, so any turn is due to the
gain alone.

    python3 experiments/gain_step2.py          writes results/step2/gain_only.csv
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from curved import CurvedLenia

R, R_OVER_S = 36, 0.25


def main():
    flat = CurvedLenia(0.0, R_OVER_S, R=R)
    cases = [(H, round(b, 1)) for H in (0.5, 1.0) for b in np.arange(0, 1.51, 0.1)]
    mass = {H: CurvedLenia(H, R_OVER_S, R=R, store=False).mass for H in (0.5, 1.0)}
    with ThreadPoolExecutor(4) as pool:
        runs = list(pool.map(lambda c: flat.run(c[1], mass[c[0]]), cases))
    with open(ROOT / "results" / "step2" / "gain_only.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h_over_s", "R_over_s", "R", "b_over_s", "status", "turn_deg"])
        w.writerows([H, R_OVER_S, R, b, r["status"], f"{r['deflection']:.4f}"] for (H, b), r in zip(cases, runs))


if __name__ == "__main__":
    main()
