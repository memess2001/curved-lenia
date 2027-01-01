"""Find, launch and track the glider on the flat plane."""
from pathlib import Path

import numpy as np
from scipy import ndimage

from lenia import MU, R_REF, SIGMA, FlatLenia, centroid, target

CACHE = Path(__file__).parent / "data" / "glider_R36.npy"


def find_glider(steps=5000, speed=3.4, width=15.0, relax_time=200.0):
    """Glider moving in +x, centred on the grid, at R = R_REF.

    Follows the idea of Kojima et al. (arXiv:2508.04167): a pattern moving rigidly
    at velocity v satisfies u - v.grad(u) - T(K*u) = 0, so minimise the squared
    residual from a Gaussian start (Adam), then let the dynamics remove what is left.
    """
    sim = FlatLenia(sampling="exact")
    n = sim.n
    i = np.arange(n) - n // 2
    u = np.exp(-(i[:, None] ** 2 + i[None, :] ** 2) / (2 * width**2))
    ddx = lambda a: 0.5 * (np.roll(a, -1, 1) - np.roll(a, 1, 1))
    m1, m2 = np.zeros_like(u), np.zeros_like(u)
    for s in range(1, steps + 1):
        ku = sim.convolve(u)
        t = target(ku)
        res = u - speed * ddx(u) - t
        # gradient of sum(res^2): ddx is antisymmetric and the convolution symmetric
        grad = 2 * (res + speed * ddx(res) + sim.convolve(t * (ku - MU) / SIGMA**2 * res))
        m1 = 0.9 * m1 + 0.1 * grad
        m2 = 0.999 * m2 + 0.001 * grad**2
        rate = 1e-2 * 0.5 ** ((s - 1) // 1000)
        u = u - rate * (m1 / (1 - 0.9**s)) / (np.sqrt(m2 / (1 - 0.999**s)) + 1e-8)
    for _ in range(int(round(relax_time / sim.dt))):
        u = sim.step(u)
    cx, cy = centroid(u)
    return ndimage.shift(u, (n / 2 - cy, n / 2 - cx), order=5, mode="grid-wrap")


def reference_glider():
    """The cached reference glider, computed on first use."""
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        np.save(CACHE, find_glider())
    return np.load(CACHE)


def launch(R, n, heading=0.0, kick=0.0):
    """Reference glider resampled to kernel radius R, pointing at `heading` degrees.

    kick > 0 brightens its left side and dims its right side by up to that
    fraction, which breaks the mirror symmetry.
    """
    ref = reference_glider()
    a, mid = np.radians(heading), ref.shape[0] / 2
    i = (np.arange(n) - n / 2) * R_REF / R
    x, y = np.meshgrid(i, i)
    along, across = np.cos(a) * x + np.sin(a) * y, -np.sin(a) * x + np.cos(a) * y
    u = ndimage.map_coordinates(ref, [across + mid, along + mid], order=5, mode="constant")
    return np.clip(u * (1 + kick * np.tanh(across / (R_REF / 4))), 0, 1)


def track(sim, u, time, every=2.0):
    """Evolve u and return (final u, distance travelled, heading in degrees).

    Distance is in units of R. Heading is the direction of motion of the centroid
    over each sampling interval; distance is taken at the middle of the interval.
    """
    stride, n = int(round(every / sim.dt)), sim.n
    last, moves = centroid(u), []
    for s in range(1, int(round(time / sim.dt)) + 1):
        u = sim.step(u)
        if s % stride == 0:
            c = centroid(u)
            moves.append((c - last + n / 2) % n - n / 2)
            last = c
    moves = np.array(moves) / sim.R
    length = np.hypot(*moves.T)
    heading = np.degrees(np.unwrap(np.arctan2(moves[:, 1], moves[:, 0])))
    return u, np.cumsum(length) - length / 2, heading
