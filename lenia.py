"""Asymptotic Lenia on a flat periodic square grid.

    du/dt = T(K * u) - u,     T(x) = exp(-(x - MU)^2 / (2 SIGMA^2))

Lengths are in pixels. The kernel radius R sets the resolution: doubling R on a
doubled grid is the same physical system sampled twice as finely.

Parameter values are the glider-supporting ones reported by Kojima et al.
(arXiv:2508.04167). Their paper prints T = 2 exp(...) - 1, but their notebook uses
T = exp(...), which keeps u in [0, 1]; that is the form used here.
"""
import numpy as np
from scipy import fft, interpolate, special

MU, SIGMA = 0.21, 0.018
RINGS = (5 / 6, 7 / 12, 1.0)   # ring heights, innermost first
RING_WIDTH = 0.15
R_REF = 36                     # kernel radius in the paper's setup, in pixels


def target(x):
    return np.exp(-((x - MU) ** 2) / (2 * SIGMA**2))


def kernel_profile(q):
    """Un-normalised kernel height at distance q = r / R."""
    q = np.asarray(q, float) * len(RINGS)
    ring = np.minimum(q.astype(int), len(RINGS) - 1)
    height = np.asarray(RINGS)[ring] * np.exp(-((q % 1 - 0.5) ** 2) / (2 * RING_WIDTH**2))
    return np.where(q < len(RINGS), height, 0.0)


def kernel_transform(R, n, sampling, subsamples=16):
    """Real-FFT of the unit-mass kernel on an n-by-n grid.

    sampling = "point"  one kernel value per pixel, as in most Lenia code
               "cell"   the kernel averaged over each pixel
               "sharp"  the same, with the blur of the averaging undone to sixth order
               "exact"  the continuum (Hankel) transform, which has no preferred
                        direction at all; only possible on a flat periodic plane
    """
    d = fft.fftfreq(n, 1 / n)
    if sampling == "exact":
        r = (np.arange(6000) + 0.5) / 6000 * R
        w = kernel_profile(r / R) * r
        k = 2 * np.pi / n * np.hypot(d[:, None], np.arange(n // 2 + 1)[None, :])
        ks = np.linspace(0, k.max(), 4000)
        h = np.array([(w * special.j0(q * r)).sum() for q in ks]) / w.sum()
        return interpolate.CubicSpline(ks, h)(k).astype(complex)
    if sampling == "point":
        offsets = [0.0]
    elif sampling in ("cell", "sharp"):
        offsets = (np.arange(subsamples) + 0.5) / subsamples - 0.5
    else:
        raise ValueError(f"unknown sampling {sampling!r}")
    k = np.zeros((n, n))
    for a in offsets:
        for b in offsets:
            k += kernel_profile(np.hypot(d[:, None] + a, d[None, :] + b) / R)
    k_hat = fft.rfft2(k / k.sum())
    if sampling == "sharp":
        s = 4 * np.sin(np.pi * np.abs(d) / n) ** 2         # minus the second difference
        f = 1 + s / 24 + 3 / 640 * s**2 + 5 / 7168 * s**3
        k_hat = k_hat * f[:, None] * f[None, : n // 2 + 1]
    return k_hat


class FlatLenia:
    """Simulator on an n-by-n periodic grid. Arrays are indexed u[y, x]."""

    def __init__(self, R=R_REF, n=None, dt=0.1, scheme="euler", sampling="cell"):
        self.R, self.n, self.dt, self.scheme = R, n or 4 * R, dt, scheme
        if scheme not in ("euler", "rk4"):
            raise ValueError(f"unknown scheme {scheme!r}")
        if self.n < 2 * R + 1:
            raise ValueError("grid is smaller than the kernel")
        self.kernel_hat = kernel_transform(R, self.n, sampling)

    def convolve(self, u):
        return fft.irfft2(self.kernel_hat * fft.rfft2(u), s=u.shape)

    def rhs(self, u):
        return target(self.convolve(u)) - u

    def step(self, u):
        dt, f = self.dt, self.rhs
        if self.scheme == "euler":
            return u + dt * f(u)
        k1 = f(u)
        k2 = f(u + dt / 2 * k1)
        k3 = f(u + dt / 2 * k2)
        k4 = f(u + dt * k3)
        return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def centroid(u):
    """Centre of mass (x, y) on the periodic grid.

    A first guess from the phase of the lowest Fourier mode is refined by the
    ordinary centre of mass in a window centred on it, so that the answer does
    not depend on where the pattern sits relative to the grid edge.
    """
    n = u.shape[0]
    i = np.arange(n)
    w = np.exp(2j * np.pi * i / n)
    c = np.array([np.angle((u.sum(0) * w).sum()), np.angle((u.sum(1) * w).sum())]) * n / (2 * np.pi)
    for _ in range(3):
        dx = (i - c[0] + n / 2) % n - n / 2
        dy = (i - c[1] + n / 2) % n - n / 2
        c = c + np.array([(u.sum(0) * dx).sum(), (u.sum(1) * dy).sum()]) / u.sum()
    return c % n
