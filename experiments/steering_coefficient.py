"""Predict the steering coefficient c from the flat glider alone, with nothing fitted.

To first order in the gradient g = dK/dn of the Gaussian curvature, a glider on a curved
surface turns away from the geodesic at the rate c R^2 g. In coordinates (x, y) along and
across the geodesic, the gradient changes the kernel integral U = k * u by g L[u]:

    area       -1/6 k * (y^3 u)                         less surface on the more curved side
    distance   -1/24 int k'(w)/w (x'-x)^2 (y+y')(y^2+y'^2) u'     and shorter distances there
    gain       +M2/6 y U                                only if the kernel is normalised

Linearising du/dt = T(U) - u about the glider and projecting on psi, the null mode of the
adjoint that belongs to rotations, gives

    c = <psi, T'(U) L[u]> / (v R^2 <psi, du/dtheta>).

    python3 experiments/steering_coefficient.py            the formula
    python3 experiments/steering_coefficient.py direct     check: simulate with g L[u] added on a flat plane
"""
import sys
from pathlib import Path

import numpy as np
from scipy import fft, interpolate, special

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from glider import launch
from lenia import MU, SIGMA, centroid, kernel_profile, target


class Plane:
    def __init__(self, R=36, n=144):
        self.R, self.n = R, n
        r = (np.arange(24000) + 0.5) / 24000 * R
        w = kernel_profile(r / R) * r
        w /= w.sum()
        self.kx = 2 * np.pi * np.arange(n // 2 + 1) / n
        self.ky = 2 * np.pi * fft.fftfreq(n)[:, None]
        k = np.hypot(self.kx, self.ky)
        ks = np.linspace(0, k.max(), 2500)
        table = lambda f: interpolate.CubicSpline(ks, [f(q) for q in ks])(k)
        self.kernel = table(lambda q: (w * special.j0(q * r)).sum())
        slope = table(lambda q: -(w * r * special.j1(q * r)).sum())
        # transform of k'(w)/w x^2 = x dk/dx, by parts, so that the jumps between rings do no harm
        self.stretch = -self.kernel - self.kx**2 / np.where(k > 0, k, 1) * slope
        self.M2 = (w * r**2).sum()
        i = np.arange(n) - n / 2
        self.X, self.Y = np.meshgrid(i, i)

    def conv(self, k_hat, u):
        return fft.irfft2(k_hat * fft.rfft2(u), s=u.shape)

    def first_order(self, u):
        """The three parts of L[u]."""
        Y = self.Y
        m = [self.conv(self.stretch, Y**j * u) for j in range(4)]
        return dict(area=-self.conv(self.kernel, Y**3 * u) / 6,
                    distance=-(Y**3 * m[0] + Y**2 * m[1] + Y * m[2] + m[3]) / 24,
                    gain=self.M2 / 6 * Y * self.conv(self.kernel, u))


def rk4(f, u, dt):
    k1 = f(u)
    k2 = f(u + dt / 2 * k1)
    k3 = f(u + dt / 2 * k2)
    k4 = f(u + dt * k3)
    return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def coefficient(p):
    """(speed, {part: contribution to c})"""
    n, R = p.n, p.R
    mirror = lambda a: np.roll(a[::-1], 1, 0)
    dx = lambda a: p.conv(1j * p.kx, a)
    dy = lambda a: p.conv(1j * p.ky, a)
    rhs = lambda u: target(p.conv(p.kernel, u)) - u
    u = launch(R, n)
    for _ in range(600):
        u = rk4(rhs, u, 0.1)
    u = (u + mirror(u)) / 2
    u = p.conv(np.exp(-1j * p.kx * (n / 2 - centroid(u)[0])), u)
    ux, U = dx(u), p.conv(p.kernel, u)
    v = -(rhs(u) * ux).sum() / (ux * ux).sum()
    gain = -(U - MU) / SIGMA**2 * target(U)
    adjoint = lambda a: -v * dx(a) + p.conv(p.kernel, gain * a) - a
    # sideways shifts and rotations form a Jordan block: evolve until only it is left, then
    # one more application of the adjoint leaves the true null mode
    psi = dy(u)
    for _ in range(int(120 * R / v)):
        psi = rk4(adjoint, psi, 0.1)
        psi = (psi - mirror(psi)) / 2
    psi = adjoint(psi)
    rotation = p.Y * ux - p.X * dy(u)
    scale = v * R**2 * (psi * rotation).sum()
    return v, {k: (psi * gain * a).sum() / scale for k, a in p.first_order(u).items()}


def direct(p, strength, parts):
    """c measured from the path of a glider on a flat plane with g L[u] added, g = strength / R^3."""
    def heading(g):
        f = lambda u: target(p.conv(p.kernel, u) + g * sum(p.first_order(u)[k] for k in parts)) - u
        u, c = launch(p.R, p.n), []
        for s in range(651):
            if s % 10 == 0:
                c.append(centroid(u))
            u = rk4(f, u, 0.2)
        d = (np.diff(c, axis=0) + p.n / 2) % p.n - p.n / 2
        return np.cumsum(np.hypot(*d.T)), np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    g = strength / p.R**3
    (s, a), (t, b) = heading(g), heading(-g)
    k = (s > 4 * p.R) & (s < 11 * p.R)
    return np.polyfit(s[k], ((a - np.interp(s, t, b)) / 2)[k], 1)[0] / (g * p.R**2)


if __name__ == "__main__":
    p = Plane()
    if sys.argv[1:] == ["direct"]:
        for strength, parts in ((0.02, ("area", "distance")), (0.002, ("gain",))):
            print(f"{' + '.join(parts):15s} g R^3 = {strength}: c = {direct(p, strength, parts):+.4f}", flush=True)
    else:
        v, c = coefficient(p)
        print("  ".join(f"{k} {x:+.4f}" for k, x in c.items()))
        print(f"plain kernel       c = {c['area'] + c['distance']:+.4f}\nnormalised kernel  c = {sum(c.values()):+.4f}")
