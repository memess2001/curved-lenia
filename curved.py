"""Asymptotic Lenia on the bell-shaped bump z = h exp(-r^2 / sigma^2).

The state lives on a square grid in the map coordinates (x, y). The kernel uses
geodesic distance and the true surface area. Inside this module lengths are in
units of sigma unless a name says pixels, and H = h / sigma.
"""
import ctypes
import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import interpolate, ndimage

from glider import reference_glider
from lenia import MU, R_REF, SIGMA, kernel_profile, target  # noqa: F401

HERE = Path(__file__).parent
FLAT_BEYOND = 3.0          # the surface is treated as flat at r > 3 sigma
EPS = 1e-6                 # pixels with u below this do not contribute


# ---------------------------------------------------------------- geometry

def geodesic_rhs(s, H):
    """d/dt of (x, y, x', y') along a geodesic. Works on arrays."""
    x, y, a, b = s
    g = H * np.exp(-x * x - y * y)
    q = g * ((4 * x * x - 2) * a * a + 8 * x * y * a * b + (4 * y * y - 2) * b * b)
    q = q / (1 + 4 * g * g * (x * x + y * y))
    return np.array([a, b, 2 * x * g * q, 2 * y * g * q])


def follow_geodesic(s, H, length, steps):
    dt = length / steps
    for _ in range(steps):
        k1 = geodesic_rhs(s, H)
        k2 = geodesic_rhs(s + dt / 2 * k1, H)
        k3 = geodesic_rhs(s + dt / 2 * k2, H)
        k4 = geodesic_rhs(s + dt * k3, H)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def curvature(r, H):
    """Gaussian curvature of the bump, in units of 1 / sigma^2."""
    g2 = (H * np.exp(-r * r)) ** 2
    return 4 * g2 * (1 - 2 * r * r) / (1 + 4 * r * r * g2) ** 2


def steered_rhs(s, H, turning):
    """Geodesic motion plus a turn rate of turning * dK/dn, n being the unit normal on the left.

    s = (x, y, x', y') with unit speed along the surface.
    """
    x, y, a, b = s
    out = geodesic_rhs(s, H)
    r = np.hypot(x, y) + 1e-12
    dK = (curvature(r + 1e-4, H) - curvature(r - 1e-4, H)) / 2e-4
    zx, zy = -2 * x * H * np.exp(-r * r), -2 * y * H * np.exp(-r * r)
    climb, w = zx * a + zy * b, np.sqrt(1 + zx * zx + zy * zy)
    nx, ny = -(b + zy * climb) / w, (a + zx * climb) / w
    rate = turning * dK * (x * nx + y * ny) / r
    return out + np.array([0 * a, 0 * a, rate * nx, rate * ny])


def geodesic_path(H, b, turning=0.0, start=-3.5, steps=4000):
    """Arc length and states (x, y, x', y') of a path launched along +x at (start, b).

    b and turning can be arrays; they are broadcast against each other.
    """
    b, turning = np.broadcast_arrays(np.asarray(b, float), turning)
    s = np.array([np.full_like(b, start), b, np.ones_like(b), np.zeros_like(b)])
    dt, path = (2 * abs(start) + 3 * H) / steps, [s]
    for _ in range(steps):
        k1 = steered_rhs(s, H, turning)
        k2 = steered_rhs(s + dt / 2 * k1, H, turning)
        k3 = steered_rhs(s + dt / 2 * k2, H, turning)
        k4 = steered_rhs(s + dt * k3, H, turning)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(s)
    return dt * np.arange(steps + 1), np.array(path)


def geodesic_deflection(H, b, turning=0.0):
    """Change of heading (degrees) of a point launched along +x at offset b.

    With turning = c (R / sigma)^2 the point also turns at the rate c R^2 dK/dn, the
    lowest-order correction allowed by symmetry for a mirror-symmetric body of size R.
    """
    heading = np.unwrap(np.arctan2(*geodesic_path(H, b, turning)[1][:, [3, 2]].swapaxes(0, 1)), axis=0)
    return np.degrees(heading[-1])


def geodesic_distance(H, r, d, cos_a, steps=14):
    """Exact distance from (r, 0) to the point at map distance d and angle a (by shooting)."""
    sin_a = np.sqrt(np.maximum(0, 1 - cos_a**2))
    tx, ty = r + d * cos_a, d * sin_a
    vx, vy, zero, e = d * cos_a, d * sin_a, 0 * d, 1e-5
    end = lambda vx, vy: follow_geodesic(np.array([r + zero, zero, vx, vy]), H, 1.0, steps)[:2]
    for _ in range(12):
        x, y = end(vx, vy)
        ex, ey = tx - x, ty - y
        if max(abs(ex).max(), abs(ey).max()) < 1e-11:
            slope = -2 * r * H * np.exp(-r * r)
            return np.sqrt(vx**2 + vy**2 + (slope * vx) ** 2)
        x1, y1 = end(vx + e, vy)
        x2, y2 = end(vx, vy + e)
        a, c, b, f = (x1 - x) / e, (y1 - y) / e, (x2 - x) / e, (y2 - y) / e
        det = a * f - b * c
        vx, vy = vx + (f * ex - b * ey) / det, vy + (a * ey - c * ex) / det
    raise RuntimeError("geodesic shooting did not converge")


def ratio_table(H, rmax, dmax, shape=(128, 64, 64)):
    """Geodesic distance / straight chord, which is smooth, on a grid of (r, d, cos angle)."""
    r, d, c = np.meshgrid(np.linspace(0, rmax, shape[0]), np.linspace(0, dmax, shape[1]),
                          np.linspace(-1, 1, shape[2]), indexing="ij")
    if H == 0:
        return np.ones(shape, np.float32)
    d = np.maximum(d, 1e-3 * dmax)
    dist = geodesic_distance(H, r.ravel(), d.ravel(), c.ravel()).reshape(shape)
    dz = H * (np.exp(-r**2) - np.exp(-(r**2 + d**2 + 2 * r * d * c)))
    q = dist / np.sqrt(d**2 + dz**2)
    q[:, 0] = 1
    return np.ascontiguousarray(q, np.float32)


# ---------------------------------------------------------------- C kernel

class Geo(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in ("n", "c", "R", "nr", "nd", "nc", "nk", "m", "ns")] + \
               [(k, ctypes.c_double) for k in ("sigma", "H", "rmax", "dmax", "scale")] + \
               [(k, ctypes.c_void_p) for k in ("q", "k", "half")]


def _library(*flags):
    source = HERE / "curved_step.c"
    tag = hashlib.sha1(source.read_bytes() + " ".join(flags).encode()).hexdigest()[:12]
    lib = HERE / "runs" / f"curved_step_{tag}.so"
    if not lib.exists():
        lib.parent.mkdir(exist_ok=True)
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([os.environ.get("CC", "cc"), "-O3", "-ffast-math", "-march=native", "-shared", "-fPIC", *flags,
                        "-o", str(tmp), str(source), "-lm"], check=True)
        tmp.replace(lib)
    c = ctypes.CDLL(str(lib))
    c.distance.restype = ctypes.c_double
    c.distance.argtypes = [ctypes.c_void_p] + [ctypes.c_double] * 4
    return c


LIB = None
_p = lambda a: None if a is None else a.ctypes.data_as(ctypes.c_void_p)


class CurvedLenia:
    """Simulator for one bump. Use `run` to send a glider over it.

    R          kernel radius in pixels
    R_over_s   kernel radius / sigma
    store      True: precompute all weights (shared by many runs, memory ~ (R^2 / R_over_s)^2)
               False: compute weights only around the glider while it moves
    """

    def __init__(self, H, R_over_s, R=R_REF, dt=0.1, samples=4, store=True, reach=4.0, workers=6):
        global LIB
        LIB = LIB or _library()
        self.H, self.R, self.dt, self.sigma, self.workers = H, R, dt, R / R_over_s, workers
        self.R_over_s = R_over_s
        self.c = int(np.ceil(reach * self.sigma)) + 3 * R
        self.n = n = 2 * self.c + 1
        pad = np.arange(-R - 1, R + 2)
        self._half = np.floor(np.sqrt((R + 1) ** 2 - pad**2)).astype(np.int32)
        ns = int((2 * self._half + 1).sum())
        rmax, dmax = FLAT_BEYOND + 2 / self.sigma, 1.001 * R_over_s
        self._q = ratio_table(H, rmax, dmax)
        self._k = kernel_profile(np.linspace(0, 1, 60001)).astype(np.float32)
        self.geo = Geo(n=n, c=self.c, R=R, nr=self._q.shape[0], nd=self._q.shape[1], nc=self._q.shape[2],
                       nk=len(self._k), m=samples, ns=ns, sigma=self.sigma, H=H, rmax=rmax, dmax=dmax, scale=1.0,
                       q=self._q.ctypes.data, k=self._k.ctypes.data, half=self._half.ctypes.data)
        # flat stencil, also used to give the flat kernel unit mass
        ones, self._one = np.ones((2, 2, 2), np.float32), np.zeros(ns, np.float32)
        flat = Geo.from_buffer_copy(self.geo)
        flat.H, flat.q, flat.nr, flat.nd, flat.nc = 0.0, ones.ctypes.data, 2, 2, 2
        LIB.weights(ctypes.byref(flat), 0, 0, _p(self._one))
        self.geo.scale = 1 / self._one.sum(dtype=float)
        self._one *= self.geo.scale
        i = np.arange(n) - self.c
        self.r = np.hypot(i[:, None], i[None, :]) / self.sigma
        curved = (self.r <= FLAT_BEYOND) if H else np.zeros((n, n), bool)
        self._slot = np.where(curved, -2, -1).astype(np.int32)
        self._store = self._fill(curved) if store and H else None
        slope = 2 * self.r * H * np.exp(-self.r**2)
        self.area = np.sqrt(1 + slope**2)
        self.mass = self._mass_profile()

    def _fill(self, curved):
        k = int(FLAT_BEYOND * self.sigma)
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = (b <= a) & (np.hypot(a, b) / self.sigma <= FLAT_BEYOND)
        index = np.full(a.shape, -1, np.int32)
        index[keep] = np.arange(keep.sum())
        todo, store = np.argwhere(keep), np.empty((keep.sum(), self.geo.ns), np.float32)

        def work(part):
            for s in part:
                LIB.weights(ctypes.byref(self.geo), int(todo[s, 0]), int(todo[s, 1]), _p(store[s]))
        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(work, np.array_split(np.random.default_rng(0).permutation(len(todo)), 8 * self.workers)))
        y, x = np.nonzero(curved)
        y0, x0 = abs(y - self.c), abs(x - self.c)
        self._slot[y, x] = index[np.maximum(x0, y0), np.minimum(x0, y0)]
        return store

    def _mass_profile(self, nr=241, nd=1000, na=24):
        """Total kernel weight seen from a point at radius r, relative to the plane."""
        d = (np.arange(nd) + 0.5) / nd * self.R_over_s
        cosa = np.cos((np.arange(na) + 0.5) / na * np.pi)
        r = np.linspace(0, FLAT_BEYOND + 2 * self.R_over_s, nr)
        if self.H == 0:
            return r, np.ones(nr)
        flat = (kernel_profile(d / self.R_over_s) * d).sum() * na
        grid = [np.linspace(0, m, s) for m, s in zip((self.geo.rmax, self.geo.dmax), self._q.shape)] + \
               [np.linspace(-1, 1, self._q.shape[2])]
        q = interpolate.RegularGridInterpolator(grid, self._q)
        D, C = np.meshgrid(d, cosa, indexing="ij")
        out = np.ones(nr)
        for i, ri in enumerate(r):
            if ri > self.geo.rmax:
                continue
            r2 = ri**2 + D**2 + 2 * ri * D * C
            z2 = self.H * np.exp(-r2)
            dist = np.hypot(D, self.H * np.exp(-ri**2) - z2) * q((np.full_like(D, ri), D, C))
            out[i] = (kernel_profile(dist / self.R_over_s) * D * np.sqrt(1 + 4 * r2 * z2**2)).sum() / flat
        return r, out

    def convolve(self, u):
        """Kernel integral of a full field (un-normalised kernel); used for tests."""
        pad = self.R + 1
        if self._store is None and self.H:
            raise ValueError("needs store=True")
        box = np.array([pad, self.n - 1 - pad] * 2, np.int32)
        u, U, Ut = np.ascontiguousarray(u, float), np.zeros((self.n, self.n)), np.zeros((self.n, self.n))
        LIB.convolve(ctypes.byref(self.geo), _p(self._store), _p(self._slot), _p(self._one), _p(u), _p(U), _p(Ut),
                     _p(box), ctypes.c_double(EPS))
        return U

    def place(self, x, y, heading):
        """Reference glider centred at (x, y), in units of sigma, pointing at `heading` degrees."""
        ref = reference_glider()
        a, mid, s = np.radians(heading), ref.shape[0] / 2, R_REF / self.R
        i = np.arange(self.n) - self.c
        X, Y = np.meshgrid((i - x * self.sigma) * s, (i - y * self.sigma) * s)
        coords = [-np.sin(a) * X + np.cos(a) * Y + mid, np.cos(a) * X + np.sin(a) * Y + mid]
        return np.clip(ndimage.map_coordinates(ref, coords, order=5, mode="constant"), 0, 1)

    def run(self, b, normalise, approach=0.0, start=-3.5, every=10, max_time=None, watch=None):
        """Launch at map offset b (units of sigma) and follow the glider past the bump.

        normalise divides the kernel integral at each point by the kernel mass found there; a
        table (r, mass) can be given instead of True to use the mass profile of another surface.
        approach rotates the whole experiment by that many degrees relative to the grid.
        Returns a dict with the track (time, x, y in units of sigma, in the rotated-back
        frame), the final heading change and whether the glider survived. watch(t, u) is
        called at every sample if given.
        """
        a = np.radians(approach)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        u = self.place(*(rot @ [start, b]), approach)
        u[u < 1e-12] = 0
        U, Ut, n = np.zeros_like(u), np.zeros_like(u), self.n
        zinv = 1 / np.interp(self.r, *(self.mass if normalise is True else normalise)) if normalise else None
        on = u > EPS
        ys, xs = np.nonzero(on.any(1))[0], np.nonzero(on.any(0))[0]
        box = np.array([ys[0], ys[-1], xs[0], xs[-1]], np.int32)
        store, slot, owner = self._store, self._slot, None
        if store is None and self.H:
            slot = slot.copy()
            store = np.empty((int(1.6 * on.sum()), self.geo.ns), np.float32)
            owner = np.full(len(store), -1, np.int64)
        geo, eps = ctypes.byref(self.geo), ctypes.c_double(EPS)
        mass0 = (u * self.area).sum()
        track, mass, status = [], [], "still there"
        limit = max_time or 1.5 * (2 * abs(start) + 2 * self.H) / (0.0933 * self.R_over_s)
        for s in range(int(limit / self.dt) + 1):
            if s % every == 0:
                w = np.s_[box[0]:box[1] + 1, box[2]:box[3] + 1]
                m = u[w] * self.area[w]
                i, j = np.arange(box[0], box[1] + 1) - self.c, np.arange(box[2], box[3] + 1) - self.c
                p = rot.T @ [(m.sum(0) * j).sum(), (m.sum(1) * i).sum()] / m.sum() / self.sigma
                track.append((s * self.dt, *p))
                mass.append(m.sum() / mass0)
                if watch:
                    watch(s * self.dt, u)
                if not 0.5 < mass[-1] < 2:
                    status = "died" if mass[-1] <= 0.5 else "grew"
                    break
                if s and np.hypot(*p) > abs(start) and p @ (p - track[-2][1:]) > 0:
                    status = "passed"
                    break
            if owner is not None and LIB.roll(geo, _p(store), _p(slot), _p(owner), len(owner), _p(u), _p(box), eps):
                raise RuntimeError("weight window is full")
            LIB.convolve(geo, _p(store), _p(slot), _p(self._one), _p(u), _p(U), _p(Ut), _p(box), eps)
            code = LIB.advance(geo, _p(zinv), _p(u), _p(U), _p(box), ctypes.c_double(self.dt),
                               ctypes.c_double(MU), ctypes.c_double(SIGMA), eps)
            if code:
                status = "died" if code == 1 else "left the grid"
                break
        t, x, y = np.array(track).T
        out = dict(status=status, t=t, x=x, y=y, mass=np.array(mass), deflection=np.nan)
        if status == "passed":
            k = np.flatnonzero(np.hypot(x, y) > FLAT_BEYOND)
            k = k[k > len(x) // 2]                                   # the flat stretch after the bump
            final = np.degrees(np.arctan2(y[k[-1]] - y[k[0]], x[k[-1]] - x[k[0]]))
            turns = np.degrees(np.unwrap(np.arctan2(np.diff(y), np.diff(x))))[-1]
            out["deflection"] = float(final + 360 * np.round((turns - final) / 360))
        return out
