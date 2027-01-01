"""Run with: python3 -m unittest discover tests"""
import ctypes
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import curved
from curved import CurvedLenia, curvature, geodesic_deflection, geodesic_distance
from lenia import FlatLenia


class Geometry(unittest.TestCase):
    def test_no_bump_no_deflection(self):
        self.assertAlmostEqual(float(geodesic_deflection(0.0, 0.5)), 0)

    def test_deflection_agrees_with_clairaut_integral(self):
        # angle swept by a geodesic with closest approach b, from r^2 dphi/ds = b
        b, H = 0.5, 1.0
        w = np.concatenate([np.linspace(0, 6, 60001), np.linspace(6, 400, 40001)[1:]])
        r = np.hypot(b, w)
        f = b * (np.sqrt(1 + (2 * r * H * np.exp(-r * r)) ** 2) - 1) / r**2
        swept = np.degrees(2 * np.sum((f[1:] + f[:-1]) / 2 * np.diff(w)))
        self.assertAlmostEqual(float(geodesic_deflection(H, b)), -swept, places=3)

    def test_distance_is_symmetric_and_exact_along_a_meridian(self):
        H, r1, r2 = 1.0, 0.4, 0.8
        s = np.linspace(r1, r2, 20001)
        f = np.sqrt(1 + (2 * s * H * np.exp(-s * s)) ** 2)
        arc = np.sum((f[1:] + f[:-1]) / 2 * np.diff(s))
        out = geodesic_distance(H, np.array([r1]), np.array([r2 - r1]), np.array([1.0]))[0]
        back = geodesic_distance(H, np.array([r2]), np.array([r2 - r1]), np.array([-1.0]))[0]
        self.assertAlmostEqual(out, arc, places=6)
        self.assertAlmostEqual(out, back, places=6)


    def test_curvature(self):
        self.assertAlmostEqual(curvature(0.0, 0.7), 4 * 0.7**2)
        r = np.linspace(0, 8, 80001)                # total curvature of an asymptotically flat bump is zero
        f = curvature(r, 0.7) * np.sqrt(1 + (2 * r * 0.7 * np.exp(-r * r)) ** 2) * r
        self.assertAlmostEqual(np.sum((f[1:] + f[:-1]) / 2 * np.diff(r)), 0, places=6)

    def test_steering_term_is_odd_and_linear_for_small_coefficients(self):
        base, up, down = (float(geodesic_deflection(0.5, 0.3, t)) for t in (0, 1e-4, -1e-4))
        self.assertAlmostEqual((up - base) / (base - down), 1, places=3)
        self.assertLess(up, base)                   # K falls off outwards, so c > 0 steers toward the top
        mirrored = float(geodesic_deflection(0.5, -0.3, 1e-2))
        self.assertAlmostEqual(mirrored, -float(geodesic_deflection(0.5, 0.3, 1e-2)), places=9)


class Kernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = CurvedLenia(1.0, 0.5, R=12)

    def test_distance_table(self):
        rng = np.random.default_rng(0)
        r, d, c = rng.uniform(0, 3, 2000), 0.5 * np.sqrt(rng.uniform(1e-3, 1, 2000)), rng.uniform(-1, 1, 2000)
        got = [curved.LIB.distance(ctypes.byref(self.sim.geo), a, 0.0, b * k, b * np.sqrt(1 - k * k)) for a, b, k in zip(r, d, c)]
        np.testing.assert_allclose(got, geodesic_distance(1.0, r, d, c), atol=1e-4 * 0.5)

    def test_kernel_mass_on_the_grid_matches_the_integral(self):
        got = self.sim.convolve(np.ones((self.sim.n,) * 2))
        inside = self.sim.r < 3.2
        want = np.interp(self.sim.r, *self.sim.mass)
        np.testing.assert_allclose(got[inside], want[inside], atol=3e-4)
        self.assertLess(want[self.sim.c, self.sim.c], 0.95)

    def test_without_a_bump_it_is_the_flat_kernel(self):
        sim = CurvedLenia(0.0, 0.5, R=12, samples=16)
        u = sim.place(0.3, -0.2, 25)
        flat = FlatLenia(12, sim.n, sampling="sharp")
        np.testing.assert_allclose(sim.convolve(u), flat.convolve(u), atol=2e-6)

    def test_convolution_respects_the_symmetries_of_the_bump(self):
        u = self.sim.place(0.7, 0.4, 25)
        U = self.sim.convolve(u)
        for turn in (lambda a: a[::-1], lambda a: a[:, ::-1], lambda a: a.T):
            np.testing.assert_allclose(self.sim.convolve(turn(u)), turn(U), atol=1e-12)


class Motion(unittest.TestCase):
    def test_straight_over_the_top_and_mirrored_offsets(self):
        sim = CurvedLenia(0.5, 0.5, R=18)      # at R = 12 the rings are too coarse for a steady glider
        self.assertAlmostEqual(sim.run(0.0, False)["deflection"], 0, places=6)
        left, right = sim.run(0.4, False), sim.run(-0.4, False)
        self.assertEqual(left["status"], "passed")
        self.assertAlmostEqual(left["deflection"], -right["deflection"], places=6)

    def test_stored_and_moving_window_weights_agree(self):
        a, b = (CurvedLenia(1.0, 0.5, R=12, store=s).run(0.5, True, max_time=40) for s in (True, False))
        np.testing.assert_allclose(a["y"], b["y"], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
