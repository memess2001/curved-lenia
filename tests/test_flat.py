"""Run with: python3 -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from glider import find_glider, launch, reference_glider, track
from lenia import FlatLenia, centroid, kernel_profile, target


class Model(unittest.TestCase):
    def test_kernel_has_unit_mass_and_finite_range(self):
        for sampling in ("point", "cell", "exact"):
            sim = FlatLenia(R=18, sampling=sampling)
            np.testing.assert_allclose(sim.convolve(np.ones((72, 72))), 1, atol=1e-9)
        self.assertEqual(kernel_profile(1.0), 0)
        self.assertGreater(kernel_profile(0.99), 0)

    def test_convolution_matches_direct_sum(self):
        sim = FlatLenia(R=5, n=20, sampling="point")
        u = np.random.default_rng(0).random((20, 20))
        d = (np.arange(20) + 10) % 20 - 10
        k = kernel_profile(np.hypot(d[:, None], d[None, :]) / 5)
        direct = sum(k[a, b] * np.roll(u, (a, b), (0, 1)) for a in range(20) for b in range(20)) / k.sum()
        np.testing.assert_allclose(sim.convolve(u), direct, atol=1e-12)

    def test_schemes_converge_to_each_other(self):
        u0 = launch(18, 72, 20)
        def end(dt, scheme):
            sim, u = FlatLenia(R=18, dt=dt, scheme=scheme), u0
            for _ in range(round(4 / dt)):
                u = sim.step(u)
            return u
        ref = end(0.025, "rk4")
        e1, e2 = (abs(end(dt, "euler") - ref).max() for dt in (0.1, 0.05))
        self.assertAlmostEqual(e1 / e2, 2, delta=0.4)
        self.assertLess(abs(end(0.1, "rk4") - ref).max(), 1e-3)


class Tracking(unittest.TestCase):
    def test_centroid_across_the_periodic_edge(self):
        u = np.zeros((40, 40))
        u[39, 38] = u[1, 0] = 1.0                # straddles both edges
        off = (centroid(u) - [39, 0] + 20) % 40 - 20      # 40 and 0 are the same point
        np.testing.assert_allclose(off, 0, atol=1e-9)

    def test_track_recovers_a_known_motion(self):
        class Shift:                             # moves any pattern by (3, 1) pixels per step
            n, R, dt = 144, 36, 1.0
            step = staticmethod(lambda u: np.roll(u, (1, 3), (0, 1)))
        _, dist, heading = track(Shift, launch(36, 144), 100, every=2)
        np.testing.assert_allclose(heading, np.degrees(np.arctan2(1, 3)), atol=1e-9)
        self.assertAlmostEqual(dist[-1], 99 * np.hypot(3, 1) / 36)


class Glider(unittest.TestCase):
    def test_cached_glider_is_reproducible_and_mirror_symmetric(self):
        ref = reference_glider()
        np.testing.assert_allclose(find_glider(), ref, atol=1e-6)
        np.testing.assert_allclose(np.roll(ref[::-1], 1, 0), ref, atol=1e-6)

    def test_speed_and_straightness_with_isotropic_kernel(self):
        sim = FlatLenia(sampling="exact")
        u, dist, heading = track(sim, launch(36, 144, 30), 200)
        self.assertAlmostEqual(dist[-1] / 199 * 36, 3.38, delta=0.01)   # paper: about 3.4
        self.assertLess(abs(heading[20:] - 30).max(), 1e-3)
        self.assertGreater(u.max(), 0.9)


if __name__ == "__main__":
    unittest.main()
