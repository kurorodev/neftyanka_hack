"""Synthetic checks for the profile fitter. Run python -m unittest test_profiles."""
import unittest

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from columns import column_groups, trace_columns
from profiles import fit_profile, profiles


def section(seed=42):
    rng = np.random.default_rng(seed)
    n = 1400
    z = rng.uniform(-1.5, 1.5, n)
    web = np.column_stack((np.zeros(n), rng.uniform(-.16, .16, n), z))
    x = rng.uniform(-.1, .1, n)
    flanges = [np.column_stack((x, np.full(n, y), z)) for y in (-.16, .16)]
    return [p + rng.normal(0, .002, p.shape) for p in (web, *flanges)]


class ProfileTests(unittest.TestCase):
    def test_rotated_members(self):
        basis = Rotation.from_euler("z", .84).as_matrix()
        center = np.array([2., -3., .5])
        for order in ([1, 2, 0], [0, 2, 1], [0, 1, 2]):
            axis = order[2]
            xyz = np.vstack(section())[:, np.argsort(order)] + center
            tree = cKDTree(np.delete(xyz, axis, 1))
            face = dict(center=basis @ center, size=np.array([0., .28, 3.])[np.argsort(order)])
            (_, member), = profiles([face], basis, xyz, tree, axis)
            self.assertEqual(member["type"], "column" if axis == 2 else "beam")
            np.testing.assert_allclose(member["size"], [.2, .32, 3.], atol=.01)
            np.testing.assert_allclose(member["center"], face["center"], atol=.005)
            np.testing.assert_allclose(member["axis"], basis[:, axis])
            self.assertAlmostEqual(np.linalg.det(member["basis"]), 1.)
            self.assertLess(member["residual"], .003)

    def test_reject_incomplete_and_one_sided(self):
        web, lower, upper = section()
        for points in (web, np.vstack((web, lower)),
                       np.vstack((web, lower[lower[:, 0] > 0], upper[upper[:, 0] > 0])),
                       np.vstack((web, lower, upper[abs(upper[:, 2]) < .3]))):
            self.assertIsNone(fit_profile(points, .28, 3.))


class ColumnTests(unittest.TestCase):
    def setUp(self):
        self.basis = Rotation.from_euler("z", .84).as_matrix()
        self.objects = [dict(type="column", id=i, profile="I",
                             size=np.array([.2, .32, 1.]), length=1.,
                             basis=self.basis, center=np.array([0., 0., z]))
                        for i, z in enumerate((-2., 2.), 1)]

    def test_interrupted_column(self):
        points = np.vstack(section())
        trace_columns(self.objects, points[abs(points[:, 2]) > .45] @ self.basis.T)
        left, right = self.objects[2:]
        self.assertEqual(left["columnGroup"], right["columnGroup"])
        self.assertEqual(right["templateIds"], [1, 2])
        self.assertLessEqual(left["center"][2] + left["length"] / 2, -.25)
        self.assertGreaterEqual(right["center"][2] - right["length"] / 2, .25)
        for obj in (left, right):
            self.assertAlmostEqual(obj["size"][1], .32, delta=.01)
            self.assertLessEqual(abs(obj["center"][2]) + obj["length"] / 2, 1.5)

    def test_no_extension_without_scan_or_both_flanges(self):
        for points in (np.empty((0, 3)), np.vstack(section()[:2])):
            trace_columns(self.objects, points @ self.basis.T)
            self.assertEqual(len(self.objects), 2)

    def test_incompatible_templates(self):
        a, b = self.objects
        for changes in (dict(center=np.array([.08, 0., 2.])),
                        dict(size=np.array([.2, .46, 1.])), dict(basis=np.eye(3))):
            self.assertEqual(len(column_groups([a, dict(b, **changes)])), 2)


if __name__ == "__main__":
    unittest.main()
