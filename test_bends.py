import unittest

import numpy as np

from bends import connect


def pipes():
    return [dict(id=i, type="pipe", axis=v, center=(np.array(v)*.7).tolist(), radius=.1, length=1.)
            for i, v in enumerate(([1., 0., 0.], [0., 1., 0.]), 1)]


def elbow():
    rng = np.random.default_rng(16)
    t = rng.uniform(0., np.pi/2, 3000)
    angle = rng.uniform(0., np.pi*2, len(t))
    d = .3 + .1*np.cos(angle)
    p = np.c_[.3-d*np.sin(t), .3-d*np.cos(t), .1*np.sin(angle)]
    return p + rng.normal(0, .001, p.shape)


class BendTests(unittest.TestCase):
    def test_radius_and_trimming(self):
        objects = pipes()
        connect(objects, elbow())
        a, b, bend = objects
        self.assertAlmostEqual(bend["bendRadius"], .3, delta=.005)
        self.assertEqual(bend["ends"], [-1, -1])
        for pipe, radial in zip((a, b), ("startDir", "endDir")):
            axis = np.array(pipe["axis"])
            np.testing.assert_allclose(pipe["center"] - axis*pipe["length"]/2,
                                       bend["bendOrigin"] + bend[radial]*bend["bendRadius"], atol=1e-6)
            np.testing.assert_allclose(pipe["center"] + axis*pipe["length"]/2, axis*1.2)
            self.assertEqual(pipe["original"]["length"], 1.)

    def test_crossing_without_curve(self):
        t, angle = np.meshgrid(np.linspace(-.4, .8, 120), np.linspace(0, 2*np.pi, 40))
        wall = np.c_[t.ravel(), .1*np.sin(angle.ravel()), .1*np.cos(angle.ravel())]
        objects = pipes()
        connect(objects, np.vstack([wall, wall[:, [1, 0, 2]]]))
        self.assertEqual(objects, pipes())

    def test_reject_incomplete_and_incompatible(self):
        points = elbow()
        for change, cloud in (({}, points[points[:, 0] > .14]),
                              (dict(radius=.15), points), (dict(center=[0., .7, .07]), points)):
            objects = pipes()
            objects[1].update(change)
            connect(objects, cloud)
            self.assertEqual(len(objects), 2)

    def test_end_used_once(self):
        objects = pipes()
        objects.append(dict(objects[1], id=3))
        connect(objects, elbow())
        self.assertEqual(len(objects), 4)


if __name__ == "__main__":
    unittest.main()
