"""A display-only oriented patch per sampled point, in scanner metres."""
import base64

import numpy as np
from scipy.spatial import cKDTree


def appearance(points):
    """XYZ stays untouched. Pack normals and radii separately from the BIM objects."""
    if len(points) < 12:
        return None
    tree = cKDTree(points)
    patches = np.empty((len(points), 4), dtype=np.int8)
    for start in range(0, len(points), 20000):
        chunk = points[start:start+20000]
        dist, idx = tree.query(chunk, k=12, workers=4)
        offsets = points[idx]-chunk[:, None, :]
        centered = offsets-offsets.mean(1, keepdims=True)
        eig, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
        normal = axes[:, :, 0]
        planar = (eig[:, 0] < .11*eig[:, 1]) & (eig[:, 1] > .025*eig[:, 2])
        # Do not extend patches across gaps or smooth corners of weakly sampled features.
        radius = np.minimum(dist[:, 4]*1.18, dist[:, 1]*2.8)
        radius = np.where(planar, np.minimum(radius, .12), np.minimum(radius*.55, .024))
        normal[~planar] = 0
        block = patches[start:start+len(chunk)]
        block[:, :3] = np.rint(normal*127)
        block[:, 3] = np.clip(np.rint(radius*1000), 1, 120)
    return base64.b64encode(patches.tobytes()).decode("ascii")


def preview_points(points):
    return points[::max(1, (len(points)+249999)//250000)]
