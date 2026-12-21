"""Triangulate observed surfaces using scan rays, with depth discontinuity rejection."""
import base64

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes


def site_surface(points, cell=.85):
    """Coarse envelope of continuous occupied regions, for orientation only."""
    grid = np.floor(points / cell).astype(np.int32)
    start = grid.min(0) - 4
    grid -= start
    dimensions = tuple(grid.max(0) + 5)
    keys = np.ravel_multi_index(grid.T, dimensions)
    counts = np.bincount(keys, minlength=np.prod(dimensions)).reshape(dimensions)
    density = ndimage.gaussian_filter(np.minimum(counts, 4).astype("f4"), .85)
    level = .37
    labels, _ = ndimage.label(density >= level)
    small = np.bincount(labels.ravel()) < 50
    small[0] = False
    density[small[labels]] = 0
    if density.max() <= level:
        return None
    vertices, faces, _, _ = marching_cubes(density, level=level)
    return pack_surface([((vertices + start + .5) * cell, faces)])


def triangulate(points, width):
    # The origin must be the individual scanner, before merging stations.
    if len(points) < 3:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int32)
    height = width // 2
    distance = np.linalg.norm(points, axis=1)
    u = np.arctan2(points[:, 1], points[:, 0]) * width / (2 * np.pi) + width / 2
    v = np.arcsin(np.clip(points[:, 2] / np.maximum(distance, 1.e-6), -1, 1)) * height / np.pi + height / 2
    col = u.astype(int) % width
    row = v.astype(int).clip(0, height - 1)
    # Choose the ray closest to each pixel centre. Link the last column to the first.
    error = (u - col - .5)**2 + (v - row - .5)**2
    order = np.argsort(error)[::-1]
    ids = np.full((height, width), -1, dtype=np.int32)
    ids[row[order], col[order]] = order
    right = np.roll(ids, -1, axis=1)
    a, b, c, d = (arr.ravel() for arr in (ids[:-1], right[:-1], ids[1:], right[1:]))
    # Prefer the diagonal that crosses the smaller depth jump.
    def jump(i, j):
        return np.where((i >= 0) & (j >= 0), abs(distance[i] - distance[j]), np.inf)
    flip = jump(a, d) < jump(b, c)
    triangles = np.concatenate([np.column_stack((a[flip], b[flip], d[flip])),
                                np.column_stack((a[flip], d[flip], c[flip])),
                                np.column_stack((a[~flip], b[~flip], c[~flip])),
                                np.column_stack((b[~flip], d[~flip], c[~flip]))])
    triangles = triangles[(triangles >= 0).all(1)]
    depths = distance[triangles]
    # Avoid bridging empty space between a foreground pipe and a wall behind it.
    steps = depths.mean(1) * (2 * np.pi / width)
    valid = (depths.min(1) > .3) & (np.ptp(depths, axis=1) < np.clip(steps * 2.6, .035, .29))
    triangles = triangles[valid]
    if len(triangles) > 40:
        # Remove disconnected flecks while preserving narrow connected runs.
        used, remap = np.unique(triangles, return_inverse=True)
        faces = remap.reshape(-1, 3)
        edges = coo_matrix((np.ones(len(faces)*2, dtype=bool),
                           (faces[:, :2].ravel(), faces[:, 1:].ravel())),
                           shape=(len(used), len(used)))
        _, labels = connected_components(edges, directed=False)
        triangles = triangles[np.bincount(labels)[labels[faces[:, 0]]] >= 16]
    used, remap = np.unique(triangles, return_inverse=True)
    return points[used], remap.reshape(-1, 3).astype(np.int32)


def pack_surface(parts):
    vertices, faces = [], []
    offset = 0
    for xyz, triangles in parts:
        if not len(triangles):
            continue
        vertices.append(xyz)
        faces.append(triangles + offset)
        offset += len(xyz)
    if not vertices:
        return None
    xyz = np.concatenate(vertices)
    indices = np.concatenate(faces)
    # Per-vertex light values from area-weighted normals. Faces are wound toward the scanner.
    p, q, r = xyz[indices].transpose(1, 0, 2)
    normals = np.cross(q - p, r - p)
    vertex_normals = np.zeros_like(xyz)
    for k in range(3):
        np.add.at(vertex_normals, indices[:, k], normals)
    vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1.e-10)
    light = .55 + .44 * abs(vertex_normals @ np.array([-.31, -.49, .81]))
    origin = xyz.min(0)
    scale = np.maximum(np.ptp(xyz, axis=0), 1.e-6) / 65535
    data = np.column_stack(((xyz - origin) / scale, light * 65535))
    return dict(origin=origin, scale=scale, triangles=len(indices),
                vertices=base64.b64encode(data.round().astype("<u2")).decode(),
                indices=base64.b64encode(indices.astype("<u4")).decode())
