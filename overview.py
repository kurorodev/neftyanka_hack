"""Build the site preview once. Cache samples next to the project, never inside ZIPs."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from recap import catalog, read_cloud
from plant_project import ROOT


def preview_path(stations):
    signature = [(s, s.archive.stat().st_size, s.archive.stat().st_mtime_ns) for s in stations.values()]
    key = sha256(repr(signature).encode()).hexdigest()[:16]
    return ROOT / ".cache" / f"site-{key}.npy"


def build(stations, progress=print):
    path = preview_path(stations)
    if path.exists():
        return np.load(path, allow_pickle=False)
    parts = []
    for i, station in enumerate(stations.values(), 1):
        xyz, _ = read_cloud(station, limit=20_000)
        nearby = xyz[np.linalg.norm(xyz, axis=1) < 55]
        parts.append(nearby + station.origin)
        progress(f"{i}/{len(stations)} · {station.name}")
    points = np.concatenate(parts)
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        np.save(out, points)
    Path(out.name).replace(path)
    return points


if __name__ == "__main__":
    stations, _ = catalog(Path(__file__).parent)
    print(build(stations).shape)
