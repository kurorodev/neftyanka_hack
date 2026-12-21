"""Build a denser set of weak pipe labels from the RCS archives."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from geometry import frame, pipes
from recap import catalog, read_cloud

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sections-dense.npz"
# None of these stations contributed labels to the original 522 examples.
TEST = ("S008", "S011", "S020", "S021", "S073", "S104", "S130", "S134")


def extract(station):
    points, _ = read_cloud(station, limit=320000)
    points = points[np.linalg.norm(points, axis=1) < 16]
    if len(points) < 100:
        return []
    xyz, normals, rotation = frame(points)
    rng = np.random.default_rng(42)
    rows = []
    for axis in range(3):
        for obj in pipes(xyz, normals, axis, rotation, rng, budget=40000):
            if obj["support"] < 100 or obj["residual"] > min(.003, .055 * obj["radius"]):
                continue
            radial = obj["section"] - obj["center"] @ obj["basis"]
            sample = rng.choice(radial, size=512, replace=len(radial) < 512)
            rows.append((sample.astype("f4"), obj["radius"], station.name))
    return rows


if __name__ == "__main__":
    stations, _ = catalog(ROOT)
    train = [s for name, s in stations.items() if name not in TEST and s.count > 10000]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, batch in enumerate(pool.map(extract, train), 1):
            rows.extend(batch)
            if i % 20 == 0 or i == len(train):
                print(f"{i}/{len(train)} stations, {len(rows)} sections", flush=True)
    sections, radii, names = zip(*rows)
    with NamedTemporaryFile(dir=ROOT, delete=False) as out:
        np.savez_compressed(out, x=np.stack(sections), y=np.asarray(radii, dtype="f4"),
                            station=names, excluded=TEST)
    Path(out.name).replace(DATA)
    print(DATA.name, len(rows), len(set(names)), DATA.stat().st_size)
