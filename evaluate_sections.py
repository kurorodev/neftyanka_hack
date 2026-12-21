"""Paired CPU checks on synthetic examples and stations excluded from training."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dense_sections import DATA, TEST
from generator import WEIGHTS, SectionVAE, refine, synthetic
from geometry import frame, pipes
from large_training import BATCH, STEPS, difficult, metrics
from recap import catalog, read_cloud

ROOT = WEIGHTS.parent


def load(path):
    model = SectionVAE()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


def synthetic_check(models):
    result = {}
    for key, fn, seed, n in (("reference", synthetic, 13017, 2048),
                              ("standard", synthetic, 73098, 8192),
                              ("difficult", difficult, 73099, 8192)):
        torch.manual_seed(seed)
        x, target = fn(n, "cpu")
        result[key] = dict(seed=seed, count=n, percent={
            name: (metrics(model, x, target) * 100).tolist() for name, model in models.items()})
        print(key, {k: np.round(v, 3).tolist() for k, v in result[key]["percent"].items()}, flush=True)
    return result


def compare_station(station, models, rows):
    cloud, _ = read_cloud(station, limit=200000)
    cloud = cloud[np.linalg.norm(cloud, axis=1) <= 10.]
    if len(cloud) < 100:
        return
    xyz, normals, rotation = frame(cloud)
    rng = np.random.default_rng(42)
    split = np.random.default_rng(12345)
    for axis in range(3):
        for obj in pipes(xyz, normals, axis, rotation, rng):
            section = obj["section"]
            basis = obj["basis"]
            record = {"station": station.name, "support": len(section)}
            order = split.permutation(len(section))
            n = len(order) // 4
            for key, fit, check in (("full", section, section),
                                    ("split", section[order[n:]], section[order[:n]])):
                def residual(item, points):
                    offset = points - item["center"] @ basis
                    return float(np.median(abs(np.linalg.norm(offset, axis=1) - item["radius"])))
                record[key] = {}
                for name, model in models.items():
                    item = dict(obj, center=obj["center"].copy(), method="geometry",
                                residual=residual(obj, fit))
                    refine(model, item, fit, basis)
                    record[key][name] = dict(mm=1000 * residual(item, check), method=item["method"])
            rows.append(record)


def aggregate(rows, names):
    return {key: {name: dict(
        mean_mm=float(np.mean([r[key][name]["mm"] for r in rows])),
        cvae=sum(r[key][name]["method"] == "cvae" for r in rows))
        for name in names} for key in ("full", "split")}


def compare(before, candidate):
    torch.set_num_threads(3)
    with np.load(DATA) as d:
        assert set(d["station"]).isdisjoint(TEST)
        dataset = dict(sections=len(d["x"]), stations=len(set(d["station"])))
    paths = dict(before=before, candidate=candidate)
    models = {k: load(v) for k, v in paths.items()}
    result = dict(steps=STEPS, batch=BATCH, dataset=dataset,
                  sha256={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()},
                  metric_order=["median_radius_pct", "p90_radius_pct", "median_center_pct_of_radius"],
                  synthetic=synthetic_check(models), stations={})
    stations, _ = catalog(ROOT)
    rows = []
    for name in TEST:
        start = len(rows)
        compare_station(stations[name], models, rows)
        subset = rows[start:]
        values = aggregate(subset, models) if subset else {}
        result["stations"][name] = dict(count=len(subset), **values)
        print(name, len(subset), [round(r["mean_mm"], 4) for r in values.get("full", {}).values()], flush=True)
    result["overall"] = dict(count=len(rows), **aggregate(rows, models))
    result["pairs"] = rows
    print("overall", result["overall"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, default=WEIGHTS)
    parser.add_argument("--candidate", type=Path, default=ROOT / "section-candidate.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation-large.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.before, args.candidate), indent=2, allow_nan=False) + "\n")
