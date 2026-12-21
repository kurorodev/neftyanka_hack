"""Pairwise regression check on local scans. The RCP poses are for scoring only."""
from pathlib import Path
import json
import numpy as np
from recap import catalog
from registration import Scan, raw_station, align, compare_rcp

ROOT = Path(__file__).resolve().parent
PAIRS = [
    ("S095", k) for k in ("S094","S097","S093","S096","S091")
] + [
    ("S094","S091"), ("S094","S097"), ("S093","S097"), ("S093","S096"),
    ("S097","S096"), ("S019","S020"), ("S130","S364"), ("S019","S008"),
    ("S008","S130"), ("S095","S130"), ("S093","S020")
]


def benchmark():
    stations = catalog(ROOT)[0]
    cache, results = {}, []
    for a, b in PAIRS:
        record = dict(anchor=a, moving=b)
        for key in (a, b):
            if key not in cache:
                cache[key] = Scan(raw_station(stations[key]))
        try:
            r, t, info = align(cache[a], cache[b])
        except ValueError as exc:
            record.update(accepted=False, reason=str(exc))
        else:
            record.update(accepted=True, **info, **compare_rcp(stations[a], stations[b], r, t))
        record["stationDistanceM"] = float(np.linalg.norm(np.subtract(stations[a].origin, stations[b].origin)))
        results.append(record)
        print(a, b, round(record["stationDistanceM"],2), record.get("translationMm", record.get("reason")), record.get("rotationDeg",""), flush=True)
    return results


if __name__ == "__main__":
    rows = benchmark()
    Path("registration-report.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    # Regression limits on these examples only. Never used by the alignment algorithm.
    if any(row["accepted"] and (row["stationDistanceM"] > 20 or row["translationMm"] > 50
                               or row["rotationDeg"] > .5) for row in rows):
        raise SystemExit("Проверить ошибочную привязку")
    if not all(row["accepted"] for row in rows[:2]):
        raise SystemExit("Не удалось воспроизвести демо S095")
