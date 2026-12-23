"""Local 2D catalogue: render model space, preserving source handles and drawing units."""
from collections import Counter
import gzip
import json
import sys
import traceback

from customer_dwg import CACHE


def sheet(path):
    import ezdxf
    from ezdxf.path import make_path
    from ezdxf import recover
    try:
        doc = ezdxf.readfile(path)
    except ezdxf.DXFError:
        doc, _ = recover.readfile(path)
    layers, paths, texts, skipped = {}, [], [], Counter()
    types = Counter()
    # Scanned/vectorized sheet sets also have unitless, sub-unit paper coordinates.
    tol = .00002 if abs(doc.header["$EXTMAX"][0]) < 10 else .25

    def draw(e, handle, inherited, depth=0):
        layer = e.dxf.layer if e.dxf.layer != "0" else inherited
        idx = layers.setdefault(layer, len(layers))
        kind = e.dxftype()
        try:
            if kind in ("INSERT", "DIMENSION", "LEADER", "MLEADER", "MULTILEADER") and depth < 8:
                if kind == "INSERT":
                    for attr in e.attribs:
                        draw(attr, handle, layer, depth+1)
                    if e.mcount > 1:
                        for item in e.multi_insert():
                            draw(item, handle, layer, depth+1)
                        return
                for item in e.virtual_entities():
                    draw(item, handle, layer, depth+1)
                return
            if kind in ("TEXT", "MTEXT", "ATTRIB"):
                t = e.plain_text()
                if not t.strip():
                    return
                if kind == "MTEXT":
                    p, h, angle = e.dxf.insert, e.dxf.char_height, e.get_rotation()
                else:
                    p = e.ocs().to_wcs(e.get_placement()[1])
                    h, angle = e.dxf.height, e.dxf.rotation
                texts.append([idx, handle, p.x, p.y, h, angle, t])
                return
            if kind == "LINE":
                pts = [e.dxf.start, e.dxf.end]
            elif kind in ("LWPOLYLINE", "POLYLINE", "ARC", "CIRCLE", "ELLIPSE", "SPLINE", "SOLID", "TRACE", "3DFACE"):
                pts = list(make_path(e).flattening(tol, segments=3))
            else:
                skipped[kind] += 1
                return
            if len(pts) >= 2:
                paths.append([idx, handle, *[round(v, 8) for p in pts for v in (p.x, p.y)]])
        except (ValueError, TypeError, ArithmeticError, AttributeError, IndexError, ezdxf.DXFError, NotImplementedError):
            skipped[kind] += 1

    for entity in doc.modelspace():
        types[entity.dxftype()] += 1
        draw(entity, entity.dxf.handle, "0")
    return dict(units=doc.units, paths=paths, texts=texts, layers=list(layers), skipped=skipped, types=types)


def process(row):
    out = CACHE/"catalogue"
    out.mkdir(exist_ok=True)
    name = str(row["number"])
    meta = out/(name+".json")
    if meta.exists() and json.loads(meta.read_text()).get("sha256") == row["sha256"]:
        return
    data = sheet(CACHE/row["dxf"])
    with gzip.open(out/(name+".gz"), "wt", encoding="utf-8", compresslevel=2) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    info = dict(sha256=row["sha256"], paths=len(data["paths"]), texts=len(data["texts"]),
                units=data["units"], skipped=data["skipped"], types=data["types"])
    meta.write_text(json.dumps(info, ensure_ascii=False))
    print(name, info["paths"], info["texts"], info["skipped"], flush=True)


if __name__ == "__main__":
    rows = json.loads((CACHE/"inventory.json").read_text())
    for r in rows:
        if r["archive"] and not r["duplicateOf"] and (len(sys.argv)==1 or str(r["number"]) in sys.argv):
            try:
                process(r)
            except Exception:
                print("FAILED", r["number"], flush=True)
                traceback.print_exc()
