"""Attach validated IFC4 files to an existing standalone ScanBIM demo."""
import argparse
import base64
import json
from pathlib import Path
import tempfile

from ifc_export import CLASSES, export, verify
from semantics import label_preview


def attach(page, checked=None):
    with page.open(encoding="utf-8") as src:
        line = next(s for s in src if s.startswith("const config="))
    config = json.loads(line.removeprefix("const config=").strip().removesuffix(";"))
    config["ifc"] = {}
    if checked:
        data = json.loads(checked.read_text(encoding="utf-8"))
        scene = config["scenes"][data["name"]]
        def original(rows):
            result = {}
            for o in rows:
                if o["type"] not in CLASSES or o["type"] == "bend":
                    continue
                copy = dict(o)
                copy.pop("scanCheck", None)
                copy.update(copy.pop("original", {}))
                result[o["id"]] = copy
            return result
        if scene["origin"] != data["origin"] or original(scene["objects"]) != original(data["objects"]):
            raise ValueError("Check data does not match the scene. Rebuild before embedding.")
        other = [o for o in scene["objects"] if o["type"] not in CLASSES]
        merged = sorted(other + data["objects"], key=lambda o: o["id"])
        if len(set(o["id"] for o in merged)) != len(merged):
            raise ValueError("Duplicate object IDs")
        scene["objects"] = merged
    with tempfile.TemporaryDirectory(dir=page.parent) as tmp:
        for name, scene in config["scenes"].items():
            objects = [o for o in scene["objects"] if o["type"] in CLASSES]
            if not objects:
                continue
            if name != "site":
                scene["semantic"] = label_preview(scene)
            path = Path(tmp)/"scene.ifc"
            if checked and name == data["name"] and checked.with_suffix(".ifc").exists():
                path = checked.with_suffix(".ifc")
                print(name, verify(path, scene, objects))
            else:
                print(name, end=" ")
                export(scene, path)
            config["ifc"][name] = base64.b64encode(path.read_bytes()).decode("ascii")
        template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
        out = Path(tmp)/"preview.html"
        content = json.dumps(config, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        out.write_text(template.replace("/*CONFIG*/null", content.replace("<", r"\u003c")), encoding="utf-8")
        out.replace(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("--checked", type=Path)
    args = parser.parse_args()
    attach(args.page, args.checked)
