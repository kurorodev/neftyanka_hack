"""Local CAD catalogue. Import once; reconstruction uses cached engineering meshes."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

from cad_import import AXES, KINDS, read_ifc, read_step

ROOT = Path(__file__).resolve().parent
DEFAULT_CATALOG = (Path.home() / ".osbim" if ROOT.parent.name=="Resources" or ROOT.name=="app" else ROOT) / "cad_library"
DEMO_SOURCE = ROOT / "Sample-catalog.ifc"
FORMATS = {"ifc", "step", "stp"}


def demo_available():
    return DEMO_SOURCE.is_file() and all(importlib.util.find_spec(name) is not None
                                        for name in ("ifcopenshell", "trimesh", "rtree"))


def load_catalog(directory=DEFAULT_CATALOG):
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(Path(directory).glob("*.json"))]


def public_part(part):
    return {key: part[key] for key in ("id", "kind", "name", "source", "dimensions")}


def import_file(path, directory=DEFAULT_CATALOG, *, kind=None, axis="z", guid=None, source=None):
    path = Path(path)
    fmt = path.suffix.lower().lstrip(".")
    source = Path(source or path.name).name
    if fmt not in FORMATS or kind not in (*KINDS, None) or axis not in AXES:
        raise ValueError("Нужен IFC или STEP и поддерживаемый тип детали")
    if fmt != "ifc" and guid:
        raise ValueError("GlobalId используется только с IFC")
    try:
        import trimesh  # noqa: F401
        import rtree  # noqa: F401
    except ImportError as exc:
        raise ValueError("Установите requirements-cad.txt для работы с каталогом") from exc
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    parts, skipped = read_ifc(path, kind, axis, guid) if fmt == "ifc" else read_step(path, kind, axis)
    if not parts:
        raise ValueError("В CAD-файле нет подходящих деталей. " + "; ".join(skipped[:3]))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    added = []
    for part in parts:
        identity = f"{digest}/{part.get('guid', '')}/{part['kind']}/{axis}"
        key = hashlib.sha256(identity.encode()).hexdigest()[:24]
        part.update(id=key, source=source, sourceHash=digest)
        if fmt != "ifc":
            part["name"] = Path(source).stem
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                         suffix=".tmp", delete=False) as stream:
            target = Path(stream.name)
            json.dump(part, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        target.replace(directory / (key + ".json"))
        added.append(public_part(part))
    return dict(added=added, skipped=skipped, total=sum(1 for _ in directory.glob("*.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("import", help="Import CAD geometry")
    add.add_argument("file", type=Path)
    add.add_argument("--kind", choices=KINDS)
    add.add_argument("--axis", choices=AXES, default="z")
    add.add_argument("--guid", help="Select an IFC element by GlobalId")
    commands.add_parser("list", help="List local CAD parts")
    args = parser.parse_args()
    if args.command == "import":
        result = import_file(args.file, args.catalog, kind=args.kind, axis=args.axis, guid=args.guid)
    else:
        result = [public_part(p) for p in load_catalog(args.catalog)]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
