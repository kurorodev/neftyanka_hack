"""Build a private, local DWG catalogue. Never write into a source directory."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/"build"/"customer-dwg"


LARGE_TM = "f439f642edfb80bb2cfcb8bdcdbc13f1118b5a8114871926f0a4206aa96ba636"


def converter(source):
    large = ROOT/"build/dwg-tools/libredwg-0.15/programs/dwg2dxf"
    if source.stem == LARGE_TM and large.is_file():
        return str(large)

    for path in (shutil.which("dwg2dxf"), "/opt/homebrew/bin/dwg2dxf", "/usr/local/bin/dwg2dxf"):
        if path and Path(path).is_file():
            return path
    raise ValueError("Для DWG нужен локальный dwg2dxf из LibreDWG. На Mac выполните brew install libredwg.")


def convert(source, dest, timeout=300):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp)/"drawing.dxf"
        with tempfile.TemporaryFile() as log:
            proc = subprocess.run([converter(source), "-v0", "-o", str(target), str(source.resolve())],
                                  cwd=tmp, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            log.seek(0)
            message = log.read(500).decode("utf-8", "replace")
        if not target.is_file() or target.stat().st_size < 60:
            raise ValueError(f"LibreDWG ({proc.returncode}) {message[:160]}")
        with target.open("rb") as f:
            f.seek(-60, 2)
            if not f.read().rstrip().endswith(b"EOF"):
                target.replace(dest.with_suffix(".partial"))
                raise ValueError(f"Неполный DXF ({proc.returncode}) {message[:140]}")
        target.replace(dest)
        return proc.returncode


def sources(root):
    for p in sorted(root.glob("*.dwg")):
        yield "", p.name, p
    for archive in sorted((root/"archive").glob("*.rar")):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["bsdtar", "-xf", str(archive.resolve()), "-C", tmp, "--no-same-owner",
                            "--no-same-permissions", "*.dwg"], check=True)
            files = sorted(Path(tmp).rglob("*"))
            if not any(f.suffix.lower() == ".dwg" for f in files):
                raise ValueError(f"В архиве {archive.name} нет извлечённых DWG.")
            for p in files:
                if p.suffix.lower() == ".dwg" and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(Path(tmp).resolve()):
                    yield archive.name, p.relative_to(tmp).as_posix(), p


def write_report(rows, folder):
    (folder/"inventory.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    with (folder/"inventory.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def prepare(root=ROOT, folder=CACHE):
    folder.mkdir(exist_ok=True, parents=True)
    records, unique = [], {}
    for archive, name, p in sources(root):
        with p.open("rb") as stream:
            version = stream.read(6).decode("ascii", "replace")
            stream.seek(0)
            key = hashlib.file_digest(stream, "sha256").hexdigest()
        row = dict(number=len(records)+1, archive=archive, name=name, bytes=p.stat().st_size,
                   version=version, sha256=key, duplicateOf=unique.get(key, {}).get("number", ""),
                   dxf=key+".dxf", status="pending", detail="")
        records.append(row)
        if key not in unique:
            unique[key] = row
            local = folder/(key+".dwg")
            if not local.exists():
                shutil.copyfile(p, local)
    if not records:
        raise ValueError("Нет DWG.")
    write_report(records, folder)
    print("Sources", len(records), "unique", len(unique), Counter(r["version"] for r in records), flush=True)
    for k, row in sorted(unique.items(), key=lambda item:item[1]["bytes"]):
        dest = folder/row["dxf"]
        try:
            code = 0 if dest.exists() else convert(folder/(k+".dwg"), dest)
            status, detail = "converted", str(code)
        except (ValueError, subprocess.TimeoutExpired) as exc:
            status, detail = "failed", str(exc)
        for record in records:
            if record["sha256"] == k:
                record.update(status=status, detail=detail)
        write_report(records, folder)
        print(row["number"], status, detail[:80], dest.stat().st_size if dest.exists() else 0, flush=True)
    print(Counter(r["status"] for r in records))


if __name__ == "__main__":
    prepare()
