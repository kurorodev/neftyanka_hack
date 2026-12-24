"""Build the x64 workstation using Python 3.12 and .NET Framework 4.8."""
import hashlib
import json
import re
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "build" / "windows"
CACHE = BUILD / "cache"
OUTPUT = BUILD / "OsBIM"
WEBVIEW = "1.0.3537.50"
PYTHON = "3.12.10"
TORCH = "2.8.0+cpu"


def download(name, url, sha256):
    path = CACHE / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        path.unlink()
        raise RuntimeError(f"Bad SHA-256 for {name}")
    return path


def metadata():
    entries = json.loads((HERE / "versions.json").read_text(encoding="utf-8"))
    previous = None
    notes = []
    for item in entries:
        name, number = item["version"], item["build"]
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", name) or not item["changes"]:
            raise ValueError("Invalid version or missing release notes")
        version = tuple(map(int, name.split(".")))
        if not 0 < number < 65535 or max(version) >= 65535:
            raise ValueError("Invalid Windows build")
        if previous and (version >= previous[0] or number >= previous[1]):
            raise ValueError("Versions and build numbers must be newest first")
        previous = version, number
        notes.append(f"{name} · сборка {number}\n" + "\n".join("• " + line for line in item["changes"]))
    name, number = entries[0]["version"], entries[0]["build"]
    (BUILD / "history.txt").write_text("\n\n".join(notes[:5]), encoding="utf-8")
    (BUILD / "Product.cs").write_text(f"""
[assembly: System.Reflection.AssemblyVersion("{name}.{number}")]
[assembly: System.Reflection.AssemblyFileVersion("{name}.{number}")]
[assembly: System.Reflection.AssemblyInformationalVersion("{name}")]
internal static class Product {{
    public const string Version = "{name}";
    public const int Build = {number};
}}
""", encoding="utf-8")


def launcher():
    metadata()
    sdk = download(f"webview-{WEBVIEW}.zip",
                   f"https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/{WEBVIEW}/"
                   f"microsoft.web.webview2.{WEBVIEW}.nupkg",
                   "5ea526bbd728adda0da4d31219267e96460494a427e4894c4e09d9f320f4b9aa")
    refs = ["System.Web.Extensions.dll", "System.Drawing.dll", "System.Windows.Forms.dll"]
    with ZipFile(sdk) as package:
        for folder, dll in [("build/native/x64", "WebView2Loader.dll"),
                            ("lib/net462", "Microsoft.Web.WebView2.Core.dll"),
                            ("lib/net462", "Microsoft.Web.WebView2.WinForms.dll")]:
            (OUTPUT / dll).write_bytes(package.read(f"{folder}/{dll}"))
            if folder.startswith("lib/"):
                refs.append(dll)
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe" if os.name == "nt" else "mcs"
    subprocess.run([compiler, "-nologo", "-target:winexe", "-platform:x64", "-optimize+",
                    "-out:OsBIM.exe", f"-win32icon:{HERE / 'OsBIM.ico'}", "-codepage:65001",
                    *(f"-r:{ref}" for ref in refs), f"-resource:{BUILD / 'history.txt'},history",
                    BUILD / "Product.cs", HERE / "Versions.cs", HERE / "Workstation.cs"], cwd=OUTPUT, check=True)
    shutil.copy2(HERE / "OsBIM.exe.config", OUTPUT)


def runtime():
    dest = OUTPUT / "runtime"
    archive = f"python-{PYTHON}-embed-amd64.zip"
    python = download(archive, f"https://www.python.org/ftp/python/{PYTHON}/{archive}",
                      "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3")
    with ZipFile(python) as package:
        package.extractall(dest)
    (dest / "python312._pth").write_text(
        "python312.zip\n.\n..\\app\nLib\\site-packages\nimport site\n", encoding="ascii")
    pip = [sys.executable, "-m", "pip"]
    target = ["--platform", "win_amd64", "--python-version", "3.12", "--implementation", "cp",
              "--abi", "cp312", "--only-binary=:all:", "--progress-bar", "off"]
    wheel = CACHE / f"torch-{TORCH}-cp312-cp312-win_amd64.whl"
    if not wheel.exists():
        subprocess.run([*pip, "download", *target, "--no-deps", "--dest", CACHE, "--index-url",
                        "https://download.pytorch.org/whl/cpu", f"torch=={TORCH}"], check=True)
    subprocess.run([*pip, "install", *target, "--no-compile", "--ignore-installed",
                    "--target", dest / "Lib/site-packages", "--find-links", CACHE,
                    "-r", ROOT / "requirements.txt", "-r", ROOT / "requirements-ifc.txt", "-r", ROOT / "requirements-cad.txt", wheel], check=True)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    app = OUTPUT / "app"
    app.mkdir(parents=True)
    launcher()
    runtime()
    shutil.copytree(ROOT / "track2_ui", app / "track2_ui",
                    ignore=shutil.ignore_patterns(".DS_Store", "__pycache__", "*.map"))
    (app / "drawings").mkdir()
    for name in ("KU02.dxf", "KU02.pdf", "Review-plan.dxf", "Review-front.dxf"):
        shutil.copy2(ROOT / "drawings" / name, app / "drawings")
    for path in ROOT.glob("*.py"):
        if not path.name.startswith(("test_", "benchmark_", "train", "evaluate_", "large_training")):
            shutil.copy2(path, app)
    for path in [ROOT / "desktop/server.py", ROOT / "workspace.ui", ROOT / "section.pt", ROOT / "Sample-workshop.laz", ROOT / "Sample-vessel.laz", ROOT / "Sample-catalog.ifc"]:
        shutil.copy2(path, app)
    print(OUTPUT / "OsBIM.exe")


if __name__ == "__main__":
    main()
