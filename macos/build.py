"""Create the self-contained Apple Silicon application. Run with Python 3.12."""
import hashlib
import os
import platform
import json
import plistlib
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "build/mac"
DEMO = os.environ.get("OSBIM_KM2_DEMO") == "1"
ASSEMBLY = os.environ.get("OSBIM_ASSEMBLY_DEMO") == "1"
APP = BUILD / ("OsBIM-Assembly.app" if ASSEMBLY else "OsBIM-Demo.app" if DEMO else "OsBIM.app")
SPARKLE = BUILD / "sparkle"
FEED = "https://raw.githubusercontent.com/kurorodev/neftyanka_hack/feature/macos-desktop/macos/appcast.xml"
ACCOUNT = "org.kurorodev.osbim.updates"


def run(*args):
    subprocess.run(args, check=True, cwd=ROOT)


def history():
    entries = json.loads((HERE / "versions.json").read_text())
    for item in entries:
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", item["version"]) or not item["changes"] or item["build"] < 1:
            raise ValueError("Invalid version entry")
    for new, old in zip(entries, entries[1:]):
        if (new["build"] <= old["build"] or
                tuple(map(int,new["version"].split("."))) <= tuple(map(int,old["version"].split(".")))):
            raise ValueError("Versions and build numbers must decrease from newest to oldest")
    return entries


def extract(name, url, checksum, directory):
    path = BUILD / name
    if not path.exists():
        run("curl", "-fsSL", "--retry", "2", "-o", path, url)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Bad checksum for {name}")
    directory.mkdir(exist_ok=True, parents=True)
    run("tar", "xf", path, "-C", directory)


SCENE_SHA256 = "dc239498623213ac6b27866bc95ae16848ed2f0af9b2a059eaaa9a5b4cc47d29"


def verify_scene(path):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SCENE_SHA256:
        raise ValueError("Missing or unexpected six-DWG demo scene for release")


def build():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Run on Apple Silicon with a native Python 3 interpreter")
    version = history()[0]
    scene = ROOT / "drawings/Assembly.scene"
    if not DEMO and not ASSEMBLY and scene.exists():
        verify_scene(scene)
    BUILD.mkdir(parents=True, exist_ok=True)
    extract("sparkle.tar.xz", "https://github.com/sparkle-project/Sparkle/releases/download/2.11.0/Sparkle-2.11.0.tar.xz",
            "34940e60a4f8a0b1c3bcbb8a6ecc15a0708b55d0b667e9a3bfc732df354bb89e", SPARKLE)
    deps = BUILD / "python"
    stamp = BUILD / "dependencies.sha256"
    lock = HERE / "requirements.lock"
    checksum = hashlib.sha256(lock.read_bytes() + (BUILD / "python.tar.gz").name.encode()).hexdigest()
    if not deps.exists() or not stamp.exists() or stamp.read_text() != checksum:
        if deps.exists():
            shutil.rmtree(deps)
        extract("python.tar.gz", "https://github.com/astral-sh/python-build-standalone/releases/download/"
                "20261215/cpython-3.12.16%2B20261215-aarch64-apple-darwin-install_only_stripped.tar.gz",
                "608715a9847420a9928bdf8d2fb8138b85fdd688880a5f957c25513160597255", BUILD)
        run(deps / "bin/python3", "-m", "pip", "install", "--no-compile", "--only-binary=:all:", "-r", lock)
        stamp.write_text(checksum)
    if APP.exists():
        shutil.rmtree(APP)
    contents = APP / "Contents"
    resources = contents / "Resources"
    code = resources / "app"
    code.mkdir(parents=True)
    (contents / "MacOS").mkdir()
    (contents / "Frameworks").mkdir()
    run("swiftc", "-parse-as-library", "-swift-version", "5", "-O", "-target", "arm64-apple-macosx14.0",
        "-F", SPARKLE, "-framework", "Sparkle", "-Xlinker", "-rpath", "-Xlinker", "@executable_path/../Frameworks",
        "-module-cache-path", BUILD / "modules", HERE / "main.swift", "-o", contents / "MacOS/OsBIM")
    run("ditto", SPARKLE / "Sparkle.framework", contents / "Frameworks/Sparkle.framework")
    shutil.copytree(deps, resources / "python", symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    shutil.copy2(HERE / "OsBIM.icns", resources)
    shutil.copytree(ROOT / "track2_ui", code / "track2_ui",
                    ignore=shutil.ignore_patterns(".DS_Store", "__pycache__", "*.map"))
    (code / "drawings").mkdir()
    for name in ("KU02.dxf", "KU02.pdf", "Review-plan.dxf", "Review-front.dxf"):
        shutil.copy2(ROOT / "drawings" / name, code / "drawings")
    if ASSEMBLY or (not DEMO and scene.is_file()):
        shutil.copy2(scene, code / "drawings/Assembly.scene")
    elif DEMO:
        shutil.copy2(ROOT / "drawings/KM2.scene", code / "drawings/KM2.scene")
    for path in ROOT.glob("*.py"):
        if not path.name.startswith(("test_", "benchmark_", "train", "evaluate_", "large_training")):
            shutil.copy2(path, code)
    for name in ("desktop/server.py", "workspace.ui", "section.pt", "Sample-workshop.laz", "Sample-vessel.laz", "Sample-catalog.ifc"):
        shutil.copy2(ROOT / name, code)
    info = dict(CFBundleName="Ось BIM", CFBundleDisplayName="Ось BIM", CFBundleExecutable="OsBIM",
                CFBundleIdentifier="org.kurorodev.osbim", CFBundleIconFile="OsBIM.icns", CFBundlePackageType="APPL",
                CFBundleDevelopmentRegion="ru", CFBundleLocalizations=["ru"], NSHighResolutionCapable=True,
                LSMinimumSystemVersion="14.0", CFBundleShortVersionString=version["version"],
                CFBundleVersion=str(version["build"]), SUFeedURL=FEED, SUEnableAutomaticChecks=False,
                SUVerifyUpdateBeforeExtraction=True, SURequireSignedFeed=True,
                SURequireFeedBundleIdentifier=True, SUPublicEDKey=(HERE / "sparkle.pub").read_text().strip(),
                NSAppTransportSecurity=dict(NSAllowsLocalNetworking=True))
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    run("swiftc", "-O", "-module-cache-path", BUILD / "modules", HERE / "drawing_ocr.swift",
        "-o", code / "drawing_ocr")
    run("codesign", "--force", "--sign", "-", code / "drawing_ocr")
    run("codesign", "--force", "--sign", "-", APP)
    run("codesign", "--verify", "--deep", "--strict", APP)
    print(APP)


if __name__ == "__main__":
    build()
