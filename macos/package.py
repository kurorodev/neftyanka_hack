"""Prepare the local DMG and signed feed. This script never publishes files."""
from pathlib import Path
import plistlib
import subprocess
import tempfile
from xml.etree import ElementTree as ET

from build import APP, BUILD, HERE, SPARKLE, ACCOUNT, history, run, verify_scene

NAMESPACE = "http://www.andymatuschak.org/xml-namespaces/sparkle"
RELEASES = "https://github.com/kurorodev/neftyanka_hack/releases"


def feed(version, image, signature, destination):
    ET.register_namespace("sparkle", NAMESPACE)
    root = ET.Element("rss", version="2.0")
    channel = ET.SubElement(root, "channel")
    ET.SubElement(channel, "title").text = "Ось BIM — macOS"
    ET.SubElement(channel, f"{{{NAMESPACE}}}bundleIdentifier").text = "org.kurorodev.osbim"
    item = ET.SubElement(channel, "item")
    name = version["version"]
    ET.SubElement(item, "title").text = f"Ось BIM {name}"
    ET.SubElement(item, "description").text = "<br>".join(version["changes"])
    for key, value in [("version", str(version["build"])), ("shortVersionString", name), ("minimumSystemVersion", "14.0")]:
        ET.SubElement(item, f"{{{NAMESPACE}}}{key}").text = value
    if image:
        enclosure = ET.SubElement(item, "enclosure", url=f"{RELEASES}/download/mac-v{name}/{image.name}",
                                  length=str(image.stat().st_size), type="application/octet-stream")
        enclosure.set(f"{{{NAMESPACE}}}edSignature", signature)
    else:
        ET.SubElement(item, "link").text = RELEASES
    ET.indent(root)
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)
    signer = SPARKLE / "bin/sign_update"
    run(signer, "--account", ACCOUNT, destination)
    run(signer, "--account", ACCOUNT, "--verify", destination)


def main():
    current = history()[0]
    verify_scene(APP / "Contents/Resources/app/drawings/Assembly.scene")
    info = plistlib.loads((APP / "Contents/Info.plist").read_bytes())
    public = subprocess.check_output([SPARKLE / "bin/generate_keys", "--account", ACCOUNT, "-p"], text=True).strip()
    if public != info["SUPublicEDKey"]:
        raise ValueError("This Mac does not have the original update signing key")
    if info["CFBundleVersion"] != str(current["build"]) or info["CFBundleShortVersionString"] != current["version"]:
        raise ValueError("Rebuild OsBIM.app before packaging")
    run("codesign", "--verify", "--deep", "--strict", APP)
    image = BUILD / f'OsBIM-{current["version"]}-arm64.dmg'
    with tempfile.TemporaryDirectory(dir=BUILD) as folder:
        run("ditto", APP, Path(folder) / APP.name)
        (Path(folder) / "Applications").symlink_to("/Applications")
        run("hdiutil", "create", "-ov", "-volname", "Ось BIM", "-srcfolder", folder,
            "-fs", "HFS+", "-format", "UDZO", image)
    run("hdiutil", "verify", image)
    signer = SPARKLE / "bin/sign_update"
    signature = subprocess.check_output([signer, "--account", ACCOUNT, "-p", image], text=True).strip()
    run(signer, "--account", ACCOUNT, "--verify", image, signature)
    feed(current, image, signature, BUILD / "appcast.xml")
    # The first branch can advertise the installed version without any public asset.
    if current["build"] == 1 and not (HERE / "appcast.xml").exists():
        feed(current, None, None, HERE / "appcast.xml")
    print(image)


if __name__ == "__main__":
    main()
