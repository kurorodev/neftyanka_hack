"""Start the shipped server, import the sample through HTTP, and inspect its exports."""
import base64
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


def check(root):
    if root.suffix == ".app":
        root = root / "Contents/Resources"
        python = root / "python/bin/python3"
    else:
        python = root / "runtime/python.exe" if sys.platform == "win32" else sys.executable
    server = subprocess.Popen([python, "-E", "-s", "-B", "-X", "utf8", "app/server.py"],
                              cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        port = int(server.stdout.readline())
        connection = HTTPConnection("127.0.0.1", port, timeout=300)
        connection.request("GET", "/?import=1")
        response = connection.getresponse()
        assert response.status == 200 and b'"workshop":true' in response.read()
        for name in ("", "main.js", "customer.js", "station.mjs", "review.mjs", "three.js", "KU02.pdf", "KU02.dxf"):
            connection.request("GET", "/drawing/" + name)
            response = connection.getresponse()
            content = response.read()
            assert response.status == 200 and content, name
        connection.request("POST", "/drawing/dxf", content,
                           {"X-Track": "2", "Origin": f"http://127.0.0.1:{port}"})
        response = connection.getresponse()
        assert response.status == 200 and len(json.loads(response.read())["elements"]) == 455
        connection.request("POST", "/import?format=laz&units=m", (root / "app/Sample-workshop.laz").read_bytes(),
                           {"X-ScanBIM": "local", "Origin": f"http://127.0.0.1:{port}"})
        response = connection.getresponse()
        assert response.status == 200, response.status
        last = None
        for line in response:
            last = json.loads(line)
            print(last["stage"], flush=True)
        assert last and last["stage"] == "done", (last or {}).get("message")
        assert last["scene"]["objects"] and last["ifc"]
        assert last["scene"]["run"]["objects"]["pipe"] == 6, "Unexpected workshop pipe count"
        with ZipFile(io.BytesIO(base64.b64decode(last["archive"]))) as archive:
            assert archive.testzip() is None
            expected = {"result." + ext for ext in ("json","csv","html","ifc","ply")}
            if last["scene"].get("frameDraft") or last["scene"].get("surface"):
                expected.add("result.concept.ifc")
                assert b"ISO-10303-21;" in archive.read("result.concept.ifc")
            if last["scene"].get("layout"):
                expected.add("result.layout.ifc")
                if any(last["scene"]["origin"]):
                    expected.add("result.layout.local.ifc")
                    assert b"LOCAL VIEW ONLY" in archive.read("result.layout.local.ifc")
                assert b"IFCSTYLEDITEM(" in archive.read("result.layout.ifc")
            assert set(archive.namelist()) == expected
            assert b"ISO-10303-21;" in archive.read("result.ifc")
            assert b"IFCSTYLEDITEM(" in archive.read("result.ifc")
            print("IFC OK,", len(last["scene"]["objects"]), "objects")
        connection.close()
    finally:
        server.stdin.close()
        try:
            code = server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
            raise
    assert code == 0


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
