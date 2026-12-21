"""Longitudinal support of measured pipes and I sections. Works on CPU or CUDA."""
import io
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


@torch.inference_mode()
def coverage(points, objects, device="cpu"):
    p = torch.as_tensor(points, dtype=torch.float32, device=device)
    def vector(v):
        return torch.as_tensor(v, dtype=p.dtype, device=device)
    result = []
    for obj in objects:
        length = obj["length"]
        bins = max(1, math.ceil(length / .2))
        axis = vector(obj["axis"])
        pipe = obj["type"] == "pipe"
        if pipe:
            ref = [1, 0, 0] if abs(obj["axis"][0]) < .9 else [0, 1, 0]
            x = torch.linalg.cross(axis, vector(ref))
            x = x / x.norm()
            basis = torch.stack((x, torch.linalg.cross(axis, x), axis), 1)
        else:
            basis = vector(obj["basis"])
        x, y, z = ((p - vector(obj["center"])) @ basis).unbind(1)
        along = z.abs() <= length / 2
        index = ((z / length + .5) * bins).long().clamp_(0, bins - 1)
        if pipe:
            r = obj["radius"]
            near = along & ((torch.sqrt(x*x+y*y) - r).abs() <= min(.012, .15*r))
            sector = ((torch.atan2(y[near], x[near]) + math.pi) * (8 / math.pi)).long() % 16
            counts = torch.bincount(index[near]*16 + sector, minlength=bins*16).view(bins, 16)
            ok = ((counts > 0).sum(1) >= 3) & (counts.sum(1) >= 6)
        else:
            w, h = obj["size"][:2]
            wing = (x.abs() <= w/2) & (x.abs() > .025)
            planes = [(x.abs() <= .014) & (y.abs() < h/2 - .02)]
            planes += [wing & ((y - sign*h/2).abs() <= .014) for sign in (-1, 1)]
            ok = torch.stack([torch.bincount(index[along & mask], minlength=bins) >= 3
                              for mask in planes]).all(0)
        hits = ok.cpu().tolist()
        gaps = "".join("1" if a else "0" for a in hits).split("1")
        result.append(dict(id=obj["id"], bins=bins, supported=sum(hits),
                           longestGap=max(map(len, gaps))*length/bins))
    return result


def remote(points, objects, host, identity, expected_name):
    # The payload is local XYZ and geometry, without project origin or archives.
    buf = io.BytesIO()
    np.savez_compressed(buf, points=points, objects=json.dumps(objects))
    source = Path(__file__).read_bytes()
    command = ["ssh", "-T", "-i", str(identity), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
               "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=20",
               "--", host, r'%LOCALAPPDATA%\ScanBIM\gpu314\Scripts\python.exe -B -u -c "import platform,sys; print(platform.node()); exec(sys.stdin.buffer.read(' + str(len(source)) + '))"']
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        name = proc.stdout.readline().decode().strip()
        if not name or name.casefold() != expected_name.casefold():
            proc.stdin.close()
            raise RuntimeError(f"Unexpected SSH host {name!r}, no points sent")
        print(name, "upload MiB", round(buf.tell()/2**20, 1), flush=True)
        output, _ = proc.communicate(source + buf.getvalue())
        if proc.returncode:
            raise RuntimeError("CUDA check failed on the remote PC")
    report = json.loads(output)
    if [o["id"] for o in report["results"]] != [o["id"] for o in objects]:
        raise ValueError("Mismatched object IDs")
    print(report["device"], len(report["results"]), "elements", flush=True)
    return report["results"]


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as data:
        results = coverage(data["points"], json.loads(data["objects"].item()), "cuda")
    print(json.dumps(dict(device=torch.cuda.get_device_name(), results=results)))
