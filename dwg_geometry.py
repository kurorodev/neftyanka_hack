"""Extract Model Studio proxy graphics from LibreDWG ASCII DXF (model space, mm)."""
from collections import Counter
import json
import mmap
import re
import struct
import sys

import numpy as np

from customer_dwg import CACHE

ZERO = b"\r\n  0\r\n"
PROXY = ZERO+b"ACAD_PROXY_ENTITY\r\n"


def proxies(path):
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        pos = data.find(b"\r\nENTITIES\r\n")
        limit = data.find(b"\r\nENDSEC\r\n", pos)
        if pos < 0 or limit < 0 or not re.search(rb"\$INSUNITS\r\n 70\r\n +4\r\n", data[:65536]):
            raise ValueError("Expected complete LibreDWG model in millimetres")
        while (j := data.find(PROXY, pos, limit)) >= 0:
            pos = data.find(ZERO, j+len(PROXY), limit+len(ZERO))
            if pos < 0:
                raise ValueError("Truncated entity")
            raw = data[j:pos]
            if re.search(rb"\r\n 67\r\n +1\r\n", raw):
                continue
            handle = re.search(rb"\r\n  5\r\n([^\r]+)", raw)[1].strip().decode()
            layer = re.search(rb"\r\n  8\r\n([^\r]+)", raw)[1].decode("utf8", "replace")
            labels = re.findall(rb"\r\n1000\r\n([^\r]{1,120})(?=\r\n)", raw)
            label = next((v.decode("utf8","replace").strip() for v in labels
                          if not re.match(rb"^\s*(?:\d|[0-9A-Fa-f-]{36}|..-01\. )", v)), "")
            prefix = raw.partition(b"\r\n 93\r\n")[0].partition(b"\r\n 92\r\n")[2]
            chunks = prefix.split(b"\r\n310\r\n")
            yield handle, layer, label, bytes.fromhex(b"".join(chunks[1:]).decode())


def shells(data):
    """Only indexed triangular SHELLs. Never interpret private object data as graphics."""
    if 0 < len(data) < 8:
        raise ValueError("Truncated header")
    stack = [np.eye(4)]
    k = 8
    while k < len(data):
        size, op = struct.unpack_from("<II", data, k)
        if size < 8 or k+size > len(data):
            raise ValueError("Truncated command")
        body = memoryview(data)[k+8:k+size]
        if op == 29:
            m = np.frombuffer(body, "<f8", 16).reshape(4,4)
            stack.append(stack[-1] @ m)
        elif op == 31:
            if len(stack) == 1:
                raise ValueError("Unexpected matrix pop")
            stack.pop()
        elif op == 9:
            n, = struct.unpack_from("<I", body)
            points = np.frombuffer(body, "<f8", 3*n, 4).reshape(-1,3)
            count, = struct.unpack_from("<I", body, 4+24*n)
            indices = np.frombuffer(body, "<i4", count, 8+24*n).reshape(-1,4)
            faces = indices[:,1:]
            if len(faces):
                if (indices[:,0]!=3).any() or faces.min()<0 or faces.max()>=n:
                    raise ValueError("Unsupported shell topology")
                matrix = stack[-1]
                world = points @ matrix[:3,:3].T + matrix[:3,3]
                if not np.isfinite(world).all() or abs(world).max() > 1e8:
                    raise ValueError("Invalid coordinates")
                yield world, faces, matrix
        k += size
    if len(stack)!=1:
        raise ValueError("Unbalanced matrix stack")


def section(points, frame, layer):
    """Accept only two matching planar end rings or matching symmetric I outlines."""
    pipe = "трубопровод" in layer.lower()
    if not pipe and "Сортамент металлопроката" not in layer:
        return
    rot = frame[:3,:3]
    if not np.allclose(rot.T@rot, np.eye(3), atol=1e-6):
        return
    local = (points-frame[:3,3]) @ rot
    lo, hi = local.min(0), local.max(0)
    w, d, length = hi-lo
    if length < 100 or np.max(np.minimum(local[:,2]-lo[2], hi[2]-local[:,2])) > .02:
        return
    ends = [local[abs(local[:,2]-z)<.02,:2] for z in (lo[2],hi[2])]
    params = {}
    center = (hi[:2]+lo[:2])/2
    if pipe:
        # A polygonal ring can have an odd number of vertices. Fit its circle.
        if min(map(len,ends)) < 8:
            return
        xy = ends[0]-center
        abc = np.linalg.lstsq(np.c_[xy*2, np.ones(len(xy))], (xy**2).sum(1), rcond=None)[0]
        center += abc[:2]
        radius = np.linalg.norm(ends[0][0]-center)
        if not 1 <= radius <= 5000 or length < 2*radius:
            return
        for ring in ends:
            x,y = (ring-center).T
            angles = np.sort(np.arctan2(y,x))
            if abs(np.hypot(x,y)-radius).max()>.03 or np.diff(np.r_[angles,angles[0]+2*np.pi]).max()>.81:
                return
        params["diameter"] = round(float(radius*2),3)
    else:
        if min(w,d)<30 or max(w,d)>5000 or length < 2*max(w,d):
            return
        x,y = np.abs(ends[0]-center).min(0)
        if not (0 < x < .3*w and .15*d < y < d/2-.2):
            return
        corners = {(round(s*a,2),round(t*b,2)) for s in (-1,1) for t in (-1,1)
                   for a,b in [(w/2,d/2),(w/2,y),(x,y)]}
        if any(set(map(tuple,(ring-center).round(2))) != corners for ring in ends):
            return
        params.update(width=round(float(w),3), depth=round(float(d),3),
                      web=round(float(2*x),3), flange=round(float(d/2-y),3))
    a,b = [(rot @ [*center,z]+frame[:3,3]).round(3) for z in (lo[2],hi[2])]
    vertical = np.array_equal(a[:2],b[:2])
    if vertical and b[2]<a[2]:
        a,b = b,a
    if not pipe:
        # Editor's section axis is X for columns and horizontal transverse for beams.
        u = np.array([1.,0,0]) if vertical else np.cross([0,0,1], b-a)
        if abs(u@rot[:,0]) < np.linalg.norm(u)*.999999:
            return
    return dict(a=a[:2].tolist(), b=None if vertical else b[:2].tolist(),
                level=float(a[2]), height=round(float(length),3), rise=round(float(b[2]-a[2]),3),
                kind="pipe" if pipe else ("column" if vertical else "beam"), layer=layer, **params)


def build(row):
    directory = CACHE/"catalogue"
    directory.mkdir(exist_ok=True)
    name = str(row["number"])
    layers, items, axes, omitted = {}, [], [], {}
    nv = nf = 0
    bounds = np.array([[np.inf]*3, [-np.inf]*3])
    with (directory/(name+".bin")).open("wb") as stream:
        for handle, layer, label, data in proxies(CACHE/row["dxf"]):
            try:
                parts = list(shells(data))
            except (ValueError, struct.error) as error:
                omitted[handle] = str(error)
                continue
            if not parts:
                omitted[handle] = "no shell"
                continue
            vertices, indices = [], []
            offset = 0
            for points, faces, _ in parts:
                indices.append(faces+offset)
                vertices.append(points)
                offset += len(points)
            pts = np.vstack(vertices)
            tris = np.vstack(indices)
            bounds[0] = np.minimum(bounds[0],pts.min(0))
            bounds[1] = np.maximum(bounds[1],pts.max(0))
            pts.astype("<f4").tofile(stream)
            tris.astype("<u4").tofile(stream)
            items.append([handle, layers.setdefault(layer,len(layers)), label, len(pts),len(tris)])
            nv += len(pts)
            nf += len(tris)
            axis = section(pts,parts[0][2],layer)
            if axis:
                axes.append(dict(axis, handle=handle))
    info = dict(sha256=row["sha256"], layers=list(layers), items=items, axes=axes, omitted=omitted,
                bounds=bounds.round(2).tolist(), vertices=nv, faces=nf)
    (directory/(name+".json")).write_text(json.dumps(info, ensure_ascii=False, allow_nan=False))
    print(name,len(items),Counter(omitted.values()),nf,Counter(a["kind"] for a in axes),bounds.round().tolist(),flush=True)


if __name__=="__main__":
    for row in json.loads((CACHE/"inventory.json").read_text()):
        if not row["archive"] and (len(sys.argv)==1 or str(row["number"]) in sys.argv):
            build(row)
