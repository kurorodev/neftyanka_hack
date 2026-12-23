"""Station-ray surface model. Keep scanner origins separate until after triangulation."""
import json
import shutil
import struct
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np

from plant_cloud import DEST
from skin import triangulate


def vertices(xyz, faces):
    # Four bytes of normalized colour after each local XYZ triplet.
    p,q,r = xyz[faces].transpose(1,0,2)
    normals = np.cross(q-p,r-p)
    summed = np.zeros_like(xyz)
    for k in range(3):
        np.add.at(summed,faces[:,k],normals)
    summed /= np.maximum(1e-10,np.linalg.norm(summed,axis=1,keepdims=True))
    light = .34 + .65*abs(summed @ np.array([-.31,-.49,.81]))
    result = np.empty((len(xyz),4),dtype="<f4")
    result[:,:3] = xyz
    result.view("u1")[:,12:15] = np.rint(light[:,None]*[158,191,218]).clip(0,255)
    result.view("u1")[:,15] = 255
    return result


def write_glb(target, origin, parts):
    """Stream indexed geometry to avoid holding all scan triangles in RAM."""
    nv = nf = 0
    lo, hi = np.full(3,np.inf), np.full(3,-np.inf)
    with TemporaryFile(dir=target.parent) as pos, TemporaryFile(dir=target.parent) as idx:
        for xyz,faces in parts:
            if not len(faces):
                continue
            if faces.min()<0 or faces.max()>=len(xyz) or not np.isfinite(xyz).all():
                raise ValueError("Invalid ray mesh")
            v = vertices(xyz,faces)
            lo = np.minimum(lo,v[:,:3].min(0))
            hi = np.maximum(hi,v[:,:3].max(0))
            v.tofile(pos)
            (faces.astype("<u4")+nv).tofile(idx)
            nv += len(v)
            nf += len(faces)
        if not nf:
            raise ValueError("Пустая сетка")
        size = nv*16+nf*12
        doc = dict(asset=dict(version="2.0",generator="OsBIM"),scene=0,
            scenes=[dict(nodes=[0])],nodes=[dict(mesh=0,rotation=[-2**-.5,0,0,2**-.5])],
            extras=dict(origin=origin.tolist(),units="m",up="Z",source="RCS station rays"),
            meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,COLOR_0=1),indices=2,material=0)])],
            materials=[dict(doubleSided=True,pbrMetallicRoughness=dict(metallicFactor=0,roughnessFactor=1))],
            buffers=[dict(byteLength=size)],
            bufferViews=[dict(buffer=0,byteLength=nv*16,byteStride=16,target=34962),
                         dict(buffer=0,byteOffset=nv*16,byteLength=nf*12,target=34963)],
            accessors=[dict(bufferView=0,componentType=5126,count=nv,type="VEC3",min=lo.tolist(),max=hi.tolist()),
                       dict(bufferView=0,byteOffset=12,componentType=5121,count=nv,type="VEC4",normalized=True),
                       dict(bufferView=1,componentType=5125,count=nf*3,type="SCALAR")])
        header = json.dumps(doc,separators=(",",":"),allow_nan=False).encode()
        header += b" "*(-len(header)%4)
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            stream.write(struct.pack("<4sIII4s",b"glTF",2,28+len(header)+size,len(header),b"JSON"))
            stream.write(header)
            stream.write(struct.pack("<I4s",size,b"BIN\0"))
            for f in (pos,idx):
                f.seek(0)
                shutil.copyfileobj(f,stream,1024**2)
        tmp.replace(target)
    return dict(vertices=nv,triangles=nf)


def build(folder=DEST):
    start = perf_counter()
    stations = json.loads((folder/"source.json").read_text())["stations"]
    origin = np.round(np.median([s["origin"] for s in stations.values()],axis=0))
    def patches(width):
        for i,(name,s) in enumerate(stations.items(),1):
            points = np.load(folder/"samples"/(name+".npy"),allow_pickle=False)
            xyz,faces = triangulate(points,width)
            if len(faces):
                # Distant rays must not bridge gaps between separate structures.
                faces = faces[(np.ptp(xyz[faces],axis=1).max(1)<.70)]
                used, remap = np.unique(faces,return_inverse=True)
                yield xyz[used]+(np.asarray(s["origin"])-origin),remap.reshape(-1,3)
            if i%25==0:
                print(width,i,len(stations),round(perf_counter()-start,1),flush=True)
    for name,width in (("Preview",240),("Plant",576)):
        print(name,write_glb(folder/(name+".glb"),origin,patches(width)),flush=True)


if __name__=="__main__":
    build()
