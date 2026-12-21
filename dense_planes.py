"""Recheck empty cells of large planar candidates against source XYZ in batches."""
from pathlib import Path

import numpy as np
from scipy import ndimage

from planar import footprint_mask, rectangles, broad_surface


def files_xyz(path, units, batch=200000):
    """Metres in input coordinates. Keep the same origin for all batches."""
    suffix = path.suffix.lower()
    def chunks():
        if suffix in (".las", ".laz"):
            import laspy
            with laspy.open(path) as src:
                for block in src.chunk_iterator(batch):
                    yield np.column_stack([getattr(block,k) for k in "xyz"])
        elif suffix == ".ply":
            from plyfile import PlyData
            v = PlyData.read(str(path))["vertex"].data
            for i in range(0,len(v),batch):
                yield np.column_stack([v[k][i:i+batch] for k in "xyz"])
        elif suffix in (".xyz", ".txt"):
            from itertools import islice
            with path.open() as stream:
                rows = (line for line in stream if line.partition("#")[0].strip())
                while lines := list(islice(rows,batch)):
                    yield np.loadtxt(lines,usecols=(0,1,2),ndmin=2)
        else:
            raise ValueError("Неподдерживаемый формат облака")
    for xyz in chunks():
        xyz = np.asarray(xyz,dtype=np.float64)
        if units == "mm":
            xyz = xyz*.001
        if not np.isfinite(xyz).all():
            raise ValueError("Неконечные координаты в исходном облаке")
        yield xyz


def source_blocks(args, reports, root, origin):
    """Reapply saved rigid transforms, without estimating registration again."""
    if args.station:
        from recap import catalog, station_blocks
        from registration import station_rotation
        stations = catalog(root)[0]
        names = [args.station, *(args.align or [])]
    else:
        names = [args.cloud, *(Path(p) for p in (args.align or []))]
    for i,name in enumerate(names):
        if reports:
            transform = np.asarray(reports[i]["toProject"])
            rotation, offset = transform[:3,:3], transform[:3,3]-origin
        elif args.station:
            rotation, offset = station_rotation(stations[name]), np.zeros(3)
        else:
            rotation, offset = None, -np.asarray(origin)
        blocks = station_blocks(stations[name]) if args.station else files_xyz(name,args.units)
        for xyz in blocks:
            if args.station:
                xyz = xyz[np.einsum("ij,ij->i",xyz,xyz) <= 100.]
            if len(xyz):
                yield (xyz if rotation is None else xyz @ rotation.T)+offset


class Evidence:
    def __init__(self, obj):
        self.obj = obj
        self.fp = obj["footprint"]
        self.axis = self.fp["axis"]
        self.order = [(self.axis+1)%3,(self.axis+2)%3]
        self.center = np.asarray(obj["center"]) @ obj["basis"]
        self.size = np.asarray(obj["size"])[self.order]
        self.mask = footprint_mask(self.fp)
        self.shape = np.array(self.mask.shape)
        self.cell = self.size/self.shape
        self.moments = np.zeros((10,self.mask.size))

    def observe(self, xyz):
        # Common building axes. Signed offsets and moments are cell-local.
        h = xyz[:,self.axis]-self.center[self.axis]
        near = np.flatnonzero(abs(h) <= .020)
        if len(near)<1:
            return
        uv = (xyz[near][:,self.order]-self.center[self.order])/self.cell+self.shape*.5
        inside = ((uv>=0)&(uv<self.shape)).all(axis=1)
        uv = uv[inside]
        ij = uv.astype(int)
        idx = ij[:,0]*self.shape[1]+ij[:,1]
        keep = ~self.mask.ravel()[idx]
        if not keep.any():
            return
        idx = idx[keep]
        x,y = ((uv[keep]-ij[keep]-.5)*self.cell).T
        z = h[near[inside][keep]]
        for row,weights in zip(self.moments,(None,x,y,z,x*x,y*y,x*y,z*z,x*z,y*z),strict=True):
            row += np.bincount(idx,weights=weights,minlength=self.mask.size)

    def finish(self):
        count = self.moments[0]
        x,y,z,xx,yy,xy,zz,xz,yz = self.moments[1:]/np.maximum(count,1)
        vx,vy,cov = xx-x*x,yy-y*y,xy-x*y
        # Reject lines, isolated outliers and offsets from the fitted level.
        minor = .5*(vx+vy-np.hypot(vx-vy,2*cov))
        # Reject sloping faces cutting through the distance band.
        det = np.maximum(vx*vy-cov*cov,1e-20)
        dx,dy = xz-x*z, yz-y*z
        slope = np.hypot(vy*dx-cov*dy,vx*dy-cov*dx)/det
        supported = ((count>=8) & (slope<=.15) & (minor>=(.12*self.cell.min())**2)
                     & (zz<=.012**2) & (abs(z)<=.010))
        labels,_ = ndimage.label(self.mask | supported.reshape(self.mask.shape))
        touches = np.zeros(labels.max()+1,bool)
        touches[labels[self.mask]] = True
        mask = touches[labels]
        extra = mask & ~self.mask
        if not extra.any():
            return
        area = float(self.cell.prod())
        main = np.bincount(labels[mask]).max()*area
        self.fp["initialRects"] = self.fp["rects"]
        self.fp.update(occupied=int(mask.sum()),rects=list(rectangles(mask)),
                       broad=broad_surface(self.obj,self.size,main,mask.mean()),
                       addedRects=list(rectangles(extra)),addedCells=int(extra.sum()),
                       addedArea=float(extra.sum()*area),
                       extraSupport=int(count[extra.ravel()].sum()))
        self.obj["area"] = float(mask.sum()*area)


def refine(objects, blocks, basis, steel_sample=None):
    candidates = []
    remaining = 2000000
    skipped = 0
    for o in objects:
        fp = o.get("footprint")
        if not fp or o["residual"]>.010 or o["area"]<4 or sorted(o["size"])[1]<1.4:
            continue
        cells = int(np.prod(fp["shape"]))
        if cells == fp["occupied"]:
            continue
        if cells > remaining:
            skipped += 1
            continue
        remaining -= cells
        candidates.append(Evidence(o))
    seen = 0
    if candidates or steel_sample is not None:
        for points in blocks:
            if candidates:
                seen += len(points)
            xyz = points @ basis
            if steel_sample is not None:
                steel_sample.add(xyz)
            for candidate in candidates:
                candidate.observe(xyz)
        for candidate in candidates:
            candidate.finish()
    changed = [c.fp for c in candidates if "addedCells" in c.fp]
    return dict(points=seen, checked=len(candidates), skipped=skipped, changed=len(changed),
                addedCells=sum(f["addedCells"] for f in changed),
                addedArea=round(sum(f["addedArea"] for f in changed),3))
