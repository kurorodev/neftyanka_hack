"""Identify repeated collinear I-sections from visible flanges and partial webs."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from profiles import fit_profile, overlaps_profile


def measured_run(points, width, depth, length):
    """Keep the longest continuous interval with all three faces measured."""
    x,y,z = points.T
    wing = (abs(x) > .025) & (abs(x) <= width/2)
    masks = [(abs(x)<.014) & (abs(y)<depth/2-.02)]
    masks += [wing & (abs(y-sign*depth/2)<.012) for sign in (-1,1)]
    count = max(8,int(np.ceil(length/.30)))
    edges = np.linspace(-length/2,length/2,count+1)
    supported = np.logical_and.reduce([np.histogram(z[m],edges)[0]>=3 for m in masks])
    runs = np.flatnonzero(np.diff(np.r_[False,supported,False])).reshape(-1,2)
    if not len(runs):
        return
    a,b = max(runs,key=lambda pair: pair[1]-pair[0])
    if b-a < .70*count:
        return
    pick = (z>=edges[a]) & (z<=edges[b])
    low = max(z[pick&m].min() for m in masks)
    high = min(z[pick&m].max() for m in masks)
    if high-low < 1.2:
        return
    keep = (z>=low) & (z<=high)
    web = y[masks[0]&keep]
    spread = np.ptp(np.percentile(web,[5,95]))/depth
    if spread < .25:
        return
    errors = [abs(x[masks[0]&keep])]
    for m,sign in zip(masks[1:],(-1,1)):
        errors.append(abs(y[m&keep]-sign*depth/2))
    if max(np.median(e) for e in errors)>.006:
        return
    slices = [np.count_nonzero(np.histogram(z[m&keep],8,range=(low,high))[0]>=3) for m in masks]
    if min(slices)<6:
        return
    return low,high,spread,slices,np.concatenate(errors)


def proposals(faces, basis, xyz, tree, axis):
    for face in faces:
        size = face["size"]
        depth_axis = int(size.argmin())
        if size.argmax()!=axis or (axis!=2 and depth_axis!=2):
            continue
        across = 3-axis-depth_axis
        span,length = size[across],size[axis]
        if not .11 <= span <= .48 or face["residual"]>.006:
            continue
        center = face["center"] @ basis
        ids = tree.query_ball_point(np.delete(center,axis),.64)
        order = [across,depth_axis,axis]
        local = (xyz[ids]-center)[:,order]
        local = local[abs(local[:,2])<=length/2]
        x,y,z = local.T
        # A seed is one flange. Test both sides for an actual web and a
        # parallel second flange. The centre of the first flange is approximate.
        for sign in (-1,1):
            core = (abs(x)<.04) & (sign*y>.025) & (sign*y<.30)
            if core.sum()<35:
                continue
            bins = np.arange(-.04,.041,.002)
            hist = np.histogram(x[core],bins)[0]
            peak = bins[gaussian_filter1d(hist.astype(float),1.6).argmax()]+.001
            web = np.median(x[core & (abs(x-peak)<.009)])
            if abs(web)>.030:
                continue
            wing = (abs(x-web)>.025) & (abs(x-web)<span/2+.01)
            bins = np.arange(.14,.561,.004)
            hist = np.histogram2d(y[wing]*sign,z[wing],bins=(bins,np.linspace(-length/2,length/2,9)))[0]
            scores = gaussian_filter1d(np.minimum(hist,4).sum(axis=1),1.4)
            if scores.max()<3:
                continue
            shift = sign*(bins[scores.argmax()]+.002)
            fit = fit_profile(local-[web,shift/2,0],abs(shift)-.035,length,partial_web=True)
            if fit is None:
                continue
            offset,width,depth,_,residual,_ = fit
            if abs(width-span)>.035 or abs(depth-abs(shift))>.02 or residual>.005:
                continue
            mid = shift/2+offset
            if abs(mid-sign*depth/2)>.012:
                continue
            run = measured_run(local-[web,mid,0],width,depth,length)
            if run is None:
                continue
            lo,hi,spread,slices,errors = run
            rotation = basis[:,order].copy()
            position = face["center"]+rotation @ [web,mid,(lo+hi)/2]
            if np.linalg.det(rotation)<0:
                rotation[:,0] *= -1
            yield dict(type="column" if axis==2 else "beam",profile="I",method="repeated-flange",
                       center=position,axis=rotation[:,2],basis=rotation,length=hi-lo,
                       size=np.array([width,depth,hi-lo]),residual=np.median(errors),
                       support=len(errors),slices=slices,webSpan=float(spread),
                       webThickness=None,flangeThickness=None)


def compatible(a,b):
    if (a["type"]!=b["type"] or abs(a["axis"] @ b["axis"])<.999
            or abs(a["basis"][:,0] @ b["basis"][:,0])<.999
            or np.max(abs(a["size"][:2]-b["size"][:2]))>.035):
        return False
    d = (a["center"]-b["center"]) @ a["basis"]
    gap = abs(d[2])-(a["length"]+b["length"])/2
    return bool(np.linalg.norm(d[:2])<=.055 and 0<=gap<=3.)


def accept(proposed, existing, first_id):
    """No isolated guesses. A distinct nonoverlapping reach must corroborate each fit."""
    unique = []
    for obj in sorted(proposed,key=lambda x:-x["length"]):
        if not overlaps_profile(obj,existing+unique):
            unique.append(obj)
    peers = [[b for b in existing+unique if compatible(a,b) and compatible(b,a)] for a in unique]
    accepted = []
    for obj,partners in zip(unique,peers):
        if partners:
            obj["id"] = first_id+len(accepted)
            accepted.append(obj)
    for obj,partners in zip(unique,peers):
        if partners:
            obj["peerIds"] = [int(p["id"]) for p in partners if "id" in p]
    return accepted


class SteelSample:
    """One sensor observation per voxel, bounded by a deterministic priority."""
    def __init__(self, limit=1500000):
        self.limit = limit
        self.parts = []
        self.rows = 0

    def add(self, xyz):
        if not len(xyz):
            return
        # The input is already in the building frame. Hash integer voxel
        # coordinates so repeated observations do not crowd out distant faces.
        # The primary scan is local (max span 250 m). Far discarded outliers
        # should neither overflow the key nor consume the second pass budget.
        xyz = xyz[(np.abs(xyz)<18000.).all(axis=1)]
        if not len(xyz):
            return
        ijk = np.floor(xyz/.018).astype(np.int64)
        x,y,z = (ijk+2**20).T
        keys = (x<<42) | (y<<21) | z
        keys,idx = np.unique(keys,return_index=True)
        self.parts.append((keys,xyz[idx]))
        self.rows += len(keys)
        if self.rows >= self.limit*1.5:
            self.reduce()

    def reduce(self):
        if not self.parts:
            return
        keys,idx = np.unique(np.concatenate([k for k,_ in self.parts]),return_index=True)
        if len(keys)>self.limit:
            p = keys.astype(np.uint64)
            p = (p^(p>>30))*np.uint64(0xbf58476d1ce4e5b9)
            p = (p^(p>>27))*np.uint64(0x94d049bb133111eb)
            take = np.argpartition(p^(p>>31),self.limit)[:self.limit]
            keys,idx = keys[take],idx[take]
        self.parts = [(keys,np.vstack([v for _,v in self.parts])[idx])]
        self.rows = len(keys)

    def complete(self, objects, faces, basis):
        from scipy.spatial import cKDTree
        from columns import column_groups
        from steel_ends import refine_steel
        self.reduce()
        if not self.rows:
            return dict(sampled=0,added=0)
        xyz = self.parts[0][1]
        proposed = []
        for axis in range(3):
            eligible = [f for f in faces if f["size"].argmax()==axis
                        and (axis==2 or f["size"].argmin()==2)]
            if not eligible:
                continue
            tree = cKDTree(np.delete(xyz,axis,1))
            proposed.extend(proposals(eligible,basis,xyz,tree,axis))
            del tree
        steel = [o for o in objects if o.get("profile")=="I"]
        added = accept(proposed,steel,max((o["id"] for o in objects),default=0)+1)
        if added:
            objects.extend(added)
            for i,group in enumerate(column_groups(objects),1):
                for o in group:
                    o["columnGroup"] = f"C{i}"
            refine_steel(objects,xyz @ basis.T)
        return dict(sampled=self.rows,added=len(added),
                    length=round(float(sum(o["length"] for o in added)),3))
