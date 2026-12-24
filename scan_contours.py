"""Fit independent surface patches to a single survey, preserving their measured masks."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from planar import rectangles, footprint_mask
from site_planes import cells, unique_votes

TOL = .012
MAX_PARTS = 320


def patches(votes):
    """Connect only nearby cells at similar offsets. Reject chains drifting off-plane."""
    if not len(votes):
        return
    xyz = votes[:,:3].copy()
    xyz[:,2] /= .014
    tree = cKDTree(xyz)
    graph = tree.sparse_distance_matrix(tree,1.58,output_type="coo_matrix")
    _,labels = connected_components(graph,directed=False)
    cuts = np.r_[0,np.cumsum(np.bincount(labels))]
    order = np.argsort(labels)
    for i in np.flatnonzero(np.diff(cuts)>=6):
        group = votes[order[cuts[i]:cuts[i+1]]]
        level = np.median(group[:,2])
        group = group[abs(group[:,2]-level)<=.010]
        if len(group)>=6:
            yield group,level


def measured_masks(points,pitch):
    """Fit on 80% of returns. Check the same XY cell against withheld heights."""
    train = np.arange(len(points))%5!=4
    sample = points[train]
    votes = unique_votes(np.vstack([cells(sample,pitch,d,depth=.022)
                                    for d in (0.,.011)]),.018)
    del sample
    # Search sorted height slices. No raster spanning the whole survey.
    order = np.argsort(points[:,2])
    z = points[order,2]
    xy = np.floor(points[order,:2]/pitch).astype(np.int32)
    fit = train[order]
    for group,level in patches(votes):
        ij = group[:,:2].astype(int)
        low = ij.min(0)-1
        shape = ij.max(0)+2-low
        if np.prod(shape)>1000000:
            continue
        seeds = np.zeros(shape,bool)
        seeds[tuple((ij-low).T)] = True
        a,b = np.searchsorted(z,[level-TOL,level+TOL])
        uv = xy[a:b]-low
        inside = ((uv>=0)&(uv<shape)).all(1)
        u,v = uv[inside].T
        training = fit[a:b][inside]
        def counts(which):
            return np.bincount((u*shape[1]+v)[which],minlength=seeds.size).reshape(shape)
        observed,check = counts(training),counts(~training)
        # Fill sampling cracks only with returns on the actual plane. A gap
        # without evidence remains a gap, even if surrounded on all sides.
        nearby = ndimage.convolve(seeds.astype(np.uint8),np.ones((3,3)),mode="constant")
        minimum = 2 if min(shape-2)*pitch>=.60 else 3
        mask = (seeds&(observed>=4))|((nearby>=minimum)&(observed>=minimum)&(check>0))
        labels,_ = ndimage.label(mask,structure=np.ones((3,3)))
        for k,region in enumerate(ndimage.find_objects(labels),1):
            part = labels[region]==k
            count = int(part.sum())
            if count<6 or min(part.shape)<2 or np.count_nonzero(part&seeds[region])<.5*count:
                continue
            checked = int(np.count_nonzero(part&(check[region]>0)))
            if checked<.55*count:
                continue
            selected = (labels[u,v]==k)&~training
            residual = np.abs(z[a:b][inside][selected]-level)
            if np.median(residual)>.007:
                continue
            corner = low+np.array([s.start for s in region])
            yield dict(level=float(level),corner=corner,mask=part,occupied=count,
                       checked=checked,held=len(residual),median=float(np.median(residual)))


def flights(parts):
    """Label existing horizontal patches. Never extrapolate missing steps or landings."""
    result = []
    for axis in (0,1):
        across = 1-axis
        for sign in (-1,1):
            chains = []
            for part in sorted(parts,key=lambda p:p["local"][2]):
                if part["role"]!="deck" or not (.48<=part["size"][across]<=2.2 and
                                               .09<=part["size"][axis]<=.46):
                    continue
                def match(prev):
                    delta = part["local"]-prev["local"]
                    return (.14<=delta[2]<=.235 and abs(delta[across])<.16 and
                            .12<=sign*delta[axis]<=.36)
                chain = max((c for c in chains if match(c[-1])),key=len,default=None)
                if chain is None:
                    chains.append([part])
                else:
                    chain.append(part)
            for chain in chains:
                if not 4<=len(chain)<=24:
                    continue
                a = np.array([p["local"] for p in chain])
                delta = np.diff(a,axis=0)
                rise = np.median(delta[:,2])
                run = np.median(delta[:,axis])*sign
                if (np.max(abs(delta[:,2]-rise))>.028 or
                    np.max(abs(delta[:,axis]*sign-run))>.085 or np.ptp(a[:,across])>.19):
                    continue
                for p in chain:
                    p["role"] = "tread"
                result.append(dict(axis=axis,sign=sign,rise=rise,run=run,observed=len(chain),
                                   parts=[p["id"] for p in chain]))
    return result


def check_faces(tree,parts,pitch):
    """Measure model-to-cloud distance on the observed face, never on a symbolic back."""
    total = far = 0
    factor = round(pitch/.05)
    for p in parts:
        mask = footprint_mask(p).repeat(factor,0).repeat(factor,1)
        ij = np.argwhere(mask)
        uv = (ij+.5-np.array(mask.shape)*.5)*.05
        xyz = np.c_[uv,np.full(len(ij),p["size"][2]/2)]@p["basis"].T+p["center"]
        distance = tree.query(xyz)[0]
        missing = np.zeros_like(mask)
        missing[tuple(ij[distance>.05].T)] = True
        p["farRects"] = list(rectangles(missing))
        p["probes"] = len(ij)
        p["far"] = int(missing.sum())
        total += len(ij)
        far += p["far"]
    return dict(pitch=.05,tolerance=.05,factor=factor,total=total,far=far)


def build_layout(points,basis):
    """Build only supported cells in the fitted survey frame, including single levels."""
    basis = np.asarray(basis)
    if len(points)<12:
        return
    tree = cKDTree(points)
    # Estimate spacing locally. A dense crop needs the same pitch as its parent.
    sample = points[::max(1,len(points)//4096)]
    spacing = np.median(tree.query(sample,k=[9])[0])
    q = points@basis
    pitch = .10 if spacing<.03 else .15
    parts = []
    for axis in (2,0,1):
        order = [(axis+1)%3,(axis+2)%3,axis]
        frame = basis[:,order]
        for patch in measured_masks(q[:,order],pitch):
            mask = patch.pop("mask")
            level = patch.pop("level")
            uv = (patch.pop("corner")+np.array(mask.shape)*.5)*pitch
            # A symbolic thickness, with the observed face at exactly the fitted offset.
            thick = .035 if axis==2 else .025
            center = np.r_[uv,level-thick/2]
            size = np.r_[np.array(mask.shape)*pitch,thick]
            if max(size[:2])<.48 or (axis!=2 and patch["occupied"]*pitch**2<.24):
                continue
            parts.append(dict(role="deck" if axis==2 else "panel",center=frame@center,
                              local=center,basis=frame,size=size,shape=list(mask.shape),
                              rects=list(rectangles(mask)),**patch))
    if not parts:
        return
    parts.sort(key=lambda p:-p["occupied"])
    for i,p in enumerate(parts,1):
        p["id"] = "L"+str(i)
    stairs = flights(parts)
    # Reserve room for complete flights before selecting the largest remaining surfaces.
    steps = [p for p in parts if p["role"]=="tread"]
    if len(steps)>MAX_PARTS:
        stairs = stairs[:MAX_PARTS//24]
        keep = {key for f in stairs for key in f["parts"]}
        steps = [p for p in steps if p["id"] in keep]
    other = [p for p in parts if p["role"]!="tread" and p["occupied"]*pitch**2>=.18]
    parts = steps+other[:MAX_PARTS-len(steps)]
    if not parts:
        return
    for p in parts:
        del p["local"]
    return dict(inferred=True,method="scan-contours",parts=parts,outside=[],stairs=stairs,
                faceCheck=check_faces(tree,parts,pitch),
                pitch=pitch,tolerance=TOL,occupied=sum(p["occupied"] for p in parts),
                checked=sum(p["checked"] for p in parts),sourceIds=[])
