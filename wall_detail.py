"""Recover measured wall cells from local, denser observations in registered scans."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage

from planar import footprint_mask, rectangles
from site_planes import FILE_PITCH, TOL, clear_cells, protected

PADDING = 5  # 1 metre beyond each observed edge
BAND = .025


def frame(o):
    k = o["footprint"]["axis"]
    axes = [(k+1)%3,(k+2)%3,k]
    basis = np.asarray(o["basis"])[:,axes]
    mid = np.asarray(o["center"])@basis
    extent = np.asarray(o["size"])[axes[:2]]
    low = np.rint((mid[:2]-extent/2)/FILE_PITCH).astype(int)-PADDING
    return basis,mid,extent,low


def observations(walls,stations,origin):
    from site_pipes import read_station
    requests = defaultdict(list)
    for i,o in enumerate(walls):
        basis,_,extent,_ = frame(o)
        box = dict(center=np.asarray(o["center"]),basis=basis,
                   size=np.r_[extent+2*PADDING*FILE_PITCH,2*BAND])
        for name in o["stationsSeen"]:
            requests[name].append((i,box))
    def read(name):
        return read_station(stations[name],origin,[box for i,box in requests[name]])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name,points in zip(requests,pool.map(read,requests)):
            for idx,box in requests[name]:
                yield idx,name,points

def evidence(o,points):
    """Sufficient statistics per cell and station, avoiding a pooled point cloud."""
    basis,mid,_,low = frame(o)
    shape = np.array(o["footprint"]["shape"])+2*PADDING
    q = points@basis
    uv = np.floor(q[:,:2]/FILE_PITCH).astype(int)-low
    keep = (abs(q[:,2]-mid[2])<=BAND)&((uv>=0)&(uv<shape)).all(1)
    idx = np.ravel_multi_index(uv[keep].T,shape)
    err = abs(q[keep,2]-mid[2])
    good = err<=TOL
    def sums(values=None):
        return np.bincount(idx[good],weights=values,minlength=int(shape.prod()))
    total = np.bincount(idx,minlength=int(shape.prod()))
    x,y = q[keep,:2][good].T
    return np.stack([total,sums(),sums(err[good]),sums(x),sums(y),
                     sums(x*x),sums(y*y),sums(x*y)]).reshape(8,*shape)


def supported(stats):
    total,n,error,x,y,xx,yy,xy = stats
    count = np.maximum(1,n)
    vx,vy = xx/count-(x/count)**2,yy/count-(y/count)**2
    cov = xy/count-x*y/count**2
    minor = .5*(vx+vy-np.hypot(vx-vy,2*cov))
    # A stripe along a pipe or profile edge cannot establish a full cell.
    return (n>=10)&(n>=.70*total)&(error<=.008*n)&(minor>=.020**2)


def recover(walls,parts,scans):
    votes = [dict() for o in walls]
    totals = [None]*len(walls)
    for i,name,points in scans:
        stats = evidence(walls[i],points)
        total,n,error = stats[:3]
        votes[i][name] = (n>=2)&(n>=.70*total)&(error<=.008*n)
        if totals[i] is None:
            totals[i] = stats
        else:
            totals[i] += stats
    for o,counts,stats in zip(walls,votes,totals):
        if len(counts)<2:
            continue
        fp = o["footprint"]
        before = np.pad(footprint_mask(fp),PADDING)
        candidate = (np.sum(list(counts.values()),axis=0)>=2)&~before&supported(stats)
        if not candidate.any():
            continue
        basis,mid,_,low = frame(o)
        planes,pipes = protected(parts+walls,basis,FILE_PITCH)
        ij = np.argwhere(candidate)
        candidate[tuple(ij.T)] = clear_cells(ij+low,mid[2],planes,pipes,FILE_PITCH)
        # Disconnected evidence is not an extension of this object.
        after = ndimage.binary_propagation(before,mask=candidate|before)
        new = after&~before
        if not new.any():
            continue
        ids = np.argwhere(after)
        start,stop = ids.min(0),ids.max(0)+1
        crop = tuple(map(slice,start,stop))
        mask = after[crop]
        extra = new[crop]
        check = o["levelCheck"]
        held = footprint_mask(dict(shape=fp["shape"],occupied=check["checkedCells"],rects=check["rects"]))
        check["rects"] = list(rectangles(np.pad(held,PADDING)[crop]))
        fp.update(shape=list(map(int,mask.shape)),occupied=int(mask.sum()),rects=list(rectangles(mask)))
        k = fp["axis"]
        uv = [(k+1)%3,(k+2)%3]
        o["size"][uv] = np.array(mask.shape)*FILE_PITCH
        mid[:2] = (low+(start+stop)/2)*FILE_PITCH
        o["center"] = basis@mid
        o["area"] = round(fp["occupied"]*FILE_PITCH**2,4)
        o["denseCheck"] = dict(added=int(new.sum()),area=round(int(new.sum())*FILE_PITCH**2,4),
                               rects=list(rectangles(extra)),support=int(stats[1][new].sum()),
                               stations=[name for name,c in counts.items() if c[new].any()])

def edge_length(a,b):
    """Measure straight runs of three or more shared edges on the 20 cm grid."""
    edges = defaultdict(list)
    for x,y in a:
        for i,j in ((1,0),(-1,0),(0,1),(0,-1)):
            if (x+i,y+j) in b:
                edges[(i,j,x if i else y)].append(y if i else x)
    length = 0
    for line in edges.values():
        values = np.sort(line)
        for run in np.split(values,np.flatnonzero(np.diff(values)>1)+1):
            if len(run)>=3:
                length += len(run)
    return round(length*FILE_PITCH,3)


def link(walls):
    from itertools import combinations
    from site_planes import checked_mask
    groups = []
    grids = []
    for o in walls:
        basis,mid,_,low = frame(o)
        cells = np.argwhere(checked_mask(o))+low+PADDING
        grids.append((o,basis,mid[2],set(map(tuple,cells))))
    for (a,u,h,x),(b,v,j,y) in combinations(grids,2):
        if abs(h-j)>TOL or not np.allclose(u,v):
            continue
        length = edge_length(x,y)
        if length:
            groups.append(dict(ids=[a["id"],b["id"]],shared=length,offset=round(float(abs(h-j)),6)))
    return groups
