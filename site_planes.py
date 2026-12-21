"""Find broad horizontal observations shared by registered scans, in metres."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from joint_context import PITCH
from planar import footprint_mask, rectangles

ROOT = Path(__file__).resolve().parent
LIMIT = 420000
RADIUS = 20.
FILE_PITCH = .20
MIN_AREA = 2.
TOL = .012


def cells(points,pitch=PITCH,offset=0.):
    """One vote per small, nearly horizontal patch with two-dimensional support."""
    if len(points)<5:
        return np.empty((0,5))
    ijk = np.floor((points+[0.,0.,offset])/[pitch,pitch,.03]).astype(np.int64)
    ijk -= ijk.min(0)
    keys = np.ravel_multi_index(ijk.T,ijk.max(0)+1)
    order = np.argsort(keys)
    starts = np.r_[0,np.flatnonzero(np.diff(keys[order]))+1]
    n = np.diff(np.r_[starts,len(order)])
    count = n[n>=5]
    if not len(count):
        return np.empty((0,5))
    p = points[order[np.repeat(n>=5,n)]]
    first = np.r_[0,np.cumsum(count)[:-1]]
    def mean(x):
        return np.add.reduceat(x,first)/count
    x,y,z = p.T
    mx,my,h = mean(x),mean(y),mean(z)
    xx,yy,xy = mean(x*x)-mx*mx,mean(y*y)-my*my,mean(x*y)-mx*my
    small = .5*(xx+yy-np.hypot(xx-yy,2*xy))
    rms = np.sqrt(np.maximum(0.,mean(z*z)-h*h))
    good = (small>=.010**2)&(rms<=.004)
    return np.column_stack((np.floor(mx/pitch),np.floor(my/pitch),h,count,rms))[good]


def station_votes(station,origin,basis):
    from recap import read_cloud
    stat = station.archive.stat()
    key = sha256(repr((station,stat.st_size,stat.st_mtime_ns,LIMIT,RADIUS,PITCH,"v1")).encode())
    for item in (origin,basis):
        key.update(np.asarray(item,dtype="<f8").tobytes())
    path = ROOT/".cache"/"site-planes"/(station.name+"-"+key.hexdigest()[:16]+".npz")
    if not path.exists():
        p,_ = read_cloud(station,limit=LIMIT)
        p = p[np.linalg.norm(p,axis=1)<RADIUS]
        p = (p+np.subtract(station.origin,origin))@basis
        # Reserve one in five records before estimating the surface.
        test = np.arange(len(p))%5==4
        votes = cells(p[~test])
        held = p[test]
        path.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=path.parent,delete=False) as out:
            np.savez_compressed(out,votes=votes,held=held.astype("<f4"),sampled=len(p))
        Path(out.name).replace(path)
    return path


def collect(stations,origin,basis,progress=print):
    votes,paths = [],[]
    sampled = 0
    def read(station):
        return station_votes(station,origin,basis)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,path in enumerate(pool.map(read,stations.values())):
            with np.load(path,allow_pickle=False) as data:
                v = data["votes"]
                sampled += int(data["sampled"])
                votes.append(np.column_stack((v,np.full(len(v),i))))
            paths.append(path)
            if (i+1)%40==0:
                progress(f"Горизонтальные поверхности · {i+1}/{len(stations)}")
    return np.vstack(votes),paths,sampled


def components(coords,minimum):
    """Four-connected occupied cells only, including across block borders."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(coords)
    edges = cKDTree(coords).query_pairs(1.01,output_type="ndarray")
    adj = coo_matrix((np.ones(len(edges)),edges.T),shape=(n,n))
    _,labels = connected_components(adj,directed=False)
    sizes = np.bincount(labels)
    order = np.argsort(labels)
    starts = np.r_[0,np.cumsum(sizes)]
    for k in np.flatnonzero(sizes>=minimum):
        yield order[starts[k]:starts[k+1]]


def proposals(votes,multi,pitch,minimum):
    """Find height modes and require spatial overlap of independent station footprints."""
    if len(votes)<minimum:
        return
    v = votes[np.argsort(votes[:,2])]
    z = v[:,2]
    # Overlapping vertical windows avoid suppressing small decks next to stronger peaks.
    bounds = np.arange(z[0]-TOL,z[-1]+TOL,TOL)
    for level in bounds:
        a,b = np.searchsorted(z,[level-TOL,level+TOL])
        if b-a<minimum:
            continue
        window = v[a:b]
        ij,idx = np.unique(window[:,:2].astype(int),axis=0,return_inverse=True)
        idx = idx.ravel()
        if len(ij)<minimum:
            continue
        for ids in components(ij,minimum):
            coords = ij[ids]
            extent = (np.ptp(coords,axis=0)+1)*pitch
            if min(extent)<1.2 or len(ids)*pitch**2<.35*extent.prod():
                continue
            include = np.zeros(len(ij),bool)
            include[ids] = True
            rows = window[include[idx]]
            h = float(np.median(rows[:,2]))
            if np.median(abs(rows[:,2]-h))>.006:
                continue
            if multi:
                key = np.unique(np.column_stack((idx[include[idx]],rows[:,5])),axis=0)
                shared = (np.bincount(key[:,0].astype(int))>=2).sum()
                if shared<max(20,len(ids)*.1):
                    continue
            yield h,coords,rows


def cell_ids(coords,low,shape):
    local = coords.astype(np.int64)-low
    return np.ravel_multi_index(local.T,shape)


def protected(parts,basis,pitch):
    # Existing observations retain their IDs. Protect both measured pipes
    # and the unobserved intervals already flagged for joint inspection.
    planes,segments = [],[]
    for o in parts:
        if o["type"]=="slab" and "footprint" in o:
            mid = np.asarray(o["center"])@basis
            low = np.rint((mid[:2]-np.asarray(o["size"][:2])/2)/pitch).astype(int)
            planes.append((mid[2],low,footprint_mask(o["footprint"])))
        if o["type"]=="pipe":
            for item in [o,*o.get("gapReviews",[])]:
                segments.append((*np.asarray(item["center"])@basis,*np.asarray(item["axis"])@basis,
                                 item["length"]/2,item["radius"]))
    return planes,np.asarray(segments).reshape(-1,8)


def clear_cells(coords,level,planes,segments,pitch):
    allowed = np.ones(len(coords),bool)
    for h,low,mask in planes:
        if abs(level-h)>.04:
            continue
        ij = coords-low
        inside = ((ij>=0)&(ij<mask.shape)).all(1)
        allowed[inside] &= ~mask[tuple(ij[inside].T)]
    if not len(segments):
        return allowed
    centers = np.column_stack(((coords+.5)*pitch,np.full(len(coords),level)))
    lower,upper = centers.min(0),centers.max(0)
    pad = pitch/np.sqrt(2)+TOL
    bounds = abs(segments[:,3:6])*segments[:,6,None]+segments[:,7,None]+pad
    close = ((segments[:,:3]+bounds>=lower)&(segments[:,:3]-bounds<=upper)).all(1)
    for pipe in segments[close]:
        delta = centers-pipe[:3]
        t = np.clip(delta@pipe[3:6],-pipe[6],pipe[6])
        allowed &= np.linalg.norm(delta-t[:,None]*pipe[3:6],axis=1)>pipe[7]+pad
    return allowed


def make_surface(coords,rows,held,names,basis,pitch):
    low = coords.min(0)
    shape = coords.max(0)-low+1
    dims = shape*pitch
    if (min(dims)<1.2 or shape.prod()>2000000 or len(coords)<.35*shape.prod()):
        return
    mask = np.zeros(shape,bool)
    mask[tuple((coords-low).T)] = True
    def inside(ij):
        ij = ij.astype(int)-low
        keep = ((ij>=0)&(ij<shape)).all(1)
        keep[keep] = mask[tuple(ij[keep].T)]
        return keep
    rows = rows[inside(rows[:,:2])]
    level = float(np.median(rows[:,2]))
    if np.max(abs(rows[:,2]-level))>.018:
        return
    # Reject tilted strips that merely pass through the height window.
    xy = rows[:,:2]*pitch
    slope = np.linalg.lstsq(xy-xy.mean(0),rows[:,2]-rows[:,2].mean(),rcond=None)[0]
    if np.linalg.norm(slope)>.008:
        return
    counts = np.zeros(mask.size,dtype=np.int32)
    station_ids = np.unique(rows[:,5].astype(int))
    sources,errors = [],[]
    checked = np.zeros(shape,bool)
    for i in station_ids:
        keys = np.unique(cell_ids(rows[rows[:,5]==i,:2],low,shape))
        counts[keys] += 1
        if len(keys)>=15:
            sources.append(i)
        p = held(i)
        a,b = np.searchsorted(p[:,2],[level-.025,level+.025])
        nearby = p[a:b]
        ij = np.floor(nearby[:,:2]/pitch).astype(int)
        keep = inside(ij)
        delta = abs(nearby[keep,2]-level)
        errors.append(delta)
        checked[tuple((ij[keep][delta<=TOL]-low).T)] = True
    shared = int((counts>=2).sum())
    if names and (len(sources)<2 or shared<max(20,len(coords)*.1)):
        return
    err = np.concatenate(errors)
    hits = int(checked.sum())
    if hits<len(coords)*.55 or np.median(err)>.008 or np.mean(err<=TOL)<.70:
        return
    mid = np.r_[low*pitch+dims/2,level]
    check = dict(checkedCells=hits,points=len(err),within=int((err<=TOL).sum()),
                 median=float(np.median(err)),rects=list(rectangles(checked)),
                 multiScan=bool(names))
    return dict(type="slab",method="level-grid",basis=basis,center=basis@mid,size=np.r_[dims,0.],
                area=round(len(coords)*pitch**2,4),support=int(rows[:,3].sum()),
                residual=float(np.median(abs(rows[:,2]-level))),
                footprint=dict(axis=2,broad=True,neighbours=[],shape=shape.tolist(),
                               occupied=len(coords),rects=list(rectangles(mask))),
                stationsSeen=[names[i] for i in sources] if names else [],
                blocks=[],sharedCells=shared,levelCheck=check)


def recover(votes,held,names,basis,parts):
    pitch = PITCH if names else FILE_PITCH
    minimum = int(np.ceil(MIN_AREA/pitch**2))
    planes,segments = protected(parts,basis,pitch)
    candidates = sorted(proposals(votes,bool(names),pitch,minimum),key=lambda x:-len(x[1]))
    surfaces = []
    for h,ij,rows in candidates:
        remaining = ij[clear_cells(ij,h,planes,segments,pitch)]
        if len(remaining)<minimum:
            continue
        for ids in components(remaining,minimum):
            region = remaining[ids]
            o = make_surface(region,rows,held,names,basis,pitch)
            if o is None:
                continue
            surfaces.append(o)
            planes.append((float(o["center"][2]),region.min(0),footprint_mask(o["footprint"])))
    return surfaces


def ordered(p):
    return p[np.argsort(p[:,2])]


def survey_surfaces(stations,origin,basis,parts):
    from functools import lru_cache
    v,paths,total = collect(stations,origin,basis)
    @lru_cache(maxsize=32)
    def held(i):
        with np.load(paths[i],allow_pickle=False) as data:
            return ordered(data["held"])
    result = recover(v,held,list(stations),basis,parts)
    held.cache_clear()
    return result,total


def cloud_surfaces(points,basis,parts):
    q = points@basis
    reserve = np.arange(len(points))%5==4
    held = ordered(q[reserve])
    # Two height offsets protect returns split by a bin boundary. Each
    # local height cluster contributes only its best-supported vote.
    v = np.vstack([cells(q[~reserve],pitch=FILE_PITCH,offset=offset)
                   for offset in (0.,.015)])
    if not len(v):
        return []
    v = v[np.lexsort((v[:,2],v[:,1],v[:,0]))]
    start = np.r_[True,(np.diff(v[:,:2],axis=0)!=0).any(1)|(np.diff(v[:,2])>.020)]
    group = np.cumsum(start)
    order = np.lexsort((v[:,4],-v[:,3],group))
    v = v[order[np.r_[True,np.diff(group[order])!=0]]]
    return recover(np.column_stack((v,np.zeros(len(v)))),lambda _:held,[],basis,parts)


def add_levels(parts,points,origin,basis,meta,cloud=None):
    if cloud is None:
        from recap import catalog
        found,total = survey_surfaces(catalog(ROOT)[0],origin,basis,parts)
    else:
        found = cloud_surfaces(points,basis,parts)
        total = len(points)
    begin = max((o["id"] for o in parts),default=0)+1
    for i,o in enumerate(found,begin):
        o["id"] = i
        parts.append(o)
    meta["levelGrid"] = dict(sampled=total,added=len(found),pitch=PITCH if cloud is None else FILE_PITCH,
                             area=round(sum(o["area"] for o in found),3),
                             occupied=sum(o["footprint"]["occupied"] for o in found),
                             checkedCells=sum(o["levelCheck"]["checkedCells"] for o in found))
