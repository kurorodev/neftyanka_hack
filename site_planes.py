"""Find broad planar observations shared by registered scans, in metres."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from joint_context import PITCH
from planar import footprint_mask, rectangles

from plant_project import ROOT
LIMIT = 420000
RADIUS = 20.
FILE_PITCH = .20
MIN_AREA = 2.
TOL = .012


def cells(points,pitch=PITCH,offset=0.,*,depth=.03):
    """One vote per small, nearly horizontal patch with two-dimensional support."""
    if len(points)<5:
        return np.empty((0,5))
    ijk = np.floor((points+[0.,0.,offset])/[pitch,pitch,depth]).astype(np.int64)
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


def station_votes(station,origin,basis,coarse=False):
    from recap import read_cloud
    stat = station.archive.stat()
    pitch = FILE_PITCH if coarse else PITCH
    key = sha256(repr((station,stat.st_size,stat.st_mtime_ns,LIMIT,RADIUS,pitch,"v1")).encode())
    for item in (origin,basis):
        key.update(np.asarray(item,dtype="<f8").tobytes())
    path = ROOT/".cache"/"site-planes"/(station.name+"-"+key.hexdigest()[:16]+".npz")
    if not path.exists():
        p,_ = read_cloud(station,limit=LIMIT)
        p = p[np.linalg.norm(p,axis=1)<RADIUS]
        p = (p+np.subtract(station.origin,origin))@basis
        # Reserve one in five records before estimating the surface.
        test = np.arange(len(p))%5==4
        votes = shifted_cells(p[~test]) if coarse else cells(p[~test])
        held = p[test]
        path.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=path.parent,delete=False) as out:
            np.savez_compressed(out,votes=votes,held=held.astype("<f4"),sampled=len(p))
        Path(out.name).replace(path)
    return path


def collect(stations,origin,basis,coarse=False,progress=print):
    votes,paths = [],[]
    sampled = 0
    def read(station):
        return station_votes(station,origin,basis,coarse)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,path in enumerate(pool.map(read,stations.values())):
            with np.load(path,allow_pickle=False) as data:
                v = data["votes"]
                sampled += int(data["sampled"])
                votes.append(np.column_stack((v,np.full(len(v),i))))
            paths.append(path)
            if (i+1)%40==0:
                kind = "Вертикальные" if abs(basis[2,2])<.5 else "Горизонтальные"
                progress(f"{kind} поверхности · {int(100*(FILE_PITCH if coarse else PITCH))} см · {i+1}/{len(stations)}")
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


def projected_mask(o,basis,pitch):
    """Cover existing occupied rectangles in the new grid, even with a different yaw or pitch."""
    fp = o["footprint"]
    k = fp["axis"]
    axes = [(k+1)%3,(k+2)%3]
    transform = np.asarray(o["basis"])[:,axes].T @ basis
    size = np.asarray(o["size"])[axes]
    mid = np.asarray(o["center"])@basis
    # Rectangles partition the footprint, so unoccupied openings remain available.
    rects = np.asarray(fp["rects"],dtype=float)
    scale = size/np.asarray(fp["shape"])
    centers = ((rects[:,:2]+rects[:,2:])*scale-size)/2
    half = (rects[:,2:]-rects[:,:2])*scale/2
    xy = mid[:2]+centers@transform[:,:2]
    reach = half@abs(transform[:,:2])
    lo = np.floor((xy-reach)/pitch+1e-7).astype(int)
    hi = np.ceil((xy+reach)/pitch-1e-7).astype(int)
    low = lo.min(0)
    mask = np.zeros(hi.max(0)-low,bool)
    for (a,b),(c,d) in zip(lo-low,hi-low):
        mask[a:c,b:d] = True
    return mid[2],low,mask


def protected(parts,basis,pitch):
    # Existing observations retain their IDs. Protect both measured pipes
    # and the unobserved intervals already flagged for joint inspection.
    planes,segments = [],[]
    for o in parts:
        if "footprint" in o and o["type"] in ("slab","wall"):
            k = o["footprint"]["axis"]
            if abs(np.asarray(o["basis"])[:,k]@basis[:,2])<.999:
                continue
            planes.append(projected_mask(o,basis,pitch))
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
                footprint=dict(axis=2,broad=True,neighbours=[],pitch=pitch,shape=shape.tolist(),
                               occupied=len(coords),rects=list(rectangles(mask))),
                stationsSeen=[names[i] for i in sources] if names else [],
                blocks=[],sharedCells=shared,levelCheck=check)


def recover(votes,held,names,basis,parts,*,coarse=False):
    pitch = PITCH if names and not coarse else FILE_PITCH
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
            planes.append((float(o["center"]@basis[:,2]),region.min(0),footprint_mask(o["footprint"])))
    return surfaces


def ordered(p):
    return p[np.argsort(p[:,2])]


def survey_surfaces(stations,origin,basis,parts,*,coarse=False):
    from functools import lru_cache
    v,paths,total = collect(stations,origin,basis,coarse)
    @lru_cache(maxsize=32)
    def held(i):
        with np.load(paths[i],allow_pickle=False) as data:
            return ordered(data["held"])
    result = recover(v,held,list(stations),basis,parts,coarse=coarse)
    held.cache_clear()
    return result,total


def shifted_cells(points,*,fine=False):
    # Two height offsets protect returns split by a bin boundary. Each
    # local height cluster contributes only its best-supported vote.
    v = np.vstack([cells(points,pitch=FILE_PITCH,offset=offset)
                   for offset in (0.,.015)])
    coarse = unique_votes(v,.020)
    if not fine:
        return coarse
    # Narrow slices separate planes from nearby clutter without relaxing the RMS limit.
    thin = [cells(points,pitch=FILE_PITCH,offset=d,depth=.015) for d in (0.,.0075)]
    return unique_votes(np.vstack([coarse,*thin]),.015)


def unique_votes(v,separation):
    if not len(v):
        return v
    v = v[np.lexsort((v[:,2],v[:,1],v[:,0]))]
    start = np.r_[True,(np.diff(v[:,:2],axis=0)!=0).any(1)|(np.diff(v[:,2])>separation)]
    group = np.cumsum(start)
    order = np.lexsort((v[:,4],-v[:,3],group))
    return v[order[np.r_[True,np.diff(group[order])!=0]]]


def grow_connected(items,train,held,basis,parts):
    """Expand accepted single-file patches only through independently supported neighbours."""
    from scipy.ndimage import binary_propagation
    pitch = FILE_PITCH
    planes,segments = protected(parts+items,basis,pitch)
    for i,o in enumerate(items):
        fp = o["footprint"]
        level = float(o["center"]@basis[:,2])
        low = np.rint(((o["center"]@basis)[:2]-o["size"][:2]/2)/pitch).astype(int)-10
        shape = np.array(fp["shape"])+20
        def slab(p):
            lo,hi = np.searchsorted(p[:,2],[level-TOL,level+TOL])
            near = p[lo:hi]
            ij = np.floor(near[:,:2]/pitch).astype(int)-low
            keep = ((ij>=0)&(ij<shape)).all(1)
            return near[keep],np.ravel_multi_index(ij[keep].T,shape)
        p,ids = slab(train)
        test,test_ids = slab(held)
        if not len(test):
            continue
        n = np.bincount(ids,minlength=shape.prod())
        def mean(v):
            return np.bincount(ids,weights=v,minlength=len(n))/np.maximum(n,1)
        x,y,z = p.T
        xx,yy,xy = mean(x*x)-mean(x)**2,mean(y*y)-mean(y)**2,mean(x*y)-mean(x)*mean(y)
        spread = .5*(xx+yy-np.hypot(xx-yy,2*xy))
        eligible = (n>=4)&(spread>=.012**2)&(mean((z-level)**2)<=.008**2)
        eligible &= np.bincount(test_ids[abs(test[:,2]-level)<=.008],minlength=len(n))>0
        ij = np.argwhere(eligible.reshape(shape))+low
        ij = ij[clear_cells(ij,level,planes,segments,pitch)]
        if not len(ij):
            continue
        mask = np.pad(footprint_mask(fp),10)
        available = mask.copy()
        available[tuple((ij-low).T)] = True
        full = binary_propagation(mask,mask=available)
        extra = full&~mask
        if not extra.any():
            continue
        # Recheck the expanded footprint including less accurate held-out returns.
        a,b = np.searchsorted(held[:,2],[level-.025,level+.025])
        nearby = held[a:b]
        loc = np.floor(nearby[:,:2]/pitch).astype(int)-low
        keep = ((loc>=0)&(loc<shape)).all(1)
        keep[keep] = full[tuple(loc[keep].T)]
        err = abs(nearby[keep,2]-level)
        if np.median(err)>.008 or np.mean(err<=TOL)<.70:
            continue
        checked = np.zeros_like(full)
        checked[tuple(loc[keep][err<=TOL].T)] = True
        uv = np.argwhere(full)
        start,end = uv.min(0),uv.max(0)+1
        crop = tuple(map(slice,start,end))
        result = full[crop]
        if result.mean()<.35:
            continue
        fp.update(rects=list(rectangles(result)),shape=list(map(int,result.shape)),occupied=int(full.sum()))
        o["levelCheck"].update(rects=list(rectangles(checked[crop])),checkedCells=int(checked.sum()),
            points=len(err),within=int((err<=TOL).sum()),median=float(np.median(err)),grown=int(extra.sum()))
        o.update(area=round(fp["occupied"]*pitch**2,4),support=o["support"]+int(n[extra.ravel()].sum()),
                 size=np.r_[(end-start)*pitch,0.],center=basis@np.r_[(low+(start+end)/2)*pitch,level])
        planes.append((level,low+start,result))


def cloud_surfaces(points,basis,parts,*,fine=False):
    q = points@basis
    reserve = np.arange(len(points))%5==4
    held = ordered(q[reserve])
    v = shifted_cells(q[~reserve],fine=fine)
    items = recover(np.column_stack((v,np.zeros(len(v)))),lambda _:held,[],basis,parts)
    if fine and items:
        grow_connected(items,ordered(q[~reserve]),held,basis,parts)
    return items


def wall_frame(points):
    """Estimate one dominant yaw from fitting points, independently of the tile grid."""
    from geometry import frame
    # Keep the same reserve as cloud_surfaces. Cap the normal estimation cost.
    train = points[np.arange(len(points))%5!=4]
    if len(train)<100:
        return np.eye(3)
    sample = train[::max(1,(len(train)+79999)//80000)]
    basis = frame(sample)[2]
    # Snap to cardinal axes within 0.03 degrees to avoid splitting aligned grids.
    return np.eye(3) if abs(basis[0,0]*basis[1,0])<.0005 else basis


def wall_surfaces(points,origin,basis,parts,stations=None,*,fine=False):
    """Fit in two right-handed frames, then restore the common building axes."""
    walls = []
    for axis in (0,1):
        order = [(axis+1)%3,(axis+2)%3,axis]
        local = basis[:,order]
        if stations is None:
            items = cloud_surfaces(points,local,parts,fine=fine)
        else:
            items,_ = survey_surfaces(stations,origin,local,parts,coarse=True)
        for o in items:
            o.update(type="wall",method="wall-grid",basis=basis,size=o["size"][np.argsort(order)])
            o["footprint"]["axis"] = axis
            walls.append(o)
    return walls


def checked_mask(o):
    fp,check = o["footprint"],o["levelCheck"]
    extra = o.get("denseCheck",{})
    return footprint_mask(dict(shape=fp["shape"],occupied=check["checkedCells"]+extra.get("added",0),
                               rects=check["rects"]+extra.get("rects",[])))


def adjacent_edges(items):
    """Count contiguous observed edge length using only checked cells on both faces."""
    from itertools import combinations
    grids = []
    for o in items:
        fp = o["footprint"]
        axis = fp["axis"]
        uv = [(axis+1)%3,(axis+2)%3]
        mask = checked_mask(o)
        step = o["size"][uv]/fp["shape"]
        mid = o["center"]@o["basis"]
        low = mid-o["size"]/2
        grids.append((o,axis,mid,low,uv,step,mask))
    def near(grid,other,along):
        _,axis,mid,low,uv,step,mask = grid
        k = uv.index(other[1])
        edge = other[2][other[1]]
        # A confirmed cell must reach the intersection within 2 cm.
        centers = low[other[1]]+(np.arange(mask.shape[k])+.5)*step[k]
        strip = np.abs(centers-edge)<=step[k]/2+.02
        present = np.moveaxis(mask,k,0)[strip].any(axis=0)
        scale = round(step[1-k]/PITCH)
        return np.flatnonzero(np.repeat(present,scale))+round(low[along]/PITCH)
    count = 0
    for a,b in combinations(grids,2):
        if a[1]==b[1]:
            continue
        along = 3-a[1]-b[1]
        common = np.intersect1d(near(a,b,along),near(b,a,along))
        if len(common)<10:
            continue
        runs = np.split(common,np.flatnonzero(np.diff(common)>1)+1)
        shared = sum(len(r) for r in runs if len(r)>=6)
        if shared<10:
            continue
        for src,dst in ((a,b),(b,a)):
            src[0]["footprint"]["neighbours"].append(dict(id=dst[0]["id"],shared=round(shared*PITCH,3)))
        count += 1
    return count


def add_levels(parts,points,origin,basis,meta,cloud=None,*,first_id=None,fine=False):
    stations = None
    if cloud is None:
        from recap import catalog
        stations = catalog(ROOT)[0]
        found,total = survey_surfaces(stations,origin,basis,parts)
    else:
        basis = wall_frame(points)
        found = cloud_surfaces(points,basis,parts,fine=fine)
        total = len(points)
    walls = wall_surfaces(points,origin,basis,parts,stations,fine=fine)
    if stations:
        from wall_detail import observations, recover as refine_walls
        refine_walls(walls,parts,observations(walls,stations,origin))
    begin = first_id if first_id is not None else max((o["id"] for o in parts),default=0)+1
    for i,o in enumerate(found+walls,begin):
        o["id"] = i
        parts.append(o)
    wide = []
    if stations:
        # Keep all existing IDs and reserve every fine cell before the second pass.
        wide,_ = survey_surfaces(stations,origin,basis,parts,coarse=True)
        for i,o in enumerate(wide):
            o["id"] = begin+len(found)+len(walls)+i
            parts.append(o)
        from wall_detail import link
        meta["wallPairs"] = link(walls)
        dense = [o["denseCheck"] for o in walls if "denseCheck" in o]
        meta["wallDetail"] = dict(refined=len(dense),added=sum(d["added"] for d in dense),
                                  area=round(sum(d["area"] for d in dense),4))
    meta["surfaceEdges"] = adjacent_edges(found+walls+wide)
    for name,items,pitch in (("levelGrid",found,PITCH if stations else FILE_PITCH),
                             ("wallGrid",walls,FILE_PITCH),("wideGrid",wide,FILE_PITCH)):
        meta[name] = dict(sampled=total,added=len(items),pitch=pitch,
                          area=round(sum(o["area"] for o in items),3),
                          occupied=sum(o["footprint"]["occupied"] for o in items),
                          checkedCells=sum(o["levelCheck"]["checkedCells"] for o in items))
