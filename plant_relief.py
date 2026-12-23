"""Connected, measured elevation grids over unassigned LiDAR returns, in metres."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from site_tiles import address, groups, label


def surfaces(uvz,pitch):
    """Estimate multiple locally flat levels in a pixel, preserving overhangs."""
    if len(uvz)<45:
        return
    grid = np.floor(uvz[:,:2]/pitch).astype(np.int64)
    low = grid.min(0)
    shape = np.ptp(grid,axis=0)+3
    key = np.ravel_multi_index((grid-low).T,shape)
    order = np.lexsort((uvz[:,2],key))
    u,v,z = uvz[order].T
    # Split across depth jumps. A diagonal strip or a vertical edge is not a level.
    first = np.r_[0,np.flatnonzero((np.diff(key[order])!=0)|(np.diff(z)>.026))+1]
    count = np.diff(np.r_[first,len(z)])
    def avg(a):
        return np.add.reduceat(a,first)/count
    h = avg(z)
    x,y = avg(u),avg(v)
    xx,yy,xy = avg(u*u)-x*x,avg(v*v)-y*y,avg(u*v)-x*y
    spread = .5*(xx+yy-np.hypot(xx-yy,2*xy))
    keep = (count>=3)&(spread>.010**2)&(avg(z*z)-h*h<.013**2)
    if keep.sum()<12:
        return
    cells = grid[order[first[keep]]]
    depth = h[keep]
    pixels = key[order[first[keep]]]
    cnt = count[keep]
    # Link only touching pixels at compatible depths. No closing across missing cells.
    stride = np.ptp(depth)+2.
    codes = pixels*stride+depth
    a = np.arange(len(cells))
    edges = []
    for step in (1,shape[1]):
        target = codes+step*stride
        right = np.searchsorted(codes,target).clip(0,len(a)-1)
        left = np.maximum(0,right-1)
        b = np.where(abs(codes[right]-target)<abs(codes[left]-target),right,left)
        take = abs(codes[b]-target)<min(.05,.20*pitch)
        edges.append(np.array([a[take],b[take]]))
    rows,cols = np.hstack(edges)
    graph = coo_matrix((np.ones(len(rows),bool),(rows,cols)),shape=(len(a),len(a)))
    _,labels = connected_components(graph,directed=False)
    sizes = np.bincount(labels)
    active = np.flatnonzero(sizes[labels]>=12)
    if not len(active):
        return
    active = active[np.argsort(labels[active],kind="stable")]
    for ids in np.split(active,np.flatnonzero(np.diff(labels[active]))+1):
        # A folded surface cannot be represented by a single-valued grid.
        if np.any(np.diff(pixels[ids])==0):
            continue
        coords = cells[ids]
        shape2 = np.ptp(coords,axis=0)+1
        if shape2.min()<2 or len(ids)<.13*shape2.prod():
            continue
        yield coords,depth[ids],cnt[ids]


def interpolate(values,fractions):
    """Same diagonal as planar.triangles: (0,0) to (1,1)."""
    x,y = fractions.T
    a,b,c,d = values.T
    return a*(1-np.maximum(x,y))+c*np.minimum(x,y)+b*np.maximum(x-y,0)+d*np.maximum(y-x,0)


def corners(coords,depth):
    stride = np.ptp(coords[:,1])+2
    idx = (coords[:,0]-coords[:,0].min())*stride+coords[:,1]-coords[:,1].min()
    indices = idx[:,None]+[0,stride,stride+1,1]
    flat = indices.ravel()
    weight = np.bincount(flat)
    values = np.bincount(flat,np.repeat(depth,4))/np.maximum(1,weight)
    return values[indices]


def held_check(query,coords,vertices,pitch):
    # Evaluate a disjoint sample against the exact piecewise-linear surface.
    uv = query[:,:2]/pitch
    ij = np.floor(uv).astype(np.int64)
    low = coords.min(0)
    shape = np.ptp(coords,axis=0)+1
    inside = ((ij>=low)&(ij<low+shape)).all(1)
    if inside.sum()<12:
        return
    index = np.full(shape,-1,dtype=int)
    index[tuple((coords-low).T)] = np.arange(len(coords))
    idx = index[tuple((ij[inside]-low).T)]
    sel = np.flatnonzero(inside)[idx>=0]
    idx = idx[idx>=0]
    err = abs(query[sel,2]-interpolate(vertices[idx],uv[sel]-ij[sel]))
    near = err<=.05
    within = err<=.02
    n = int(within.sum())
    checked = len(np.unique(idx[within]))
    if n<12 or checked<max(6,.38*len(coords)) or n<.70*near.sum():
        return
    median = float(np.median(err[near]))
    if median<=.011:
        return dict(points=n,median=median,checkedCells=checked,near=int(near.sum()))


def grid_parts(p,hold,basis,axis,pitch):
    from planar import rectangles
    order = [(axis+1)%3,(axis+2)%3,axis]
    xyz = p[:,order]
    train,query = xyz[~hold],xyz[hold]
    for coords,depth,count in surfaces(train,pitch):
        start = coords.min(0)
        shape = np.ptp(coords,axis=0)+1
        level = float(np.median(depth))
        heights = np.rint((corners(coords,depth)-level)*1000).astype(int)
        vertices = level+heights*.001
        check = held_check(query,coords,vertices,pitch)
        if not check:
            continue
        # The four offsets are stored in row-major order of occupied cells.
        mask = np.zeros(shape,bool)
        mask[tuple((coords-start).T)] = True
        center = np.empty(3)
        size = np.empty(3)
        center[order] = [*((start+shape*.5)*pitch),level]
        size[order] = [*(shape*pitch),2*np.max(abs(heights))*.001]
        a,b,c,d = (heights*.001).T
        area = .5*pitch*np.sum(np.sqrt(pitch**2+(b-a)**2+(c-b)**2)+
                             np.sqrt(pitch**2+(c-d)**2+(d-a)**2))
        yield dict(type="slab" if axis==2 else "wall",method="survey-grid",basis=basis,
                   center=basis@center,size=size,area=float(area),support=int(count.sum()),
                   residual=check["median"],tileCheck=check,
                   footprint=dict(axis=axis,broad=True,neighbours=[],shape=shape.tolist(),
                                  occupied=len(coords),rects=list(rectangles(mask)),offsetsMM=heights.tolist()))


def panels(points,ids,hold,basis,width,progress=print):
    from semantics import assign
    from scipy.spatial import cKDTree
    parts = []
    remaining = np.flatnonzero(ids==0)
    blocks = groups(address(points[remaining],basis,width))
    for i,(key,idx) in enumerate(blocks.items()):
        if i%20==0:
            progress(f"Поверхности по высотам · блок {i+1} из {len(blocks)}, найдено {len(parts)}")
        block = remaining[idx]
        code = label(key)
        for k in (2,0,1):
            if len(block)<60:
                break
            p = points[block]
            candidates = list(grid_parts(p@basis,hold[block],basis,k,.25))
            for o in candidates:
                o.update(id=len(parts)+1,blocks=[code],ownerBlock=code)
                parts.append(o)
            if candidates and k!=1:
                hits,_,_ = assign(p,candidates,basis,tree=cKDTree(p))
                block = block[hits==0]
    return parts

def attach(objects,additional,grids,basis,meta):
    """Keep the original IDs (including elbow links) and index the extra reaches."""
    tiles = {t["code"]:t for t in meta["tiles"]}
    last = max((o["id"] for o in objects),default=0)
    for i,o in enumerate(additional+grids,1):
        code = label(address(np.asarray(o["center"])[None,:],basis,meta["width"])[0])
        if code not in tiles:
            code = min(tiles,key=lambda c:np.linalg.norm(np.subtract(tiles[c]["center"],o["center"])))
        o.update(id=last+i,ownerBlock=code)
        tiles[code]["objects"] += 1
        objects.append(o)
    meta["multiBlock"] += sum(len(o["blocks"])>1 for o in additional)
    meta["completion"] = dict(baseElements=last,baseAssigned=meta.get("assigned",0),
                              pipes=len(additional),pipeLength=sum(o["length"] for o in additional),
                              grids=len(grids),gridArea=sum(o["area"] for o in grids),heldFraction=.25)


def complete(objects,points,basis,meta,progress=print):
    from semantics import assign
    from scipy.spatial import cKDTree
    from plant_pipes import pipes,filter_pipes
    progress("Ищем непривязанные точки…")
    ids,_,_ = assign(points,objects,basis,tree=cKDTree(points))
    meta["assigned"] = int(np.count_nonzero(ids))
    hold = np.random.default_rng(312).random(len(points))<.25
    proposals = pipes(points,ids,hold,basis,meta["width"],progress)
    extra,covered = filter_pipes(proposals,objects,points,ids,basis)
    progress(f"Подтверждены дополнительные участки труб · {len(extra)}")
    grids = panels(points,covered,hold,basis,meta["width"],progress)
    attach(objects,extra,grids,basis,meta)
