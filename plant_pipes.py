"""Second pass over unexplained returns of a registered survey (metres)."""
import numpy as np
from scipy.spatial import cKDTree

from site_tiles import windows, label, merge, corner_fit


def local_normals(p):
    # A shorter baseline helps on small pipes. Reject lines and flat tangencies
    # to the principal planes before voting, but keep them for the final fit.
    tree = cKDTree(p)
    normals = np.empty_like(p)
    for i in range(0,len(p),25000):
        q = p[i:i+25000]
        near = p[tree.query(q,k=9,workers=3)[1]]
        d = near-near.mean(axis=1,keepdims=True)
        eig,axes = np.linalg.eigh(d.transpose(0,2,1)@d)
        n = axes[:,:,0]
        n[(eig[:,0]>.20*eig[:,1])|(eig[:,1]<.04*eig[:,2])] = 0
        normals[i:i+len(q)] = n
    return normals


def peaks(xy,normals):
    # Both signs are possible. Radii here are only search scales, never
    # constraints on the exported radius. Keep peaks supported across angles.
    diagonal = abs(normals).min(1)>.13
    xy,normals = xy[diagonal],normals[diagonal]
    if len(xy)<30:
        return
    candidates = []
    for r in (.035,.055,.08,.115,.16,.22,.30,.40):
        pitch = max(.013,.18*r)
        c = np.vstack((xy+r*normals,xy-r*normals))
        cells = np.rint(c/pitch).astype(np.int64)
        cells -= cells.min(0)
        keys = np.ravel_multi_index(cells.T,cells.max(0)+1)
        order = np.argsort(keys)
        start = np.r_[0,np.flatnonzero(np.diff(keys[order]))+1]
        counts = np.diff(np.r_[start,len(order)])
        for k in np.argsort(-counts)[:120]:
            if counts[k]<10:
                break
            idx = order[start[k]:start[k]+counts[k]]
            a,b = normals[idx%len(xy)].T
            if (a@a)*(b@b)-(a@b)**2 < .047*len(a)**2:
                continue
            candidates.append((-len(a),r,c[idx].mean(0)))
    for _,r,c in sorted(candidates,key=lambda x:x[0])[:100]:
        yield c,r


def sections(q,n,axis,basis):
    good = (abs(n[:,axis])<.24)&(np.sum(n*n,axis=1)>.5)
    uv = np.delete(q[good],axis,1)
    if len(uv)<65:
        return
    z = q[good,axis]
    normal = np.delete(n[good],axis,1)
    normal /= np.linalg.norm(normal,axis=1,keepdims=True)
    tree = cKDTree(uv)
    seen = []
    for center,radius in peaks(uv,normal):
        if any(np.linalg.norm(center-c)<.08*r+.008 and abs(radius-r)<.2*r for c,r in seen):
            continue
        idx = np.array(tree.query_ball_point(center,radius*1.48+.02),dtype=int)
        for step in (0,1,2,3):
            d = uv[idx]-center
            dist = np.hypot(*d.T)
            aligned = abs((d*normal[idx]).sum(1)) > (.89 if step==0 else .935)*dist
            keep = idx[aligned & (abs(dist-radius)<(max(.012,.35*radius) if not step else min(.23*radius,.022/step)))]
            if len(keep)<48:
                break
            delta = uv[keep]-center
            adjust = np.linalg.lstsq(np.c_[2*delta,np.ones(len(delta))],(delta**2).sum(1),rcond=None)[0]
            center = center+adjust[:2]
            radius = np.sqrt(max(0.,adjust[2]+adjust[:2]@adjust[:2]))
        if len(keep)<48 or not .024<radius<.48:
            continue
        if any(np.linalg.norm(center-c)<.012 and abs(radius-r)<.012 for c,r in seen):
            continue
        seen.append((center,radius))
        ordered = keep[np.argsort(z[keep])]
        for part in np.split(ordered,np.flatnonzero(np.diff(z[ordered])>.165)+1):
            if len(part)<48:
                continue
            lo,hi = np.percentile(z[part],[1,99])
            if hi-lo<max(.5,3*radius):
                continue
            d = uv[part]-center
            angle = np.arctan2(d[:,1],d[:,0])
            hist = np.histogram2d(z[part],angle,bins=(6,20),range=((lo,hi),(-np.pi,np.pi)))[0]
            if ((hist>0).sum(1)>=3).sum()<5 or (hist.sum(0)>=3).sum()<6:
                continue
            err = float(np.median(abs(np.hypot(*d.T)-radius)))
            if err<=min(.005,.075*radius):
                yield dict(type="pipe",method="section-vote",center=basis@np.insert(center,axis,(hi+lo)/2),
                           axis=basis[:,axis],length=hi-lo,radius=radius,support=len(part),residual=err)


def check_pipe(o,p):
    from semantics import distance
    if len(p)<14:
        return
    err = distance(p,o,None)
    good = err<=min(.012,.15*o["radius"])
    if good.sum()<14:
        return
    d = p[good]-o["center"]
    u = o["axis"]
    z = d@u
    v = np.eye(3)[np.argmin(abs(u))]
    v = np.cross(u,v)
    angle = np.arctan2(d@np.cross(u,v),d@v)
    cells = np.histogram2d(z,angle,bins=(5,16),range=((-o["length"]/2,o["length"]/2),(-np.pi,np.pi)))[0]
    median = float(np.median(err[good]))
    if (cells.sum(1)>0).sum()>=4 and (cells.sum(0)>0).sum()>=5 and median<=.006:
        return dict(points=int(good.sum()),median=median)


def pipes(points,base,hold,basis,width,progress=print):
    p = points[(base==0)&~hold]
    parts = []
    for i,(key,_,idx) in enumerate(windows(p,basis,width,1.0)):
        if len(idx)<100:
            continue
        q = p[idx]@basis
        normals = local_normals(q)
        for k in (0,1,2):
            for obj in sections(q,normals,k,basis):
                obj["blocks"] = [label(key)]
                parts.append(obj)
        if i%20==0:
            progress(f"Поиск дополнительных труб · блок {i+1}, найдено {len(parts)}")
    p = points[hold & (base==0)]
    tree = cKDTree(p)
    accepted = []
    for o in merge(parts)[0]:
        radius = np.hypot(o["length"]/2,o["radius"])+.015
        check = check_pipe(o,p[tree.query_ball_point(o["center"],radius)])
        if check and not corner_fit(o,p,tree):
            o["tileCheck"] = check
            accepted.append(o)
    return accepted

def filter_pipes(proposals,objects,points,base,basis):
    """Keep distinct reaches with new scan support. Never stretch an existing pipe."""
    from semantics import distance
    tree = cKDTree(points)
    result = []
    existing = [o for o in objects if o["type"]=="pipe"]
    centers = np.empty((len(existing)+len(proposals),3))
    axes = np.empty_like(centers)
    lengths = np.empty(len(centers))
    radii = np.empty(len(centers))
    def record(i,o):
        centers[i],axes[i],lengths[i],radii[i] = o["center"],o["axis"],o["length"],o["radius"]
    for i,o in enumerate(existing):
        record(i,o)
    ids = base.copy()
    last = max((o["id"] for o in objects),default=0)
    for o in sorted(proposals,key=lambda x:(-x["support"],x["residual"])):
        n = len(existing)+len(result)
        u,c = np.asarray(o["axis"]),np.asarray(o["center"])
        length,r = o["length"],o["radius"]
        delta = centers[:n]-c
        axial = delta@u
        lateral = np.linalg.norm(delta-axial[:,None]*u,axis=1)
        overlap = (lengths[:n]+length)/2-abs(axial)
        if np.any((abs(axes[:n]@u)>.996)&(lateral<np.maximum(.035,.48*(radii[:n]+r)))&
                  (overlap>np.minimum(.18,.20*np.minimum(lengths[:n],length)))):
            continue
        idx = np.array(tree.query_ball_point(c,np.hypot(length/2,r)+.015),dtype=int)
        hits = idx[distance(points[idx],o,basis)<=min(.012,.15*r)]
        free = hits[ids[hits]==0]
        if len(free)<max(60,.72*len(hits)):
            continue
        record(n,o)
        o["id"] = last+len(result)+1
        ids[free] = o["id"]
        result.append(o)
    return result,ids
