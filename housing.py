"""Fit an open surface of revolution to a measured bulge between two observed rims."""
import numpy as np


def fit(left,right,scans):
    """Use one scan for the whole span. Reserve a third of its sampled points for validation."""
    from scipy.ndimage import label
    from site_pipes import pooled
    names = left["rimCheck"]["witnesses"]
    name = max(names,key=lambda n:len(scans[n]))
    p = pooled({name:scans[name]})
    axis = left["axis"]
    base = left["center"]+axis*left["length"]/2
    length = (right["center"]-base)@axis-right["length"]/2
    if not .14<=length<=1.2:
        return
    u = left["startDir"]
    v = np.cross(axis,u)
    x,y,z = ((p-base)@np.column_stack([u,v,axis])).T
    r = np.hypot(x,y)
    t = np.arctan2(y,x)%(2*np.pi)
    other = np.arctan2(right["startDir"]@v,right["startDir"]@u)
    common = (t<=left["sweep"])&((t-other)%(2*np.pi)<=right["sweep"])
    rim = min(left["radius"],right["radius"])
    valid = common&(z>.008)&(z<length-.008)&(r<rim-.006)&(r>.35*rim)
    held = np.random.default_rng(42).permutation(len(p))%3==0
    train = valid&~held
    # Retain one contiguous arc with measurements along almost the entire span.
    bins = max(1,round(left["sweep"]/np.deg2rad(10)))
    hist,edges,_ = np.histogram2d(t[train],z[train],(bins,10),((0,left["sweep"]),(.008,length-.008)))
    groups,n = label((hist>0).sum(1)>=9)
    if not n:
        return
    ids = np.flatnonzero(groups==1+np.bincount(groups)[1:].argmax())
    span = train&(t>=edges[ids[0]])&(t<=edges[ids[-1]+1])
    start,end = np.quantile(t[span],[.01,.99])
    sweep = end-start
    if sweep<np.pi/3:
        return
    seen = (t>=start)&(t<=end)
    fit_mask = train&seen
    levels = np.linspace(.008,length-.008,int(np.clip(round(length/.02),8,40))+1)
    knots = []
    for a,b in zip(levels,levels[1:]):
        section = fit_mask&(z>=a)&(z<b)
        if section.sum()<8:
            return
        knots.append([np.median(z[section]),np.median(r[section])])
    z0,r0 = np.array(knots).T
    middle = (z0>.25*length)&(z0<.75*length)
    shoulder = max(np.median(r0[:2]),np.median(r0[-2:]))
    if (r0[middle]>shoulder+.015).sum()<2 or np.max(abs(np.diff(r0)/np.diff(z0)))>1.5:
        return
    # Continue each neck only to the inner plane of its rim.
    meridian = np.array([[0.,r0[0]],*knots,[length,r0[-1]]])
    err = abs(r-np.interp(z,*meridian.T))
    # Trim sectors where the data deviate systematically from a revolved surface.
    sectors = np.linspace(start,end,1+max(6,round(sweep/np.deg2rad(10))))
    total = np.histogram(t[fit_mask],sectors)[0]
    hits = np.histogram(t[fit_mask&(err<=.008)],sectors)[0]
    runs,n = label((hits>=10)&(hits>=.75*total))
    if not n:
        return
    keep = np.flatnonzero(runs==1+np.bincount(runs)[1:].argmax())
    start,end = sectors[keep[0]],sectors[keep[-1]+1]
    sweep = end-start
    if sweep<np.pi/3:
        return
    seen = (t>=start)&(t<=end)
    fit_mask &= seen
    test = held&seen&(z>.008)&(z<length-.008)&(r<rim+.015)
    near = test&(err<=.008)
    coverage = np.histogram2d(z[near],t[near],(8,5),((0,length),(start,end)))[0]
    if ((coverage>0).sum(1).min()<3 or coverage.sum(1).min()<6 or
            near.sum()<.85*test.sum() or np.median(err[test])>.004):
        return
    # Include a radial step only where the inner rim face itself was measured.
    steps = []
    for pos,neck,outer in ((0.,r0[0],left["radius"]),(length,r0[-1],right["radius"])):
        if outer-neck<.02:
            steps.append(None)
            continue
        face = seen&(abs(z-pos)<.010)&(r>neck+.004)&(r<outer-.004)
        cells = np.histogram2d(r[face],t[face],(3,5),((neck+.004,outer-.004),(start,end)))[0]
        steps.append(float(outer) if face.sum()>=25 and (cells>0).sum(1).min()>=4 else None)
    good = fit_mask&(err<=.008)
    check = dict(source=name,rims=[left["id"],right["id"]],within=int(near.sum()),tested=int(test.sum()),
                 median=float(np.median(err[test])),p90=float(np.quantile(err[test],.9)),
                 bands=coverage.sum(1).astype(int).tolist())
    return dict(type="housing",method="rim-profile",center=base+axis*length/2,axis=axis,
                startDir=u*np.cos(start)+v*np.sin(start),sweep=sweep,length=length,
                steps=steps,meridian=meridian.tolist(),radius=max(r0),support=int(good.sum()),
                residual=np.median(err[fit_mask]),bodyCheck=check,blocks=[],
                stationsSeen=[] if name=="input" else [name])


def profile(o):
    """Meridian in (axial distance from the left rim, radius), including observed shoulders."""
    line = np.asarray(o["meridian"],dtype=float)
    if (line.ndim!=2 or line.shape[1]!=2 or len(line)<2 or not np.isfinite(line).all() or
            not 0<o["sweep"]<2*np.pi or (line[:,1]<=0).any() or
            not np.all(np.diff(line[:,0])>0) or not np.allclose(line[[0,-1],0],[0.,o["length"]]) or
            not np.isclose(line[:,1].max(),o["radius"])):
        raise ValueError("Invalid housing profile")
    left,right = o["steps"]
    for radius,edge in ((left,line[0,1]),(right,line[-1,1])):
        if radius is not None and (not np.isfinite(radius) or radius<=edge):
            raise ValueError("Invalid rim shoulder")
    if left is not None:
        line = np.vstack(([0.,left],line))
    if right is not None:
        line = np.vstack((line,[o["length"],right]))
    return line


def mesh(o):
    """Open tessellation in local IFC coordinates, with zero-based face indices."""
    line = profile(o)
    angle = np.linspace(0.,o["sweep"],65)
    z,r = line.T
    xyz = np.stack((r[:,None]*np.cos(angle),r[:,None]*np.sin(angle),
                    np.broadcast_to(z[:,None],(len(z),len(angle)))),axis=-1)
    i = np.arange(xyz.shape[0]*65).reshape(-1,65)[:-1,:-1].ravel()
    faces = np.vstack((np.c_[i,i+1,i+65],np.c_[i+1,i+66,i+65]))
    return xyz.reshape(-1,3),faces


def distance(delta,o):
    """Distance to the finite meridian within the measured angular sector."""
    axis = np.asarray(o["axis"])
    u = delta@o["startDir"]
    v = delta@np.cross(axis,o["startDir"])
    t = np.arctan2(v,u)%(2*np.pi)
    z = delta@axis+o["length"]/2
    r = np.hypot(u,v)
    best = np.full(len(z),np.inf)
    line = profile(o)
    for (a,b),(dz,dr) in zip(line,np.diff(line,axis=0)):
        s = np.clip(((z-a)*dz+(r-b)*dr)/(dz*dz+dr*dr),0,1)
        best = np.minimum(best,np.hypot(z-a-s*dz,r-b-s*dr))
    return np.where((t<=o["sweep"]+1e-10)|(t>=2*np.pi-1e-10),best,np.inf)
