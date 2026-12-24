"""Cross-check visible cylinders and possible flat tops against scan returns."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def station_crops(stations,origin,shells):
    from recap import read_cloud
    centers = np.array([o["center"] for o in shells])
    radii = np.array([o["radius"] for o in shells])
    folder = Path(__file__).parent/".cache"/"equipment"
    folder.mkdir(exist_ok=True,parents=True)
    names = [name for name,st in stations.items()
             if (np.linalg.norm((centers+origin-st.origin)[:,:2],axis=1)<radii+35).any()]
    def crop(name):
        st = stations[name]
        stat = st.archive.stat()
        key = sha256(repr((st,stat.st_size,stat.st_mtime_ns,"v1")).encode())
        for a in (origin,centers,radii):
            key.update(np.asarray(a,dtype="<f8").tobytes())
        target = folder/(name+"-"+key.hexdigest()[:16]+".npy")
        if not target.exists():
            p,_ = read_cloud(st,limit=300000)
            p += np.subtract(st.origin,origin)
            keep = np.zeros(len(p),bool)
            for c,r in zip(centers,radii):
                if np.linalg.norm((c+origin-st.origin)[:2])>r+35:
                    continue
                ids = np.flatnonzero((abs(p[:,0]-c[0])<r+.4)&(abs(p[:,1]-c[1])<r+.4))
                keep[ids] |= np.linalg.norm(p[ids,:2]-c[:2],axis=1)<r+.4
            with NamedTemporaryFile(dir=folder,delete=False) as f:
                np.save(f,p[keep],allow_pickle=False)
            Path(f.name).replace(target)
        return target
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name,path in zip(names,pool.map(crop,names)):
            yield name,np.load(path,allow_pickle=False)

def horizontal_crops(stations,origin,shells):
    """Clip stations to oriented boxes, including the margin for axial extensions."""
    from site_pipes import read_station
    boxes = {}
    for o in shells:
        axis,start = o["axis"],o["startDir"]
        basis = np.column_stack([start,np.cross(axis,start),axis])
        size = np.array([2*o["radius"]+.8]*2+[o["length"]+4.2])
        box = dict(center=o["center"],basis=basis,size=size)
        for name,st in stations.items():
            local = (np.subtract(st.origin,origin)-o["center"])@basis
            radial = max(0.,np.linalg.norm(local[:2])-o["radius"])
            axial = max(0.,abs(local[2])-o["length"]/2)
            if np.hypot(radial,axial)<35:
                boxes.setdefault(name,[]).append(box)
    def crop(name):
        return read_station(stations[name],origin,boxes[name])
    with ThreadPoolExecutor(max_workers=3) as pool:
        yield from zip(boxes,pool.map(crop,boxes))


def coordinates(o,p):
    d = p-o["center"]
    u = d@o["startDir"]
    v = d@np.cross(o["axis"],o["startDir"])
    return np.hypot(u,v)-o["radius"],np.arctan2(v,u)%(2*np.pi),d@o["axis"]


def extension(z,t,err,source,sweep,half):
    """Stop at the first unsupported 10 cm strip, including the original edge."""
    length = 0.
    for i in range(-1,20):
        lo = half+i*.1
        take = (z>=lo)&(z<lo+.1)
        good = take&(err<=.015)
        if good.sum()<30 or good.sum()<.55*take.sum():
            break
        if (np.bincount(source[good])>=4).sum()<2:
            break
        if (np.histogram(t[good],12,(0,sweep))[0]>=2).sum()<8:
            break
        if np.max(np.diff(np.r_[lo,np.sort(z[good]),lo+.1]))>.045:
            break
        length = max(length,float(np.max(z[good])-half))
    return length


def check(o,points,source,names,top=None):
    delta,t,z = coordinates(o,points)
    valid = (t<=o["sweep"])&(abs(delta)<=.035)
    z,t,err,src = z[valid],t[valid],abs(delta[valid]),source[valid]
    h = o["length"]/2
    low,high = [extension(sign*z,t,err,src,o["sweep"],h) if names else 0. for sign in (-1,1)]
    if top is not None:
        low = 0.
        high = max(0.,top["gap"])
    if low or high:
        shift = (high-low)/2
        o["center"] = o["center"]+np.asarray(o["axis"])*shift
        o["length"] = float(o["length"]+low+high)
        z -= shift
    h = o["length"]/2
    inside = abs(z)<=h+1e-8
    good = inside&(err<=.015)
    def grid(m):
        return np.histogram2d(np.clip(z[m],-h,h),t[m],(10,24),range=((-h,h),(0,o["sweep"])))[0].astype(int)
    hist = grid(good)
    seen = np.zeros_like(hist)
    stations = []
    for i in np.unique(src[good]):
        local = good&(src==i)
        if local.sum()>=4 and names:
            seen += grid(local)>=2
            stations.append(names[i])
    previous = o.get("shellCheck",{}) if top is not None else {}
    o["shellCheck"] = dict(grid=hist.tolist(),addedBottom=low+previous.get("addedBottom",0.),
                           addedTop=high+previous.get("addedTop",0.),within=int(good.sum()),near=int(inside.sum()),
                           cells=int((hist>=2).sum()),shared=int((seen>=2).sum()),stations=stations,
                           median=float(np.median(err[inside])) if inside.any() else None,
                           sharedGrid=(seen>=2).astype(int).tolist())
    # Small local preview, including returns outside the fitted surface.
    p = points[inside_local(o,points)]
    o["shellCheck"]["pointsMM"] = np.rint((p[::max(1,(len(p)+4999)//5000)]-o["center"])*1000).astype(int).tolist()


def inside_local(o,points):
    delta,_,z = coordinates(o,points)
    if o.get('orientation')=='horizontal':
        z = abs(z)
    return (abs(z)<=o["length"]/2+.20)&((abs(delta)<.10)|((delta<0)&(z>o["length"]/2-.10)))


def top_match(o,panel,points):
    """Require a disk-like footprint and both wall and lid returns at the same rim."""
    fp = panel.get("footprint",{})
    if fp.get("neighbours"):
        return
    if fp.get("axis")!=2 or not fp.get("broad") or o["sweep"]<1.6*np.pi:
        return
    axis,r = np.asarray(o["axis"]),o["radius"]
    if np.asarray(panel["basis"])[:,2]@axis<.99999:
        return
    diff = np.subtract(panel["center"],o["center"])
    height = float(diff@axis)
    gap = height-o["length"]/2
    if not -.015<=gap<=.15 or np.linalg.norm(diff-height*axis)>.09*r:
        return
    if not .83<=panel["area"]/(np.pi*r*r)<=1.15 or np.max(abs(np.asarray(panel["size"])[:2]/(2*r)-1))>.12:
        return
    delta,t,z = coordinates(o,points)
    flat = abs(z-height)<=.012
    if (flat&(delta<-.4*r)).sum()<30:
        return
    def sectors(mask):
        return np.histogram(t[mask],12,(0,2*np.pi))[0]
    # Reject a larger platform or a square face continuing outside the circle.
    rim = sectors(flat&(delta>=-.15*r)&(delta<-.025))
    beyond = sectors(flat&(delta>.04)&(delta<.25*r))
    side = sectors((abs(delta)<=.015)&(z>=height-.08)&(z<height-.015))
    common = (rim>=3)&(side>=3)
    if common.sum()<9 or beyond.sum()>.08*rim.sum():
        return
    # Ensure no empty height band separates the side from the observed rim.
    zside = z[(abs(delta)<=.015)&(z>height-.25)&(z<=height)]
    if np.max(np.diff(np.r_[height-.25,np.sort(zside),height]))>.025:
        return
    return dict(sectors=int(common.sum()),gap=gap,topPoints=int(rim.sum()),sidePoints=int(side.sum()))


def disk_geometry(o,panel,points):
    """Use a circular boundary only if the entire disk is sampled at 10 cm resolution."""
    from scipy.spatial import cKDTree
    if o["topCheck"]["sectors"]!=12:
        return
    r = float(o["radius"])
    basis = np.asarray(panel["basis"])
    mid = (o["center"]-panel["center"])@basis
    local = (points-panel["center"])@basis
    xy = local[abs(local[:,2])<=.012,:2]-mid[:2]
    xy = xy[np.linalg.norm(xy,axis=1)<=r+.005]
    step = min(.05,r/20)
    grid = np.arange(-r,r+step,step)
    x,y = np.meshgrid(grid,grid)
    q = np.c_[x.ravel(),y.ravel()]
    t = np.linspace(0,2*np.pi,192,endpoint=False)
    probes = np.vstack([q[np.linalg.norm(q,axis=1)<r],r*np.c_[np.cos(t),np.sin(t)]])
    worst = float(cKDTree(xy).query(probes)[0].max())
    if worst<=min(.10,.10*r):
        panel["disk"] = dict(radius=r,offset=mid[:2].tolist(),maxDistance=worst,
                             gridArea=panel["area"],segments=192)
        panel["area"] = np.pi*r*r


def contact(o,pipe,end,points,tree):
    """Test a near-radial approach to the measured arc. No process connection inferred."""
    r,R = pipe["radius"],o["radius"]
    if r>.25*R or pipe["length"]<.20:
        return
    outward = -end*np.asarray(pipe["axis"])
    tip = pipe["center"]-outward*pipe["length"]/2
    delta,t,z = coordinates(o,tip)
    if not -.02<=delta<=.09:
        return
    axis = np.asarray(o["axis"])
    radial = tip-o["center"]-z*axis
    normal = radial/(R+delta)
    if normal@outward<.995:
        return
    # Require the entire mouth to lie within the observed angular and axial range.
    if min(t,o["sweep"]-t)*R<1.2*r or abs(z)+1.2*r>o["length"]/2:
        return
    v = outward-axis*(outward@axis)
    b = v@radial
    gap = (b-np.sqrt(b*b-(v@v)*delta*(2*R+delta)))/(v@v)
    if not -.02<=gap<=.09:
        return
    centre = tip-gap*outward
    reach = max(.22,2.4*r)
    local = points[tree.query_ball_point(centre,reach)]
    d = local-centre
    h = d@outward
    rho = np.linalg.norm(d-np.outer(h,outward),axis=1)
    wall,t,z = coordinates(o,local)
    skin = (abs(rho-r)<=min(.009,.10*r))&(wall>.005)
    # Cover the original gap all the way to the lip, away from the wall returns.
    close = h[skin&(h>=.005)&(h<=.10)]
    if len(close)<12 or np.diff(np.r_[.005,np.sort(close),.10]).max()>.015:
        return
    side = np.cross(outward,axis)
    phase = np.arctan2(d@side,d@axis)
    # Three consecutive strips outside the wall, each with a visible arc of pipe.
    tube = np.histogram2d(h[skin],phase[skin],(3,8),range=((.025,.175),(-np.pi,np.pi)))[0]
    if (tube.sum(1)<6).any() or ((tube>0).sum(1)<3).any():
        return
    around = (abs(wall)<=.015)&(rho>1.25*r)&(rho<2*r)&(t<=o["sweep"])&(abs(z)<=o["length"]/2)
    rim = np.histogram(phase[around],8,(-np.pi,np.pi))[0]
    if (rim>=2).sum()<6:
        return
    return dict(end=end,gap=float(gap),extension=max(0.,float(gap)),pipePoints=int(tube.sum()),wallPoints=int(rim.sum()),
                sectors=int((rim>=2).sum()))


def pipe_contacts(objects,shells,points,tree):
    occupied = {(key,end) for o in objects if "pipeIds" in o for key,end in zip(o["pipeIds"],o["ends"])}
    for pipe in objects:
        if pipe["type"]!="pipe" or "pipeIds" in pipe:
            continue
        for end in (-1,1):
            if (pipe["id"],end) in occupied:
                continue
            hits = []
            for o in shells:
                evidence = contact(o,pipe,end,points,tree)
                if evidence:
                    hits.append((o,evidence))
            if len(hits)==1:
                o,evidence = hits[0]
                # Shift only this free end. Keep the opposite end and any existing port fixed.
                extra = evidence["extension"]
                pipe["center"] = pipe["center"]+np.asarray(pipe["axis"])*(end*extra/2)
                pipe["length"] += extra
                o.setdefault("contacts",[]).append(dict(id=pipe["id"],**evidence))
                pipe.setdefault("contacts",[]).append(dict(id=o["id"],**evidence))


def contact_preview(shells,objects,points,tree):
    """Include the measured pipe runs in the comparison view, within the preview budget."""
    from semantics import distance
    pipes = {p["id"]:p for p in objects if p["type"]=="pipe"}
    for o in shells:
        if not o.get("contacts"):
            continue
        check = o["shellCheck"]
        batches = [np.asarray(check["pointsMM"],dtype=int).reshape(-1,3)]
        for c in o["contacts"]:
            p = pipes[c["id"]]
            radius = np.hypot(p["length"]/2,p["radius"])+.02
            local = points[tree.query_ball_point(p["center"],radius)]
            skin = local[distance(local,p,None)<=.015]
            batches.append(np.rint((skin-o["center"])*1000).astype(int))
        count = 5000//len(batches)
        check["pointsMM"] = np.vstack([a[np.linspace(0,len(a)-1,min(count,len(a)),dtype=int)]
                                       for a in batches]).tolist()


def inspect(objects,points,stations=None,origin=None):
    shells = [o for o in objects if o["type"]=="shell"]
    if not shells:
        return
    for o in objects:
        for c in o.pop("contacts",[]):
            if o["type"]=="pipe":
                o["center"] = o["center"]-np.asarray(o["axis"])*(c["end"]*c["extension"]/2)
                o["length"] -= c["extension"]
    from scipy.spatial import cKDTree
    tree = None if stations else cKDTree(points)
    for horizontal in (False,True):
        group = [o for o in shells if (o.get("orientation")=="horizontal")==horizontal]
        _inspect(group,objects,points,stations,origin,horizontal,tree)
    if any(o["type"]=="pipe" for o in objects):
        if tree is None:
            tree = cKDTree(points)
        pipe_contacts(objects,shells,points,tree)
        contact_preview(shells,objects,points,tree)


def _inspect(shells,objects,points,stations,origin,horizontal,tree):
    if not shells:
        return
    names = []
    if stations:
        crop = horizontal_crops if horizontal else station_crops
        scans = dict(crop(stations,origin,shells))
        if scans:
            names = list(scans)
            points = np.vstack(list(scans.values()))
            sources = np.repeat(np.arange(len(names)),[len(p) for p in scans.values()])
    if not names:
        sources = np.zeros(len(points),dtype=int)
    if tree is None:
        from scipy.spatial import cKDTree
        tree = cKDTree(points)
    candidates = []
    for o in shells:
        ids = np.asarray(tree.query_ball_point(o["center"],np.hypot(o["radius"]+.4,o["length"]/2+2.1)),dtype=int)
        local = points[ids]
        check(o,local,sources[ids],names)
        if horizontal:
            continue
        for panel in objects:
            if panel["type"]!="slab":
                continue
            match = top_match(o,panel,local)
            if match:
                candidates.append((o,panel,match,ids))
    for o,panel,match,ids in candidates:
        if sum(a is o or b is panel for a,b,_,_ in candidates)!=1:
            continue
        check(o,points[ids],sources[ids],names,top=match)
        o["topCheck"] = dict(panelId=panel["id"],**match)
        panel["shellId"] = o["id"]
        disk_geometry(o,panel,points[ids])
