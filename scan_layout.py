"""Parametric presentation layout. All generated members are design hypotheses."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from site_planes import cells,unique_votes
from planar import footprint_mask,rectangles


def flats(q):
    # Horizontal patches at 10 cm pitch, including treads too small for the floor detector.
    v = unique_votes(np.vstack([cells(q,.1,d,depth=.022) for d in (0.,.011)]),.018)
    u = v[:,:3].copy()
    u[:,2] /= .014
    tree = cKDTree(u)
    _,labels = connected_components(tree.sparse_distance_matrix(tree,1.58,output_type='coo_matrix'),directed=False)
    cuts = np.r_[0,np.cumsum(np.bincount(labels))]
    order = np.argsort(labels)
    for i in np.flatnonzero(np.diff(cuts)>=6):
        group = v[order[cuts[i]:cuts[i+1]]]
        lo = group[:,:2].min(0)*.1
        hi = (group[:,:2].max(0)+1)*.1
        yield [*((lo+hi)/2),np.median(group[:,2]),*(hi-lo),len(group)]


def flights(patches):
    """Fit regular horizontal tread sequences and bound them by nearby landings."""
    result = []
    for axis in (0,1):
        across = 1-axis
        treads = [p for p in patches if .39<=p[3+across]<=2.2 and .09<=p[3+axis]<=.46]
        treads.sort(key=lambda p:p[2])
        for sign in (-1,1):
            chains = []
            for p in treads:
                def match(prev):
                    return (.14<=p[2]-prev[2]<=.235 and abs(p[across]-prev[across])<.16 and
                            .12<=sign*(p[axis]-prev[axis])<=.36)
                chain = max((c for c in chains if match(c[-1])),key=len,default=None)
                if chain is None:
                    chains.append([p])
                else:
                    chain.append(p)
            for chain in chains:
                if not 4<=len(chain)<=24:
                    continue
                a = np.array(chain)
                rise = np.median(np.diff(a[:,2]))
                run = np.median(np.diff(a[:,axis]))*sign
                if (np.max(abs(np.diff(a[:,2])-rise))>.028 or
                    np.max(abs(np.diff(a[:,axis])*sign-run))>.085 or
                    np.ptp(a[:,across])>.19):
                    continue
                mid = np.median(a[:,across])
                width = np.median(a[:,across+3])
                if width<.54:
                    continue
                def end(k,side):
                    options = []
                    for patch in patches:
                        x,y,z,w,l,n = patch
                        if min(w,l)<.45 or n<20:
                            continue
                        delta = (z-a[k,2])*side
                        edge = (patch[axis]-a[k,axis])*sign*side-patch[axis+3]/2
                        if (.105<delta<.94 and -.25<edge<1.0 and
                            abs(patch[across]-mid)<patch[across+3]/2+.25):
                            options.append((abs(edge-delta*run/rise+.1)+.15*delta,z))
                    return min(options)[1] if options else a[k,2]+side*rise
                lo,hi = end(0,-1),end(-1,1)
                count = round((hi-lo)/rise)
                if not len(chain)<count<=len(chain)+7:
                    continue
                step = (hi-lo)/count
                slots = np.rint((a[:,2]-lo)/step)
                if np.any(np.diff(slots)!=1) or np.max(abs(a[:,2]-lo-slots*step))>.098:
                    continue
                start = np.median(a[:,axis]-sign*run*(slots-.5))
                result.append(dict(axis=axis,sign=sign,mid=mid,width=width,
                                   start=start,stop=start+sign*(count-1)*run,lo=lo,hi=hi,
                                   observed=len(chain),count=count,run=run))
    return sorted(result,key=lambda r:r["lo"])

def stair_stacks(runs):
    # Connect alternating flights only when the observed ends face a common landing.
    stacks = []
    for r in runs:
        for stack in stacks:
            prev = stack[-1]
            if (r["axis"]==prev["axis"] and r["sign"]==-prev["sign"] and
                -.1<r["lo"]-prev["hi"]<1.12 and
                .58<abs(r["mid"]-prev["mid"])<1.9 and abs(r["start"]-prev["stop"])<1.22 and
                abs(r["run"]-prev["run"])<.055):
                stack.append(r)
                break
        else:
            stacks.append([r])
    for stack in stacks:
        for a,b in zip(stack,stack[1:]):
            level = (a["hi"]+b["lo"])/2
            edge = (a["stop"]+b["start"])/2
            if b["lo"]-a["hi"]>.13:
                # The more complete run supplies the turning point for its neighbour.
                level,edge = (b["lo"],b["start"]) if b["count"]>a["count"] else (a["hi"],a["stop"])
            a["hi"] = b["lo"] = level
            a["stop"] = b["start"] = edge
        if len(stack)>=3:
            # Recover a partly occluded turn from repeated landings above and below it.
            rise = (stack[-1]["hi"]-stack[0]["lo"])/len(stack)
            for i,(a,b) in enumerate(zip(stack,stack[1:]),1):
                level = stack[0]["lo"]+i*rise
                if abs(a["hi"]-level)<.38:
                    a["hi"] = b["lo"] = level
                    opposite = stack[0] if a["sign"]==stack[0]["sign"] else stack[1]
                    if abs(opposite["stop"]-a["stop"])<.55:
                        a["stop"] = b["start"] = opposite["stop"]
        for r in stack:
            r["count"] = 1+round(abs(r["stop"]-r["start"])/r["run"])
        if all(.125<(r["hi"]-r["lo"])/r["count"]<.24 and r["count"]>r["observed"] for r in stack):
            yield stack


class Layout:
    """Boxes in the fitted building frame. Convert to local survey coordinates once."""
    def __init__(self,basis,objects):
        self.basis = basis
        self.parts = []
        self.towers = []
        self.pipes = [(np.asarray(o["center"])@basis,np.asarray(o["axis"])@basis,
                       o["length"],o["radius"]) for o in objects if o["type"]=="pipe"]

    def add(self,role,center,size,rotation=np.eye(3)):
        if min(size)<.001:
            return
        self.parts.append(dict(role=role,center=self.basis@center,size=np.asarray(size),
                               basis=self.basis@rotation))

    def bar(self,role,a,b,width,depth=None):
        d = np.subtract(b,a)
        length = np.linalg.norm(d)
        if length<.01:
            return
        z = d/length
        x = np.cross([0,0,1] if abs(z[2])<.98 else [0,1,0],z)
        x /= np.linalg.norm(x)
        self.add(role,np.add(a,b)/2,[width,depth or width,length],np.column_stack((x,np.cross(z,x),z)))

    def railing(self,a,b):
        a,b = np.array(a),np.array(b)
        for h in (.56,1.04):
            self.bar("rail",a+[0,0,h],b+[0,0,h],.041)
        for t in np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(a-b)/1.45))+1)):
            p = a+t*(b-a)
            self.bar("post",p,p+[0,0,1.04],.045)

    def staircase(self,stack):
        axis = stack[0]["axis"]
        def pt(x,y,z):
            return np.array([x,y,z] if axis else [y,x,z])
        low = min(r["mid"]-r["width"]/2 for r in stack)-.09
        high = max(r["mid"]+r["width"]/2 for r in stack)+.09
        l,r = min(min(f["start"],f["stop"]) for f in stack),max(max(f["start"],f["stop"]) for f in stack)
        landing = 1.55
        z0,z1 = stack[0]["lo"],stack[-1]["hi"]
        self.towers.append((pt(low,l-landing,z0),pt(high,r+landing,z1)))
        for x in (low,high):
            for y in (l-landing,r+landing):
                self.bar("support",pt(x,y,z0-.12),pt(x,y,z1),.115)
            for y in (l,r):
                self.bar("support",pt(x,y,z0-.12),pt(x,y,z1),.09)
        for i,f in enumerate(stack):
            a,b,z,h = f["start"],f["stop"],f["lo"],f["hi"]
            mid,w,n = f["mid"],f["width"],f["count"]
            step = (h-z)/n
            for j in range(n-1):
                y = a+(b-a)*(j+.5)/(n-1)
                self.add("tread",pt(mid,y,z+step*(j+1)-.022),pt(w,abs(b-a)/(n-1),.044))
            for x in (mid-w/2,mid+w/2):
                self.bar("stringer",pt(x,a,z-.018),pt(x,b,h-step-.018),.065,.16)
                self.railing(pt(x,a,z),pt(x,b,h))
            for side,edge,level in [(-f["sign"],a,z),(f["sign"],b,h)]:
                if edge==a and i:
                    continue
                far = (l-landing if side<0 else r+landing)
                self.add("landing",pt((low+high)/2,(edge+far)/2,level-.045),
                         pt(high-low,abs(far-edge),.09))
                for x in (low,high):
                    self.bar("girder",pt(x,edge,level-.14),pt(x,far,level-.14),.09,.18)
                    # Leave access to the adjacent deck at the turn.
                    if x==low or i==len(stack)-1 and edge==b:
                        self.railing(pt(x,edge,level),pt(x,far,level))
                self.railing(pt(low,far,level),pt(high,far,level))

    def pipe_supports(self,objects,outside):
        # Illustrative saddles set directly on deck solids. Do not put posts
        # through a stair void or start them in mid-air.
        plates = [(o["center"]@self.basis,o["size"]) for o in self.parts if o["role"]=="deck"]
        for pipe in objects:
            if pipe["type"]!="pipe" or pipe["id"] in outside:
                continue
            axis = np.array(pipe["axis"])@self.basis
            if abs(axis[2])>.01 or pipe["length"]<.60:
                continue
            center = np.array(pipe["center"])@self.basis
            r = pipe["radius"]
            for t in ((-.32,.32) if pipe["length"]>1.3 else (0.,)):
                p = center+t*pipe["length"]*axis
                foot = [c[2]+s[2]/2 for c,s in plates if c[2]<p[2]-r and
                        (abs(p[:2]-c[:2])<=s[:2]/2).all()]
                if not foot or not .13<p[2]-r-max(foot)<4.2:
                    continue
                z = max(foot)
                top = p-[0,0,r+.04]
                self.bar("stand",np.r_[p[:2],z],top,.075)
                normal = np.cross(axis,[0.,0.,1.])*(r+.07)
                self.bar("shoe",top-normal,top+normal,.12,.08)
                self.add("base",np.r_[p[:2],z+.02],[.2,.2,.04])

    def plate(self,lo,hi,z):
        # Split the slab around stairs and measured pipe penetrations.
        shape = np.ceil((hi-lo)/.125).astype(int)
        pitch = (hi-lo)/shape
        xy = lo+(np.indices(shape).transpose(1,2,0)+.5)*pitch
        mask = np.ones(shape,bool)
        for a,b in self.towers:
            if a[2]-.16<=z<=b[2]+.16:
                mask &= ~((xy>a[:2])&(xy<b[:2])).all(2)
        for center,axis,length,radius in self.pipes:
            if abs(axis[2])<.95:
                continue
            t = (z-center[2])/axis[2]
            if abs(t)<=length/2+.1:
                mask &= np.linalg.norm(xy-(center+t*axis)[:2],axis=2)>radius+.09
        for a,b,c,d in rectangles(mask):
            u,v = lo+pitch*[a,b],lo+pitch*[c,d]
            self.add("deck",np.r_[(u+v)/2,z-.055],np.r_[v-u,.11])

    def platform(self,lo,hi,z):
        self.plate(lo,hi,z)
        for axis in (0,1):
            def point(x,y,h):
                return np.array([y,x,h] if axis else [x,y,h])
            start,stop = lo[axis],hi[axis]
            for side in (lo[1-axis],hi[1-axis]):
                spans = [(start,stop)]
                for a,b in self.towers:
                    if not (a[2]-.25<=z<=b[2]+.25 and a[1-axis]-.3<side<b[1-axis]+.3):
                        continue
                    spans = [(x,y) for m,n in spans for x,y in
                             ((m,min(n,a[axis])),(max(m,b[axis]),n)) if y-x>.20]
                for x,y in spans:
                    self.railing(point(x,side,z),point(y,side,z))
                    self.bar("girder",point(x,side,z-.21),point(y,side,z-.21),.155,.24)
                    self.bar("curb",point(x,side,z+.055),point(y,side,z+.055),.028,.11)

def decks(objects,basis):
    # Collect coplanar grid patches, then treat close parallel skins of the
    # same large platform as one conceptual level.
    groups = []
    for o in sorted((p for p in objects if p.get("method")=="level-grid"),
                    key=lambda p:p["center"][2]):
        center = np.array(o["center"])@basis
        fp = o["footprint"]
        xy = (np.argwhere(footprint_mask(fp))+.5-np.array(fp["shape"])/2)*.2
        xy = xy@(np.array(o["basis"])[:,:2].T@basis[:,:2])+center[:2]
        lo,hi = xy.min(0),xy.max(0)
        for group in groups:
            if abs(center[2]-group["z"])>.27:
                continue
            if (np.maximum(lo,group["lo"])-np.minimum(hi,group["hi"])>.8).any():
                continue
            group["cells"].append(xy)
            group["lo"] = np.minimum(group["lo"],lo)
            group["hi"] = np.maximum(group["hi"],hi)
            group["z"] = max(group["z"],center[2])
            group["ids"].append(o["id"])
            break
        else:
            groups.append(dict(z=center[2],lo=lo,hi=hi,cells=[xy],ids=[o["id"]]))
    result = []
    for g in groups:
        points = np.vstack(g["cells"])
        lo,hi = np.percentile(points,[1,99],axis=0)+[[-.1],[.1]]
        area = np.prod(hi-lo)
        if min(hi-lo)<1.5 or max(hi-lo)>28 or len(points)<130 or len(points)*.04<area*.18:
            continue
        result.append((lo,hi,g["z"],g["ids"]))
    return result


def build_layout(points,basis,objects,draft=()):
    basis = np.asarray(basis)
    levels = decks(objects,basis)
    steel = [o for o in objects if o["type"]=="column"]
    if len(levels)<2 or len(steel)<2:
        return
    model = Layout(basis,objects)
    q = points@basis
    stacks = list(stair_stacks(flights(list(flats(q)))))
    if not stacks and len(steel)<4:
        return
    for stack in stacks:
        model.staircase(stack)
    # Group vertically overlapping plan rectangles. Use one perimeter frame per stack.
    bays = []
    for lo,hi,z,ids in sorted(levels,key=lambda t:-np.prod(t[1]-t[0])):
        for bay in bays:
            intersect = np.maximum(0,np.minimum(bay["hi"],hi)-np.maximum(bay["lo"],lo))
            if np.prod(intersect)<.4*np.prod(hi-lo):
                continue
            bay["lo"] = np.minimum(bay["lo"],lo)
            bay["hi"] = np.maximum(bay["hi"],hi)
            bay["levels"].append(z)
            break
        else:
            bays.append(dict(lo=lo,hi=hi,levels=[z]))
    cols = [(np.array(o["center"])@basis,o["length"]) for o in steel+list(draft) if o["type"]=="column"]
    beams = [(np.array(o["center"])@basis,o) for o in objects if o["type"]=="beam"]
    for bay in bays:
        lo,hi = bay["lo"],bay["hi"]
        zs = sorted(bay["levels"])
        existing = [(c,l) for c,l in cols if ((c[:2]>lo-.4)&(c[:2]<hi+.4)).all()]
        # Snap the perimeter to nearby measured supports.
        for c,_ in existing:
            for k in range(2):
                if abs(lo[k]-c[k])<.52: lo[k]=c[k]
                if abs(hi[k]-c[k])<.52: hi[k]=c[k]
        for a,b in model.towers:
            # A stair enclosure at one edge anchors the limits of the upper deck.
            if np.all(np.minimum(hi,b[:2])-np.maximum(lo,a[:2])>.5):
                for k in range(2):
                    if abs(lo[k]-a[k])<.36: lo[k]=a[k]
                    if abs(hi[k]-b[k])<.36: hi[k]=b[k]
        for z in zs:
            u,v = lo.copy(),hi.copy()
            for a,b in model.towers:
                if z>zs[0] and np.all(np.minimum(v,b[:2])-np.maximum(u,a[:2])>.5):
                    for k in range(2):
                        if abs(v[k]-b[k])<.04 and b[k]-a[k]>.5*(v[k]-u[k]):
                            u[k]=a[k]
            model.platform(u,v,z)
            if z==zs[0]:
                bay["levels"] = zs
        if len(zs)<2 and not existing:
            continue
        lo,hi = u,v
        top = zs[-1]
        # At a higher observed beam, outline the framing without adding a roof.
        upper = [c[2] for c,o in beams if ((c[:2]>=lo-.1)&(c[:2]<=hi+.1)).all() and
                 1.8<c[2]-top<5.5 and o["length"]>2.5]
        if upper and existing:
            top = min(upper)
            for x in (lo[0],hi[0]):
                model.bar("girder",[x,lo[1],top],[x,hi[1],top],.19,.28)
            for y in (lo[1],hi[1]):
                if not any(abs(c[1]-y)<.12 and abs(c[2]-top)<.15 for c,_ in beams):
                    model.bar("girder",[lo[0],y,top],[hi[0],y,top],.19,.28)
            for t in (.33,.67):
                y = lo[1]+t*(hi[1]-lo[1])
                model.bar("joist",[lo[0],y,top],[hi[0],y,top],.11,.16)
        # Add only those perimeter columns missing at the inferred bay corners.
        for x in (lo[0],hi[0]):
            for y in (lo[1],hi[1]):
                if any(np.linalg.norm(c[:2]-[x,y])<.4 for c,_ in existing):
                    continue
                if any(a[0]-.2<x<b[0]+.2 and a[1]-.2<y<b[1]+.2 for a,b in model.towers):
                    continue
                model.bar("support",[x,y,zs[0]-.28],[x,y,top],.21)
                model.add("base",[x,y,zs[0]-.30],[.38,.38,.07])
        for z0,z1 in zip(zs,zs[1:]+([top] if upper and existing else [])):
            if z1-z0<2.1: continue
            # Bracing is indicative. Only use the short side opposite the stair opening.
            x = hi[0]
            if any(a[0]-.2<x<b[0]+.2 for a,b in model.towers):
                continue
            for y0,y1 in ((lo[1],hi[1]),(hi[1],lo[1])):
                model.bar("brace",[x,y0,z0+.05],[x,y1,z1-.23],.078,.10)
        # Repeated high column tips can define a transverse header.
        tips = sorted([(c[2]+l/2,c[:2]) for c,l in existing if c[2]+l/2>top+1.],
                      key=lambda pair:-pair[0])
        if tips:
            end,xy = tips[0]
            for z,other in tips[1:]:
                v = abs(xy-other)
                if abs(z-end)<.3 and min(v)<.15 and 2.<max(v)<10.:
                    model.bar("girder",np.r_[xy,end-.13],np.r_[other,z-.13],.19,.26)
                    break
    if not model.parts:
        return
    # Keep isolated fragments outside the extents of the assembly in a separate layer.
    # Preserve complete routes, including any parts beyond the cropped floor plan.
    linked = {k for o in objects for k in o.get("pipeIds",[])}
    ceiling = max([max(bay["levels"]) for bay in bays]+[c[2]+l/2 for c,l in cols])
    outside = []
    for o in objects:
        if o["type"]!="pipe" or o["id"] in linked or o.get("pipeIds"):
            continue
        c = np.array(o["center"])@basis
        if not any(((c[:2]>=bay["lo"]-.25)&(c[:2]<=bay["hi"]+.25)).all() and
                   min(bay["levels"])-.5<=c[2]<=ceiling+.25 for bay in bays):
            outside.append(o["id"])
    model.pipe_supports(objects,set(outside))
    return dict(inferred=True,method="presentation-layout",parts=model.parts,outside=outside,
                stairs=[r for stack in stacks for r in stack],bays=bays,
                sourceIds=[key for *_,ids in levels for key in ids])
