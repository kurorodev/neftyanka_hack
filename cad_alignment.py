"""Candidate transforms only. Axes are upright, coordinates and gates in metres."""
import numpy as np
from scipy import fft
from scipy.spatial import cKDTree


def surface(parts, count):
    triangles = np.concatenate([p[f] for _,_,p,f in parts])/1000
    a,b,c = triangles.transpose(1,0,2)
    normals = np.cross(b-a,c-a)
    weight = np.linalg.norm(normals,axis=1)
    if not weight.sum():
        raise ValueError('Нет поверхностей для привязки.')
    rng = np.random.default_rng(42)
    idx = rng.choice(len(a),count,p=weight/weight.sum())
    u,v = rng.random((2,count,1))
    u = np.sqrt(u)
    return ((1-u)*a[idx]+u*(1-v)*b[idx]+u*v*c[idx]), normals[idx]/weight[idx,None]


def refine(tree, normals, source, start):
    shift = start.copy()
    for radius in (.35,.28,.22,.18,.16,.14,.12,.10):
        p = source+shift
        d,idx = tree.query(p,distance_upper_bound=radius,workers=2)
        keep = np.isfinite(d)
        if keep.sum()<100:
            return None
        ids = idx[keep]
        n = normals[ids]
        dist = np.einsum('ij,ij->i',tree.data[ids]-p[keep],n)
        w = 1/np.sqrt(1+(dist/(radius*.35))**2)
        delta,_,rank,_ = np.linalg.lstsq(n*w[:,None],dist*w,rcond=None)
        if rank<3 or np.linalg.norm(delta)>radius:
            return None
        shift += delta
    return shift


def candidates(parts, points, basis):
    scan = np.asarray(points,dtype=float)
    axes = np.asarray(basis,dtype=float)
    if (scan.ndim!=2 or scan.shape[1]!=3 or not 500<=len(scan)<=60000 or
            not np.isfinite(scan).all() or np.max(np.ptp(scan,axis=0))>100 or
            axes.shape!=(3,3) or not np.allclose(axes.T@axes,np.eye(3),atol=.001) or
            np.linalg.det(axes)<.99):
        raise ValueError('Нужны оси и 500–60 000 точек участка до 100 м.')
    xyz,normals = surface(parts,500000)
    center = (xyz.min(0)+xyz.max(0))/2
    tree = cKDTree(xyz)
    mid = (scan.min(0)+scan.max(0))/2
    side = 240
    cell = max(.15, (np.linalg.norm(np.ptp(scan,axis=0))+max(np.ptp(xyz,axis=0)))/(side-4))

    def occupancy(p):
        a = np.zeros((side,)*3,'f')
        a[tuple((np.rint(p/cell).astype(int)%side).T)] = 1
        return fft.rfftn(a,workers=2)

    base = occupancy(xyz-center)
    options = []
    for k in range(4):
        rot = axes @ np.linalg.matrix_power(np.array([[0,1,0],[-1,0,0],[0,0,1]]),k)
        local = (scan-mid)@rot
        scores = fft.irfftn(base*occupancy(local).conj(),workers=2)
        for _ in range(3):
            peak = np.unravel_index(scores.argmax(),scores.shape)
            scores[np.ix_(*[(i+np.arange(-4,5))%side for i in peak])] = 0
            start = center+((np.array(peak)+side//2)%side-side//2)*cell
            shift = refine(tree,normals,local[::3],start)
            if shift is None:
                continue
            # Score on points not used for translation refinement.
            check = local[1::3]+shift
            near = tree.query(check,distance_upper_bound=.1,workers=2)[0]
            options.append(dict(rotation=rot.tolist(),offset=(shift-mid@rot).tolist(),
                                coverage=round(np.isfinite(near).mean()*100,1)))
    if not options:
        raise ValueError('Недостаточно совпадений. Проверьте участок и оси.')
    return sorted(options,key=lambda row:-row['coverage'])[:3]
