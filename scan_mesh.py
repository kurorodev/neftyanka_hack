"""An open reference mesh of the remaining returns, separate from BIM measurements."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def samples(points,pitch):
    # A single centroid per occupied voxel keeps density variations bounded.
    ijk = np.floor(points/pitch).astype(np.int64)
    ijk -= ijk.min(0)
    key = np.ravel_multi_index(ijk.T,ijk.max(0)+1)
    _,inv,counts = np.unique(key,return_inverse=True,return_counts=True)
    return np.column_stack([np.bincount(inv,weights=c)/counts for c in points.T])[counts>=2]


def triangles(xyz,pitch):
    """Project to the three grid planes, retaining multiple layers per pixel."""
    grid = np.floor(xyz/pitch).astype(np.int64)
    grid -= grid.min(0)
    layers = []
    for axis in range(3):
        uvw = [(axis+1)%3,(axis+2)%3,axis]
        size = grid.max(0)[uvw]+3
        key = np.ravel_multi_index(grid[:,uvw].T,size)
        order = np.argsort(key)
        table = key[order]
        # Neighbours must be at most one depth cell away. Never bridge empty pixels.
        def adjacent(step):
            at = np.searchsorted(table,key+step-1)
            best = np.full(len(at),np.inf)
            result = np.full(len(at),-1)
            for k in range(3):
                j = order[np.minimum(at+k,len(at)-1)]
                dz = abs(xyz[j,axis]-xyz[:,axis])
                take = (abs(key[j]-key-step)<=1)&(dz<best)&(dz<1.12*pitch)
                result[take] = j[take]
                best[take] = dz[take]
            return result
        a = np.arange(len(xyz))
        b = adjacent(size[2])
        c = adjacent(size[1]*size[2])
        d = adjacent((size[1]+1)*size[2])
        diagonal = (b<0)|(c<0)|((d>=0)&(abs(xyz[a,axis]-xyz[d,axis])<abs(xyz[b,axis]-xyz[c,axis])))
        for triple,mask in [((a,b,d),diagonal),((a,d,c),diagonal),
                            ((a,b,c),~diagonal),((b,d,c),~diagonal)]:
            face = np.column_stack(triple)[mask]
            face = face[(face>=0).all(1)]
            x,y,z = xyz[face].transpose(1,0,2)
            normal = abs(np.cross(y-x,z-x))
            good = (normal.argmax(1)==axis)&(normal[:,axis]>.12*pitch*pitch)
            for edge in (x-y,y-z,z-x):
                good &= (np.einsum("ij,ij->i",edge,edge)<(2.15*pitch)**2)
            layers.append(face[good])
    faces = np.vstack(layers)
    edges = coo_matrix((np.ones(len(faces)*2,bool),(faces[:,:2].ravel(),faces[:,1:].ravel())),
                       shape=(len(xyz),len(xyz)))
    _,labels = connected_components(edges,directed=False)
    return faces[np.bincount(labels)[labels[faces[:,0]]]>=18]


def reference(points,basis,objects):
    from semantics import assign
    from planar import is_panel
    from skin import pack_surface
    from scipy.spatial import cKDTree
    if len(points)<10000:
        return
    local = points@basis
    pitch = .065
    xyz = samples(local,pitch)
    if len(xyz)>200000:
        pitch *= np.sqrt(len(xyz)/200000)
        xyz = samples(local,pitch)
    if not 18<=len(xyz)<=300000:
        return
    world = xyz@basis.T
    confirmed = [o for o in objects if o["type"] not in ("slab","wall") or is_panel(o)]
    ids,_,_ = assign(world,confirmed,basis,tree=cKDTree(world))
    faces = triangles(xyz,pitch)
    # No coincident second skin over the parametric parts.
    faces = faces[(ids[faces]==0).sum(1)>=2]
    if len(faces)<60:
        return
    used,remap = np.unique(faces,return_inverse=True)
    result = pack_surface([(world[used],remap.reshape(-1,3))])
    result.update(pitch=round(float(pitch),5),reference=True)
    return result


def unpack(surface):
    import base64
    packed = np.frombuffer(base64.b64decode(surface["vertices"]),dtype="<u2").reshape(-1,4)
    vertices = packed[:,:3]*np.asarray(surface["scale"])+surface["origin"]
    faces = np.frombuffer(base64.b64decode(surface["indices"]),dtype="<u4").reshape(-1,3)
    if not len(faces) or faces.max()>=len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Invalid reference mesh")
    return vertices,faces
