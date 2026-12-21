"""Generate a small synthetic industrial test scene, with no BIM objects in the output."""
from pathlib import Path
import numpy as np
import laspy


def workshop(seed=19):
    rng = np.random.default_rng(seed)
    parts = []

    def plane(start, size, density=310):
        n = int(np.prod([v for v in size if v])*density)
        parts.append(start + rng.random((n,3))*size)

    def column(x,y):
        for dx in [-.15,.15]:
            plane([x+dx,y-.11,0],[0,.22,5],1800)
        plane([x-.15,y,0],[.3,0,5],1800)

    def beam(y):
        for h in [5,5.32]:
            plane([-5.7,y-.11,h],[11.4,.22,0],1200)
        plane([-5.7,y,5],[11.4,0,.32],1200)

    def cylinder(x,y,z,r,h,n):
        t = rng.uniform(-np.pi,np.pi,n)
        parts.append(np.c_[x+r*np.cos(t), y+r*np.sin(t), z+h*rng.random(n)])

    plane([-6,-4,0],[12,8,0])
    plane([-6,-4,0],[12,0,5])
    plane([-6,-4,0],[0,8,5])
    for y in (-3.75,0.,3.75):
        column(-5.65,y)
        column(5.65,y)
        beam(y)
    # Cylindrical vessel with flat lid. Equipment function and lid are not labels.
    cylinder(-2.8,1.9,0.,1.35,3.55,22500)
    t = rng.uniform(-np.pi,np.pi,4200)
    r = 1.35*np.sqrt(rng.random(len(t)))
    parts.append(np.c_[-2.8+r*np.cos(t),1.9+r*np.sin(t),np.full(len(t),3.55)])
    # Three lines with 90-degree elbows and vertical drops.
    for i, y in enumerate([-2.7,-1.85,-1.0]):
        x, h, r, bend = 4.65-i*1.25, 4.1-.48*i, .17-.025*i, .55
        t = rng.uniform(-np.pi,np.pi,12500)
        parts.append(np.c_[rng.uniform(-5.98,x-bend,len(t)),y+r*np.cos(t),h+r*np.sin(t)])
        cylinder(x,y,0.,r,h-bend,4900)
        t = rng.uniform(-np.pi,np.pi,2400)
        a = rng.uniform(0,np.pi/2,len(t))
        radial = bend+r*np.cos(t)
        parts.append(np.c_[x-bend+radial*np.cos(a),y+r*np.sin(t),h-bend+radial*np.sin(a)])
    p = np.vstack(parts)
    rng.shuffle(p)
    return p+rng.normal(0,.0015,p.shape)


if __name__ == "__main__":
    xyz = workshop()
    header = laspy.LasHeader(point_format=0,version="1.2")
    header.scales = np.full(3,.0001)
    cloud = laspy.LasData(header)
    cloud.x,cloud.y,cloud.z = xyz.T
    cloud.write(Path(__file__).with_name("Sample-workshop.laz"))
    print(len(xyz), "synthetic XYZ points")
