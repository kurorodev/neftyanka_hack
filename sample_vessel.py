"""Generate an unlabelled demonstration scan of a horizontal shell and radial pipe."""
from pathlib import Path

import numpy as np


def points(seed=31, gap=0., yaw=.47):
    rng = np.random.default_rng(seed)
    t = rng.uniform(-1.3,1.3,24000)
    x = rng.uniform(-3.,3.,len(t))
    # A missing circle in the visible wall at the pipe mouth.
    shell = np.c_[x,1.2*np.cos(t),1.2*np.sin(t)]
    shell = shell[np.hypot(shell[:,0],shell[:,2])>.14]
    a = rng.uniform(0,2*np.pi,7200)
    pipe = np.c_[.14*np.cos(a),rng.uniform(1.2+gap,4.2,len(a)),.14*np.sin(a)]
    p = np.vstack([shell,pipe])
    p += rng.normal(0,.001,p.shape)
    c,s = np.cos(yaw),np.sin(yaw)
    return p@np.array([[c,s,0],[-s,c,0],[0,0,1]])+[10.,20.,2.]


if __name__=="__main__":
    import laspy
    scan = laspy.create(point_format=0,file_version="1.2")
    scan.header.scales = np.full(3,.001)
    scan.x,scan.y,scan.z = points().T
    scan.write(Path(__file__).with_name("Sample-vessel.laz"))
