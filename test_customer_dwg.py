import io
import json
import struct
import unittest
from zipfile import ZipFile

import numpy as np

from dwg_geometry import shells, section
from track2 import model, bundle


def command(op, body=b""):
    return struct.pack("<II", 8+len(body), op)+body


def ring(radius, z):
    a = np.arange(21)*2*np.pi/21
    return np.column_stack((radius*np.cos(a),radius*np.sin(a),np.full(len(a),z)))


class CustomerGeometry(unittest.TestCase):
    def test_nested_graphics(self):
        parent = np.eye(4)
        parent[1,3] = 200
        child = np.eye(4)
        child[0,3] = 30
        pts = np.eye(3)
        face = struct.pack("<I",3)+pts.astype("<f8").tobytes()+struct.pack("<5I",4,3,0,1,2)
        data = bytes(8)+command(29,parent.astype("<f8").tobytes())+command(29,child.astype("<f8").tobytes())
        data += command(9,face)+command(31)+command(9,face)+command(31)
        first,second = list(shells(data))
        np.testing.assert_allclose(first[0],pts+[30,200,0])
        np.testing.assert_allclose(second[0],pts+[0,200,0])
        np.testing.assert_array_equal(second[1],[[0,1,2]])

    def test_reject_bad_command_or_index(self):
        with self.assertRaises(ValueError):
            list(shells(bytes(16)))
        face = struct.pack("<I",3)+bytes(72)+struct.pack("<5I",4,3,0,1,3)
        with self.assertRaises(ValueError):
            list(shells(bytes(8)+command(9,face)))

    def test_pipe_reject_taper_and_partial(self):
        layer = "3D.Трубопровод-1"
        a,b = ring(28.5,0),ring(28.5,700)
        pipe = section(np.vstack([a,b]),np.eye(4),layer)
        self.assertEqual((pipe["diameter"],pipe["height"],pipe["b"]),(57,700,None))
        for end in (ring(40,700),b[:12],b+[5,0,0]):
            self.assertIsNone(section(np.vstack([a,end]),np.eye(4),layer))

    def test_section_thickness_survives_export(self):
        layer = "Сортамент металлопроката"
        pts = np.array([(s*x,t*y,z) for x,y in [(300,500),(300,460),(15,460)]
                        for s in (-1,1) for t in (-1,1) for z in (0,4000)])
        axis = section(pts,np.eye(4),layer)
        self.assertEqual((axis["web"],axis["flange"]),(30,40))
        self.assertIsNone(section(pts[:8],np.eye(4),layer))
        plan = dict(scale=1,elements=[dict(axis,source="DWG #A")])
        with ZipFile(io.BytesIO(bundle(plan))) as z:
            obj = json.loads(z.read("design.json"))["objects"][0]
            self.assertAlmostEqual(obj["size"][1]+obj["flange"],1)
            self.assertAlmostEqual(obj["web"],.03)
        plan["elements"][0]["flange"] = 501
        with self.assertRaises(ValueError):
            model(plan)
