"""Small survey fixtures for the same paths used by the local KU-2 project."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import laspy
import numpy as np

from plant_cloud import consolidate
from plant_mesh import write_glb
from plant_model import recover_samples, sample_blocks
from plant_project import data_root
from recap import Station


class TestPlant(unittest.TestCase):
    def test_registered_points_and_station_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"build"/"plant"
            self.assertEqual(root, data_root(root/"build/mac/X.app/Contents/Resources/app"))
            with ZipFile(root/"survey.rcp","w") as archive:
                archive.writestr("s.xml", "<Survey><Nodes>"+ "".join(
                    f'<VoxelTreeRunTime><NodeName Value="S{i}"/></VoxelTreeRunTime>'
                    for i in (101,102,103))+"</Nodes></Survey>")
            scans = {name:Station(name,root/"unused","",origin,(0.,0.,90.),51,51)
                     for name,origin in (("S101",(8100.,5100.,10.)),("S103",(8150.,5100.,10.)))}
            xyz = np.zeros((51,3))
            xyz[:,0] = np.arange(51)*.01
            with patch("plant_cloud.catalog",return_value=(scans,3)), patch(
                    "plant_cloud.station_blocks",return_value=[xyz[:13],xyz[13:]]):
                consolidate(root,dest)
            manifest = json.loads((dest/"source.json").read_text())
            self.assertEqual(manifest["missing"],["S102"])
            points = laspy.read(dest/"KU2.laz")
            np.testing.assert_array_equal(points.point_source_id,np.repeat([101,103],51))
            np.testing.assert_allclose(points.xyz[:51,1],5100+xyz[:,0],rtol=0,atol=.00005)
            recover_samples(dest,manifest,root)
            for name in scans:
                np.testing.assert_allclose(np.load(root/(name+".npy")),
                    np.load(dest/"samples"/(name+".npy")),atol=.00005)
            sample = sample_blocks(manifest,root,np.zeros(3),np.eye(3),10,1)
            np.testing.assert_array_equal(sample[:,0],[8100,8150])
            manifest["stations"]["S104"] = manifest["stations"].pop("S103")
            with self.assertRaisesRegex(ValueError,"номера станций"):
                recover_samples(dest,manifest,root)

    def test_mesh_index_offsets_and_validation(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/"test.glb"
            part = np.eye(3),np.array([[2,0,1]])
            self.assertEqual(write_glb(target,np.zeros(3),[part,part]),dict(vertices=6,triangles=2))
            raw = target.read_bytes()
            magic,version,size,length = struct.unpack_from("<4sIII",raw)
            self.assertEqual((magic,version,size),(b"glTF",2,len(raw)))
            meta = json.loads(raw[20:20+length])
            start = 28+length+meta["bufferViews"][1]["byteOffset"]
            self.assertEqual(struct.unpack_from("<6I",raw,start),(2,0,1,5,3,4))
            with self.assertRaises(ValueError):
                write_glb(target,np.zeros(3),[(np.eye(3),np.array([[1,2,3]]))])
            self.assertEqual(target.read_bytes(),raw)
