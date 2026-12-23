import struct
import unittest

import ezdxf
import numpy as np
from PIL import Image, ImageDraw

from cad_import import shell_mesh
from drawing_frames import frames
from drawing_pdf import raster_lines


class DrawingImport(unittest.TestCase):
    def test_graphics_stack(self):
        def command(op, payload):
            return struct.pack('<II', 8+len(payload), op) + payload

        matrix = np.eye(4, dtype='<f8')
        matrix[0, 3] = 45
        push = command(29, matrix.tobytes())
        shell = command(9, struct.pack('<I9d5i', 3, 0,0,0, 1,0,0, 0,1,0, 4,3,0,1,2))
        points, faces, skipped = shell_mesh(bytes(8)+push+push+shell+command(31,b'')+shell)
        np.testing.assert_equal(points[:, 0], [90,91,90,45,46,45])
        np.testing.assert_equal(faces, [[0,1,2],[3,4,5]])
        self.assertEqual(skipped, 0)
        with self.assertRaises(ValueError):
            shell_mesh(bytes(8)+shell[:-1])

    def test_plan_levels(self):
        doc = ezdxf.new(units=4)
        doc.blocks.new('C')
        space = doc.modelspace()
        for x, label in [(0,'3,000'), (20000,'5.400')]:
            for y in range(0,6001,2000):
                space.add_blockref('C',(x,y),dxfattribs={'layer':'KOLONNA'})
                space.add_line((x-6000,y),(x+1000,y),dxfattribs={'layer':'axes'})
                space.add_line((x-4500,y),(x,y),dxfattribs={'layer':'balka'})
            space.add_text('План на отм. +'+label,dxfattribs={'insert':(x-2000,7200)})
        result = frames(doc)
        self.assertEqual(result['floors'],[3000,5400])
        self.assertEqual(len(result['elements']),16)
        self.assertEqual(result['elements'][8]['height'],2400)
        space.add_text('План на отм. +6.000',dxfattribs={'insert':(-1500,7200)})
        self.assertIsNone(frames(doc))

    def test_scan_strokes(self):
        image = Image.new('L',(160,160),255)
        draw = ImageDraw.Draw(image)
        draw.line((10,20,110,20),0,2)
        draw.line((45,10,45,140),0,2)
        draw.line((100,100,106,100),0)
        self.assertEqual(len(raster_lines(image)),2)
