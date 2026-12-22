import io
import unittest

import ezdxf

from drawing_notes import interpret
from track2 import drawing


def parse(doc):
    buf = io.StringIO()
    doc.write(buf)
    return drawing(buf.getvalue().encode())


def example():
    plan = ezdxf.new(setup=True, units=4)
    m = plan.modelspace()
    m.add_line((0,0),(6000,0))
    m.add_text('Балка 200×300', height=100).set_placement((2100,140))
    m.add_line((0,1600),(6000,1600))
    m.add_mtext('Труба Ø219', dxfattribs={'char_height':100,'insert':(1800,1820)})
    for x in (0,6000):
        m.add_point((x,0))
        m.add_text('Колонна 260×300', height=100).set_placement((x,150))
    m.add_linear_dim(base=(0,-500), p1=(0,0), p2=(6000,0), text='5950').render()
    return plan


class Notes(unittest.TestCase):
    def test_explicit_units(self):
        self.assertEqual(interpret('Ф325 отм. −0,325'), {'diameter':325,'level':-325})
        self.assertEqual(interpret('Z=400 мм'), {'level':400})
        self.assertEqual(interpret('Z=400'), {})
        self.assertEqual(interpret('DN 150'), {})
        self.assertEqual(interpret('Ø32.5'), {})
        self.assertEqual(interpret('Труба Ø219×8 +3,200'), {'kind':'pipe','diameter':219,'level':3200})

    def test_arbitrary_layer(self):
        plan = parse(example())
        beam,pipe,c1,c2 = plan['elements']
        self.assertEqual(beam['kind'],'')
        self.assertEqual(beam['suggestions']['depth']['value'],300)
        self.assertEqual(pipe['suggestions']['diameter']['value'],219)
        for c in (c1,c2):
            self.assertEqual(c['suggestions']['kind']['value'],'column')
        self.assertIn('5950',[n.get('override') for n in plan['notes']])

    def test_ambiguity_and_conflict(self):
        doc = ezdxf.new(units=4)
        m = doc.modelspace()
        for y in (0,400):
            m.add_line((0,y),(2000,y),dxfattribs={'layer':'PIPE_219'})
        m.add_text('Ø325',height=100).set_placement((400,200))
        m.add_text('Ø426',height=100).set_placement((900,30))
        p = parse(doc)
        self.assertEqual(p['unresolved'],['Ø325'])
        self.assertEqual(p['elements'][0]['conflicts']['diameter'],[219,426])
        self.assertNotIn('suggestions',p['elements'][1])
