import importlib.util
import re
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("ifcopenshell"), "IFC dependencies not installed")
class CADExportTests(unittest.TestCase):
    def test_viewer_colours(self):
        from ifc_export import LAYOUT_RGB, OBJECT_RGB
        viewer = Path(__file__).with_name("workspace.ui").read_text(encoding="utf-8")
        for palette, mapping in (("layoutPalette", LAYOUT_RGB), ("colors", OBJECT_RGB)):
            block = viewer.split("const " + palette + "={", 1)[1].split("}", 1)[0]
            colours = {k: tuple(map(float, v.split(",")))
                       for k, v in re.findall(r"(\w+):\[([\d., ]+)\]", block)}
            if palette == "layoutPalette":
                self.assertEqual(mapping, colours)
            else:
                for key in ("beam", "column", "pipe", "bend", "shell", "wall", "slab"):
                    self.assertEqual(mapping[key], colours[key])

    def test_local_copy_and_styles(self):
        import ifcopenshell
        from ifc_export import export, LAYOUT_RGB
        parts = [dict(role=role, center=[i, 0, 0], size=[.3, .5, .1],
                      basis=[[1,0,0],[0,1,0],[0,0,1]])
                 for i, role in enumerate(LAYOUT_RGB)]
        scene = dict(name="Test", units="m", origin=[8475.,5087.,27.], objects=[],
                     layout=dict(parts=parts, outside=[], sourceIds=[42]))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "test.layout.ifc"
            export(scene, target, layout=True)
            ids = []
            for path, origin in [(target, scene["origin"]), (target.with_suffix(".local.ifc"), [0.]*3)]:
                f = ifcopenshell.open(str(path))
                placement = f.by_type("IfcSite")[0].ObjectPlacement
                self.assertEqual(list(placement.RelativePlacement.Location.Coordinates), origin)
                elements = f.by_type("IfcElement")
                ids.append({e.Tag: e.GlobalId for e in elements})
                self.assertEqual(len(elements), len(parts))
                for e in elements:
                    item = e.Representation.Representations[0].Items[0]
                    style = item.StyledByItem[0].Styles[0]
                    self.assertEqual(style.Name, parts[int(e.Tag[1:])-1]["role"])
                    colour = style.Styles[0].SurfaceColour
                    self.assertEqual((colour.Red, colour.Green, colour.Blue), LAYOUT_RGB[style.Name])
            self.assertEqual(*ids)
