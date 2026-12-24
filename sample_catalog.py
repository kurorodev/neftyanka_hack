"""Build independent nominal IFC templates for the synthetic workshop."""
from pathlib import Path
import math
from ifc_export import build

SOURCE = Path(__file__).with_name("Sample-catalog.ifc")


def create(path=SOURCE):
    objects, names, thicknesses = [], {}, {}

    def add(kind, name, **fields):
        ident = len(objects)+1
        objects.append(dict(id=ident, type=kind, method="demo-template", support=0, residual=0.,
                            center=[ident*3., 0., 0.], **fields))
        names[ident] = name
        return ident

    for radius, wall in ((.17, .008), (.145, .007), (.12, .006)):
        diameter = round(radius*2000)
        ident = add("pipe", f"Демо труба Ø{diameter}×{round(wall*1000)} мм",
                    radius=radius, length=1., axis=[0.,0.,1.])
        thicknesses[ident] = wall
        ident = add("bend", f"Демо отвод Ø{diameter} R550 мм",
                    radius=radius, bendRadius=.55, length=.55*math.pi/2,
                    bendOrigin=[len(objects)*3.+3.,0.,0.], startDir=[1.,0.,0.],
                    endDir=[0.,1.,0.], pipeIds=[], ends=[], arcSupport=0, axisOffset=0.)
        thicknesses[ident] = wall
    for kind, spacing in (("beam", .32), ("column", .30)):
        add(kind, f"Демо двутавр 220×{round((spacing+.008)*1000)} мм",
            profile="I", size=[.22, spacing, 1.], length=1., axis=[0.,0.,1.],
            basis=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])

    model = build(dict(name="Synthetic workshop CAD templates", origin=[0.,0.,0.]), objects)
    for element in model.by_type("IfcElement"):
        ident = int(element.Tag)
        element.Name = names[ident]
        element.Description = "Synthetic demonstration component for the test workshop only."
        solid = element.Representation.Representations[0].Items[0]
        profile = solid.SweptArea
        if ident in thicknesses:
            solid.SweptArea = model.create_entity("IfcCircleHollowProfileDef", ProfileType="AREA",
                                                   Position=profile.Position, Radius=profile.Radius,
                                                   WallThickness=thicknesses[ident])
        else:
            profile.OverallDepth = objects[ident-1]["size"][1]+.008
            profile.WebThickness = .008
            profile.FlangeThickness = .008
        # Nominal template geometry, without scan evidence.
        for rel in list(element.IsDefinedBy):
            pset = rel.RelatingPropertyDefinition
            model.remove(rel)
            model.remove(pset)
    model.write(str(path))


if __name__ == "__main__":
    create()
