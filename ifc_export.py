"""Parametric IFC4 export for ScanBIM objects, in metres."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import uuid

import ifcopenshell as ifc
import ifcopenshell.geom
import ifcopenshell.util.placement
import ifcopenshell.validate
import numpy as np
from planar import is_panel, triangles
from model_colors import color_for


def ifc_class(o):
    return "IfcBuildingElementProxy" if is_panel(o) else CLASSES[o["type"]]


CLASSES = {"shell": "IfcBuildingElementProxy", "bend": "IfcPipeFitting", "pipe": "IfcPipeSegment", "column": "IfcColumn", "beam": "IfcBeam"}


def vector(v):
    a = np.asarray(v, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f"Invalid coordinate {v}")
    return a


def positive(v):
    value = float(v)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid dimension {v}")
    return value


def axes(o):
    if is_panel(o):
        basis = np.asarray(o["basis"])
        if (basis.shape != (3,3) or not np.allclose(basis.T @ basis,np.eye(3),atol=1e-6)
                or np.linalg.det(basis) < 0):
            raise ValueError("Invalid plane basis")
        k = o["footprint"]["axis"]
        return basis[:,k], basis[:,(k+1)%3]
    if o["type"] == "bend":
        x, y = vector(o["startDir"]), vector(o["endDir"])
        if not np.allclose([x@x, y@y, x@y], [1., 1., 0.], atol=1e-7):
            raise ValueError("Invalid bend axes")
        return -y, x
    z = vector(o["axis"])
    if not np.isclose(np.linalg.norm(z), 1.):
        raise ValueError("Axis must be a unit vector")
    if o["type"] == "shell":
        x = vector(o["startDir"])
        if not np.allclose([x@x, x@z], [1., 0.], atol=1e-7):
            raise ValueError("Invalid arc direction")
    elif o["type"] == "pipe":
        x = np.cross(z, [1, 0, 0] if abs(z[0]) < .9 else [0, 1, 0])
        x /= np.linalg.norm(x)
    else:
        basis = np.asarray(o["basis"], dtype=float)
        if (basis.shape != (3, 3) or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-6)
                or np.linalg.det(basis) < 0 or not np.allclose(basis[:, 2], z)):
            raise ValueError("Invalid I-section orientation")
        x = basis[:, 0]
    return z, x


def cad_geometry(obj, start, axis, ref):
    if obj["type"] not in ("pipe", "beam", "column", "bend"):
        raise ValueError("Unsupported catalog object")
    cad = obj["cad"]
    vertices = np.asarray(cad["vertices"], dtype=float)
    faces = np.asarray(cad["faces"], dtype=int)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Invalid catalog mesh")
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    if np.any(np.unique(edges, axis=0, return_counts=True)[1] != 2):
        raise ValueError("Catalog mesh must be closed")
    basis = np.column_stack((ref, np.cross(axis, ref), axis))
    return (vertices - start) @ basis, faces


def build(scene, objects):
    f = ifc.file(schema="IFC4")
    make = f.create_entity
    name = str(scene["name"])
    origin = vector(scene["origin"])
    ns = uuid.uuid5(uuid.NAMESPACE_URL, "ScanBIM/" + name + "/" + str(origin.tolist()))

    def guid(key):
        return ifc.guid.compress(uuid.uuid5(ns, key).hex)

    def direction(v):
        return make("IfcDirection", vector(v).tolist())

    def position(p, z=(0, 0, 1), x=(1, 0, 0)):
        return make("IfcAxis2Placement3D", make("IfcCartesianPoint", vector(p).tolist()),
                    direction(z), direction(x))

    zero = position([0, 0, 0])
    context = make("IfcGeometricRepresentationContext", ContextType="Model", CoordinateSpaceDimension=3,
                   Precision=1e-6, WorldCoordinateSystem=zero)
    units = make("IfcUnitAssignment", [make("IfcSIUnit", UnitType="LENGTHUNIT", Name="METRE"),
                                       make("IfcSIUnit", UnitType="AREAUNIT", Name="SQUARE_METRE"),
                                       make("IfcSIUnit", UnitType="PLANEANGLEUNIT", Name="RADIAN")])
    project = make("IfcProject", GlobalId=guid("project"), Name="ScanBIM / " + name,
                   RepresentationContexts=[context], UnitsInContext=units)
    site = make("IfcSite", GlobalId=guid("site"), Name=name, CompositionType="ELEMENT",
                ObjectPlacement=make("IfcLocalPlacement", None, position(origin)))
    building = make("IfcBuilding", GlobalId=guid("building"), Name="Scan extent",
                    CompositionType="ELEMENT", ObjectPlacement=make("IfcLocalPlacement", site.ObjectPlacement, zero))
    for parent, child in ((project, site), (site, building)):
        make("IfcRelAggregates", GlobalId=guid("parent/"+child.GlobalId),
             RelatingObject=parent, RelatedObjects=[child])
    products = []
    styles = {}

    def apply_style(item, obj):
        rgb = color_for(obj)
        if rgb not in styles:
            colour = make("IfcColourRgb", Red=rgb[0], Green=rgb[1], Blue=rgb[2])
            shading = make("IfcSurfaceStyleShading", SurfaceColour=colour)
            styles[rgb] = make("IfcSurfaceStyle", Name="CAD display", Side="BOTH", Styles=[shading])
        make("IfcStyledItem", Item=item, Styles=[styles[rgb]])

    for o in objects:
        ident, kind = str(o["id"]), o["type"]
        length = None if is_panel(o) else positive(o["length"])
        axis, ref = axes(o)
        start = vector(o["bendOrigin"]) if kind == "bend" else vector(o["center"]) - axis * (length or 0.)/2
        place = make("IfcLocalPlacement", building.ObjectPlacement, position(start, axis, ref))
        props = []
        def prop(key, cls, value):
            props.append(make("IfcPropertySingleValue", Name=key, NominalValue=make(cls, value)))
        prop("Status", "IfcLabel", "Unverified scan candidate")
        prop("Method", "IfcLabel", o["method"])
        if length is not None:
            prop("Length", "IfcLengthMeasure", length)
        prop("SupportPoints", "IfcInteger", int(o["support"]))
        prop("FitResidual", "IfcLengthMeasure", float(o["residual"]))
        if "ownerBlock" in o:
            prop("OwnerBlock", "IfcLabel", o["ownerBlock"])
            prop("SampleHits", "IfcInteger", int(o["sampleHits"]))
            if o.get("blocks"):
                prop("ObservationBlocks", "IfcText", ", ".join(o["blocks"]))
            if o.get("stationsSeen"):
                prop("SourceStations", "IfcText", ", ".join(o["stationsSeen"]))
        if "station" in o:
            prop("Station", "IfcLabel", o["station"])
        if "columnGroup" in o:
            prop("ColumnGroup", "IfcLabel", o["columnGroup"])
        if o.get("method") == "steel-gap":
            prop("BoundingMemberIDs", "IfcText", ", ".join(map(str,o["templateIds"])))
            prop("MeasuredIntervals", "IfcInteger", int(o["strips"]))
            prop("SectionEvidence", "IfcText", "Partial reach in a gap. Width from adjacent members. Continuity unknown.")
            if o.get("contextStation"):
                prop("AdditionalStation", "IfcLabel", o["contextStation"])
        if o.get("method") == "repeated-flange":
            prop("WebObservedSpanRatio", "IfcRatioMeasure", float(o["webSpan"]))
            if o.get("peerIds"):
                prop("SimilarMemberIDs", "IfcText", ", ".join(map(str,o["peerIds"])))
            prop("SectionEvidence", "IfcText", "Measured flanges and partial web. Separate aligned reaches. Continuity unknown.")
        if "endCheck" in o:
            first, last = o["endCheck"]["added"]
            prop("OriginalLength", "IfcLengthMeasure", float(o["endCheck"]["original"]["length"]))
            prop("MeasuredExtensionStart", "IfcLengthMeasure", float(first))
            prop("MeasuredExtensionEnd", "IfcLengthMeasure", float(last))
        if o.get("beamContacts"):
            prop("PossibleBeamContacts", "IfcText", ", ".join(str(c["id"]) for c in o["beamContacts"]
                                                              if any(m["id"] == c["id"] for m in objects)))
        if o.get("method") == "scan-link":
            prop("MaxAxialSampleSpacing", "IfcLengthMeasure", float(o["maxSpacing"]))
            prop("AxisOffset", "IfcLengthMeasure", float(o["axisOffset"]))
            if "pipeCheck" in o:
                audit = o["pipeCheck"]
                prop("ConfirmingScans", "IfcText", ", ".join(audit["witnesses"]))
                prop("MinSectorsOfSixteen", "IfcInteger", min(audit["sectors"]))
                prop("OverviewSupport", "IfcInteger", audit["overviewSupport"])
        if "steelCheck" in o:
            audit = o["steelCheck"]
            prop("HeldOutStations", "IfcText", ", ".join(audit["stations"]))
            prop("HeldOutSupport", "IfcInteger", audit["points"])
            prop("HeldOutJointSlicesOfEight", "IfcInteger", audit["common"])
            prop("HeldOutPassed", "IfcBoolean", audit["passed"])
            if audit["median"] is not None:
                prop("HeldOutMedian", "IfcLengthMeasure", audit["median"])
        if "scanCheck" in o:
            check = o["scanCheck"]
            prop("SupportedFraction", "IfcRatioMeasure", check["supported"] / check["bins"])
            prop("LongestUnsupportedRun", "IfcLengthMeasure", float(check["longestGap"]))
            prop("SliceCount", "IfcInteger", int(check["bins"]))
        reps = []
        if "cad" in o:
            cad = o["cad"]
            coords, faces = cad_geometry(o, start, axis, ref)
            mesh = make("IfcTriangulatedFaceSet", make("IfcCartesianPointList3D", coords.tolist()),
                        None, True, (faces+1).tolist())
            reps.append(make("IfcShapeRepresentation", context, "Body", "Tessellation", [mesh]))
            prop("CatalogID", "IfcIdentifier", cad["id"])
            prop("CatalogPartName", "IfcText", cad["name"])
            prop("CatalogSource", "IfcText", cad["source"])
            prop("CatalogSourceSHA256", "IfcIdentifier", cad["sourceHash"])
            if cad.get("guid"):
                prop("CatalogSourceGlobalId", "IfcIdentifier", cad["guid"])
            prop("CatalogSurfaceMedian", "IfcLengthMeasure", float(cad["median"]))
            prop("CatalogSurfaceP90", "IfcLengthMeasure", float(cad["p90"]))
            prop("CatalogSurfaceCoverage", "IfcRatioMeasure", float(cad["coverage"]))
            prop("CatalogAxialScale", "IfcReal", float(cad["axialScale"]))
            dimensions = cad["dimensions"]
            prop("CatalogSourceDimensions", "IfcText", json.dumps(dimensions, ensure_ascii=False))
            if "radius" in dimensions:
                prop("CatalogOuterDiameter", "IfcLengthMeasure", 2*positive(dimensions["radius"]))
            if "wallThickness" in dimensions:
                prop("CatalogWallThickness", "IfcLengthMeasure", positive(dimensions["wallThickness"]))
            if "bendRadius" in dimensions:
                prop("CatalogBendRadius", "IfcLengthMeasure", positive(dimensions["bendRadius"]))
            if "width" in dimensions:
                prop("CatalogProfileWidth", "IfcLengthMeasure", positive(dimensions["width"]))
                prop("CatalogProfileDepth", "IfcLengthMeasure", positive(dimensions["depth"]))
            if cad.get("properties"):
                prop("CatalogSourceProperties", "IfcText", json.dumps(cad["properties"], ensure_ascii=False))
            if kind in ("pipe", "bend"):
                prop("ScannedDiameter", "IfcLengthMeasure", 2*positive(o["radius"]))
            if kind == "bend":
                prop("BendRadius", "IfcLengthMeasure", positive(o["bendRadius"]))
            if kind in ("beam", "column"):
                prop("FlangeSpacing", "IfcLengthMeasure", positive(o["size"][1]))
                prop("FlangeWidth", "IfcLengthMeasure", positive(o["size"][0]))
            prop("GeometryNote", "IfcText", "Catalog geometry matched to measured points. Unobserved details and attributes require confirmation.")
        elif is_panel(o):
            coords, faces = triangles(o)
            mesh = make("IfcTriangulatedFaceSet", make("IfcCartesianPointList3D", coords.tolist()),
                        None, False, (faces+1).tolist())
            reps.append(make("IfcShapeRepresentation", context, "Body", "Tessellation", [mesh]))
            fp = o["footprint"]
            prop("ObservedArea", "IfcAreaMeasure", positive(o["area"]))
            prop("GridCoverage", "IfcRatioMeasure", float(fp["occupied"]/np.prod(fp["shape"])))
            if o.get("method") in ("wall-grid","level-grid"):
                audit = o["levelCheck"]
                prop("CellsFromMultipleScans", "IfcInteger", int(o["sharedCells"]))
                prop("HeldOutCells", "IfcInteger", int(audit["checkedCells"]))
                prop("HeldOutSupport", "IfcInteger", int(audit["within"]))
                prop("HeldOutMedian", "IfcLengthMeasure", float(audit["median"]))
                z = float(origin[2]+o["center"][2])
                if kind=="wall":
                    prop("ObservedBottom", "IfcLengthMeasure", z-float(o["size"][2])/2)
                    prop("ObservedTop", "IfcLengthMeasure", z+float(o["size"][2])/2)
                else:
                    prop("ObservedElevation", "IfcLengthMeasure", z)
                if "denseCheck" in o:
                    dense = o["denseCheck"]
                    prop("DenseAddedCells", "IfcInteger", int(dense["added"]))
                    prop("DenseAddedArea", "IfcAreaMeasure", float(dense["area"]))
                    prop("DenseSupport", "IfcInteger", int(dense["support"]))
                    prop("DenseStations", "IfcText", ", ".join(dense["stations"]))
                if fp["neighbours"]:
                    prop("AdjacentSurfaceIDs", "IfcText", ", ".join(str(n["id"]) for n in fp["neighbours"]))
            elif o.get("method")=="joint-plane":
                prop("NearbyPipeIDs", "IfcText", ", ".join(map(str,o["nearPipes"])))
                prop("CellsFromMultipleScans", "IfcInteger", int(o["sharedCells"]))
            else:
                prop("AdjacentSurfaceIDs", "IfcText", ", ".join(str(n["id"]) for n in fp["neighbours"]))
            prop("GeometryNote", "IfcText", "Open observed surface. Thickness, function and cause of gaps unknown.")
        elif kind == "shell":
            radius, sweep = positive(o["radius"]), positive(o["sweep"])
            if sweep >= 2*np.pi:
                raise ValueError("Expected an open arc")
            # Analytic reference: a circular arc extruded along local Z, without end caps.
            t = np.linspace(0., sweep, 3)
            arc = radius*np.column_stack([np.cos(t), np.sin(t)])
            curve = make("IfcIndexedPolyCurve", make("IfcCartesianPointList2D", arc.tolist()),
                         [make("IfcArcIndex", [1, 2, 3])], False)
            profile = make("IfcArbitraryOpenProfileDef", "CURVE", None, curve)
            surface = make("IfcSurfaceOfLinearExtrusion", profile, zero, direction([0, 0, 1]), length)
            reps.append(make("IfcShapeRepresentation", context, "Reference", "Surface3D", [surface]))
            # Readers may not triangulate the analytic surface. Keep a portable, open Body.
            count = max(8, int(np.ceil(sweep / (2*np.arccos(1-.0005/radius)))))
            t = np.linspace(0., sweep, count+1)
            xy = radius*np.column_stack([np.cos(t),np.sin(t)])
            coords = [[float(x),float(y),h] for x,y in xy for h in (0.,length)]
            faces = [f for k in range(1,2*count,2) for f in ([k,k+2,k+1],[k+1,k+2,k+3])]
            mesh = make("IfcTriangulatedFaceSet", make("IfcCartesianPointList3D", coords), None, False, faces)
            reps.insert(0, make("IfcShapeRepresentation", context, "Body", "Tessellation", [mesh]))
            prop("ScannedDiameter", "IfcLengthMeasure", 2*radius)
            prop("ObservedArc", "IfcPlaneAngleMeasure", sweep)
            prop("HalfRadiusDifference", "IfcLengthMeasure", float(o["halfRadiusDelta"]))
            prop("HalfCentreDifference", "IfcLengthMeasure", float(o["halfCenterDelta"]))
            prop("FunctionConfirmed", "IfcBoolean", False)
            prop("GeometryNote", "IfcText", "Open vertical cylindrical patch. Ends, wall thickness and function unknown.")
        elif kind == "bend":
            radius, turn = positive(o["radius"]), positive(o["bendRadius"])
            if turn <= radius or not np.isclose(turn*np.pi/2, length):
                raise ValueError("Inconsistent elbow dimensions")
            centre = make("IfcAxis2Placement2D", make("IfcCartesianPoint", [turn, 0.]))
            profile = make("IfcCircleProfileDef", ProfileType="AREA", Position=centre, Radius=radius)
            pivot = make("IfcAxis1Placement", zero.Location, direction([0, 1, 0]))
            solid = make("IfcRevolvedAreaSolid", profile, zero, pivot, np.pi/2)
            prop("ScannedDiameter", "IfcLengthMeasure", 2*radius)
            prop("BendRadius", "IfcLengthMeasure", turn)
            prop("MidArcPoints", "IfcInteger", int(o["arcSupport"]))
            prop("AxisOffset", "IfcLengthMeasure", float(o["axisOffset"]))
            prop("GeometryNote", "IfcText", "90 degree bend inferred from scan. Outer envelope only.")
        elif kind == "pipe":
            radius = positive(o["radius"])
            profile = make("IfcCircleProfileDef", ProfileType="AREA", Radius=radius)
            prop("ScannedDiameter", "IfcLengthMeasure", 2*radius)
            prop("GeometryNote", "IfcText", "Outer envelope only. Wall thickness and nominal size unknown.")
        else:
            width, spacing, size_length = map(positive, o["size"])
            if o.get("profile") != "I" or not np.isclose(size_length, length):
                raise ValueError("Expected I-section matching its stated length")
            # See viewer.html iSection(): the observed planes pass through
            # the middle of the symbolic flanges.
            t = .010
            if min(width, spacing) <= t:
                raise ValueError("Profile smaller than symbolic thickness")
            profile = make("IfcIShapeProfileDef", ProfileType="AREA", ProfileName="I - indicative",
                           OverallWidth=width, OverallDepth=spacing+t, WebThickness=t, FlangeThickness=t)
            prop("FlangeSpacing", "IfcLengthMeasure", spacing)
            prop("FlangeWidth", "IfcLengthMeasure", width)
            prop("WidthFromTemplate", "IfcBoolean", o["method"] in ("trace","steel-gap"))
            prop("ThicknessAssumed", "IfcBoolean", True)
            prop("GeometryNote", "IfcText", "Web and flange thickness 10 mm for display only. Section unverified.")
        if "cad" not in o and kind not in ("bend", "shell") and not is_panel(o):
            solid = make("IfcExtrudedAreaSolid", profile, zero, direction([0, 0, 1]), length)
        if not reps:
            reps.append(make("IfcShapeRepresentation", context, "Body", "SweptSolid", [solid]))
        for representation in reps:
            if representation.RepresentationIdentifier == "Body":
                for item in representation.Items:
                    apply_style(item, o)
        shape = make("IfcProductDefinitionShape", Representations=reps)
        element = make(ifc_class(o), GlobalId=guid(kind+"/"+ident), Name=kind+" #"+ident,
                       Tag=ident, ObjectPlacement=place, Representation=shape,
                       PredefinedType="BEND" if kind == "bend" else "NOTDEFINED")
        if is_panel(o):
            element.ObjectType = ("Vertical" if kind == "wall" else "Horizontal")+" surface - unverified"
        elif kind == "shell":
            element.ObjectType = "Vertical cylindrical surface - unverified"
        products.append(element)
        pset = make("IfcPropertySet", GlobalId=guid("properties/"+ident), Name="ScanBIM_Evidence", HasProperties=props)
        make("IfcRelDefinesByProperties", GlobalId=guid("defines/"+ident), RelatedObjects=[element],
             RelatingPropertyDefinition=pset)
    make("IfcRelContainedInSpatialStructure", GlobalId=guid("contents"),
         RelatedElements=products, RelatingStructure=building)
    index = {o["id"]: (o, e) for o, e in zip(objects, products)}
    for pair in scene.get("tiling",{}).get("wallPairs",[]):
        a,b = pair["ids"]
        key = f"wall-pair/{a}/{b}"
        group = make("IfcGroup", GlobalId=guid(key), Name=f"Wall patches #{a} and #{b}",
                     Description=f"Shared grid edge {pair['shared']:.2f} m, plane offset {pair['offset']*1000:.1f} mm. Geometric evidence only.")
        make("IfcRelAssignsToGroup", GlobalId=guid(key+"/members"),
             RelatedObjects=[index[a][1],index[b][1]], RelatingGroup=group)
    nested = {}
    taken = set()

    def port(element, label, pt, normal, ref):
        key = element.Tag + "/" + label
        placement = make("IfcLocalPlacement", element.ObjectPlacement, position(pt, normal, ref))
        p = make("IfcDistributionPort", GlobalId=guid("port/"+key), Name=key,
                 ObjectPlacement=placement, FlowDirection="NOTDEFINED", PredefinedType="PIPE")
        nested.setdefault(element, []).append(p)
        return p

    for bend in objects:
        straight_link = bend.get("method") == "scan-link"
        if bend["type"] != "bend" and not straight_link:
            continue
        fitting = index[bend["id"]][1]
        if straight_link:
            if bend["type"] != "pipe" or len(bend["pipeIds"]) != 2 or len(set(bend["pipeIds"])) != 2:
                raise ValueError("Invalid straight connection")
        else:
            radius = bend["bendRadius"]
        for side, (pid, sign) in enumerate(zip(bend["pipeIds"], bend["ends"], strict=True)):
            if pid not in index:  # Hidden segments may be absent from a JSON selection.
                continue
            pipe, segment = index[pid]
            if pipe["type"] != "pipe" or sign not in (-1, 1) or (pid, sign) in taken:
                raise ValueError("Invalid or already connected pipe end")
            taken.add((pid, sign))
            height = pipe["length"] if sign == 1 else 0.
            p = port(segment, str(sign), [0, 0, height], [0, 0, sign], [1, 0, 0])
            if straight_link:
                normal = -1 if side == 0 else 1
                q = port(fitting, str(normal), [0, 0, side*bend["length"]], [0, 0, normal], [1, 0, 0])
            else:
                q = (port(fitting, "0", [radius, 0, 0], [0, 0, 1], [1, 0, 0]) if side == 0 else
                     port(fitting, "1", [0, 0, -radius], [-1, 0, 0], [0, 1, 0]))
            make("IfcRelConnectsPorts", GlobalId=guid("joint/"+q.Name), RelatingPort=p, RelatedPort=q)
    for element, ports in nested.items():
        make("IfcRelNests", GlobalId=guid("ports/"+element.Tag), RelatingObject=element, RelatedObjects=ports)
    return f


def verify(path, scene, objects):
    f = ifc.open(str(path))
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(f, logger)
    if logger.statements:
        raise ValueError(logger.statements[:2])
    elements = f.by_type("IfcElement")
    index = {x.Tag: x for x in elements}
    if len(index) != len(objects) or len(elements) != len(objects):
        raise ValueError("Object count mismatch")
    settings = ifcopenshell.geom.settings()
    for o in objects:
        element = index[str(o["id"])]
        if element.is_a() != ifc_class(o):
            raise ValueError(element.Name)
        matrix = ifcopenshell.util.placement.get_local_placement(element.ObjectPlacement)
        z, x = axes(o)
        np.testing.assert_allclose(matrix[:3, 2], z, atol=1e-7)
        np.testing.assert_allclose(matrix[:3, 0], x, atol=1e-7)
        local = vector(o["bendOrigin"]) if o["type"] == "bend" else vector(o["center"]) - z*o.get("length",0.)/2
        np.testing.assert_allclose(matrix[:3, 3], vector(scene["origin"]) + local, atol=1e-6, rtol=0)
        shape = ifcopenshell.geom.create_shape(settings, element)
        vertices = np.asarray(shape.geometry.verts).reshape(-1, 3)
        if not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError("No valid geometry for "+element.Name)
        if "cad" in o:
            coords, faces = cad_geometry(o, local, z, x)
            mesh = element.Representation.Representations[0].Items[0]
            if not mesh.is_a("IfcTriangulatedFaceSet") or mesh.Closed is not True:
                raise ValueError("Expected a closed catalog mesh")
            np.testing.assert_allclose(mesh.Coordinates.CoordList, coords, atol=1e-8, rtol=0)
            np.testing.assert_array_equal(mesh.CoordIndex, faces+1)
            continue
        if is_panel(o):
            mesh = element.Representation.Representations[0].Items[0]
            if not mesh.is_a("IfcTriangulatedFaceSet") or mesh.Closed is not False:
                raise ValueError("Expected an open plane")
            np.testing.assert_allclose(vertices[:,2],0.,atol=1e-6)
            faces = np.asarray(shape.geometry.faces).reshape(-1,3)
            a,b,c = vertices[faces].transpose(1,0,2)
            area = np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()/2
            np.testing.assert_allclose(area,o["area"],atol=1e-6)
            continue
        if o["type"] == "bend":
            vx, vy, vz = vertices.T
            np.testing.assert_allclose(np.hypot(np.hypot(vx, vz)-o["bendRadius"], vy),
                                       o["radius"], atol=1e-5)
            if vx.min() < -1e-6 or vz.max() > 1e-6 or element.PredefinedType != "BEND":
                raise ValueError("Invalid fitting sweep")
            np.testing.assert_allclose([vx.min(), vz.max()], [0., 0.], atol=1e-6)
            continue
        np.testing.assert_allclose([vertices[:, 2].min(), vertices[:, 2].max()], [0., o["length"]], atol=1e-6)
        if o["type"] == "shell":
            body, reference = element.Representation.Representations
            if body.Items[0].Closed or not reference.Items[0].is_a("IfcSurfaceOfLinearExtrusion"):
                raise ValueError("Expected open shell with reference surface")
            surface = reference.Items[0]
            np.testing.assert_allclose(surface.Depth, o["length"], atol=1e-7)
            arc = np.asarray(surface.SweptCurve.Curve.Points.CoordList)
            t = np.linspace(0., o["sweep"], 3)
            np.testing.assert_allclose(arc, o["radius"]*np.column_stack([np.cos(t),np.sin(t)]), atol=1e-7)
            np.testing.assert_allclose(np.linalg.norm(vertices[:, :2], axis=1), o["radius"], atol=1e-6)
            theta = np.arctan2(vertices[:,1], vertices[:,0])
            theta[theta < -1e-8] += 2*np.pi
            np.testing.assert_allclose([theta.min(), theta.max()], [0., o["sweep"]], atol=1e-6)
        elif o["type"] == "pipe":
            np.testing.assert_allclose(np.linalg.norm(vertices[:, :2], axis=1), o["radius"], atol=1e-6)
        else:
            np.testing.assert_allclose(np.ptp(vertices[:, :2], axis=0), np.array(o["size"][:2])+[0., .01], atol=1e-6)
    expected = {(str(pid), str(o["id"])) for o in objects if o["type"] == "bend" or o.get("method") == "scan-link"
                for pid in o["pipeIds"] if str(pid) in index}
    for joint in f.by_type("IfcRelConnectsPorts"):
        left, right = joint.RelatingPort, joint.RelatedPort
        expected.remove((left.Nests[0].RelatingObject.Tag, right.Nests[0].RelatingObject.Tag))
        a, b = [ifcopenshell.util.placement.get_local_placement(port.ObjectPlacement) for port in (left, right)]
        if np.linalg.norm(a[:3, 3]-b[:3, 3]) > .01 or a[:3, 2] @ b[:3, 2] > -.999:
            raise ValueError("Misaligned pipe connection")
    if expected:
        raise ValueError("Missing connections")
    return Counter(e.is_a() for e in elements)


def export(scene, path):
    if scene.get("units") != "m":
        raise ValueError("Expected metres")
    objects = [o for o in scene["objects"] if o["type"] in CLASSES or is_panel(o)]
    if not objects or len({str(o["id"]) for o in objects}) != len(objects):
        raise ValueError("Expected exportable objects with unique IDs")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp)/"model.ifc"
        build(scene, objects).write(str(target))
        counts = verify(target, scene, objects)
        target.replace(path)
    print(path, dict(counts), "IFC4 verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(json.loads(args.scene.read_text(encoding="utf-8")), args.output)
