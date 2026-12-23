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


LAYOUT_CLASSES = {"deck":"IfcSlab","landing":"IfcSlab","tread":"IfcPlate","base":"IfcPlate",
                  "support":"IfcColumn","girder":"IfcBeam","joist":"IfcBeam"}


def ifc_class(o):
    if o["type"]=="layout":
        return LAYOUT_CLASSES.get(o["role"],"IfcMember")
    if o["type"]=="reference":
        return "IfcBuildingElementProxy"
    return "IfcBuildingElementProxy" if is_panel(o) else CLASSES[o["type"]]


CLASSES = {"shell": "IfcBuildingElementProxy", "bend": "IfcPipeFitting", "pipe": "IfcPipeSegment", "column": "IfcColumn", "beam": "IfcBeam"}


CLASSES.update(deck="IfcSlab", landing="IfcSlab", tread="IfcPlate", rail="IfcRailing",
               brace="IfcMember", post="IfcMember", stringer="IfcMember",
               base="IfcPlate", saddle="IfcMember")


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
    if o["type"]=="reference":
        return np.array([0.,0.,1.]),np.array([1.,0.,0.])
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


# Match the base colours in workspace.ui (lighting is viewer-specific).
LAYOUT_RGB = {
    "deck": (.68,.76,.82), "landing": (.71,.78,.85), "tread": (.85,.89,.92),
    "rail": (1.,.73,.19), "post": (1.,.63,.1), "curb": (.97,.56,.11),
    "girder": (.34,.57,.76), "joist": (.51,.72,.87), "stringer": (.34,.54,.73),
    "stand": (.51,.64,.76), "shoe": (.74,.81,.86), "support": (.42,.65,.85),
    "brace": (.62,.76,.87), "base": (.55,.61,.66),
}
OBJECT_RGB = {
    "pipe": (.92,.94,.96), "bend": (.84,.87,.91), "beam": (.62,.75,.86),
    "column": (.54,.67,.78), "shell": (.65,.72,.79), "draft": (.54,.67,.78),
    "wall": (.43,.57,.65), "slab": (.51,.59,.66), "reference": (.61,.71,.79),
}


def appearance(o):
    if o.get("method") == "scan-addition":
        return "scan-addition", (.99, .66, .16)
    if "drawingScanCheck" in o:
        check = o["drawingScanCheck"]
        key = "applied" if check["accepted"] else check["state"]
        return key, {"applied": (.14,.59,.93), "within-tolerance": (.10,.65,.52),
                     "outside-tolerance": (.87,.29,.21), "insufficient": (.53,.57,.62),
                     "design-only": (.41,.48,.56)}[key]
    if o["type"] == "layout":
        return o["role"], LAYOUT_RGB[o["role"]]
    key = "draft" if o.get("method") == "frame-inference" else o["type"]
    return key, OBJECT_RGB.get(key, (.78,.82,.87))


def body_items(representations):
    for rep in representations:
        if rep.RepresentationIdentifier == "Body":
            yield from rep.Items


def build(scene, objects):
    f = ifc.file(schema="IFC4")
    make = f.create_entity
    styles = {}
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
    prefix = "CONCEPT - NOT AS BUILT / " if scene.get("layoutOnly") else "ScanBIM / "
    project = make("IfcProject", GlobalId=guid("project"), Name=prefix + name,
                   RepresentationContexts=[context], UnitsInContext=units)
    site = make("IfcSite", GlobalId=guid("site"), Name=name, CompositionType="ELEMENT",
                ObjectPlacement=make("IfcLocalPlacement", None, position(origin)))
    building = make("IfcBuilding", GlobalId=guid("building"), Name="Scan extent",
                    CompositionType="ELEMENT", ObjectPlacement=make("IfcLocalPlacement", site.ObjectPlacement, zero))
    for parent, child in ((project, site), (site, building)):
        make("IfcRelAggregates", GlobalId=guid("parent/"+child.GlobalId),
             RelatingObject=parent, RelatedObjects=[child])
    products = []
    for o in objects:
        ident, kind = str(o["id"]), o["type"]
        length = None if is_panel(o) or kind=="reference" else positive(o["length"])
        axis, ref = axes(o)
        start = vector(o["bendOrigin"]) if kind == "bend" else vector(o["center"]) - axis * (length or 0.)/2
        place = make("IfcLocalPlacement", building.ObjectPlacement, position(start, axis, ref))
        props = []
        def prop(key, cls, value):
            props.append(make("IfcPropertySingleValue", Name=key, NominalValue=make(cls, value)))
        design = o.get("method") == "drawing"
        prop("Status", "IfcLabel", "Added from scan - verify on site" if o["method"] == "scan-addition" else
             "Reviewed transverse shift" if "shiftMM" in o else
             "Design model - verify dimensions" if design else "Inferred - verify on site" if o.get("inferred") else
             "Reference mesh only" if kind=="reference" else "Unverified scan candidate")
        prop("Method", "IfcLabel", o["method"])
        if length is not None:
            prop("Length", "IfcLengthMeasure", length)
        if design:
            prop("DrawingLayer", "IfcLabel", o["layer"])
            prop("ParameterSource", "IfcText", o["source"])
            if "drawingScanCheck" in o:
                check = o["drawingScanCheck"]
                prop("ScanSource", "IfcText", scene["scanSource"])
                prop("ScanStatus", "IfcLabel", check["state"])
                prop("ShiftApplied", "IfcBoolean", check["accepted"])
                prop("Tolerance", "IfcLengthMeasure", check["toleranceMM"]/1000)
                if check.get("valid"):
                    prop("SupportPoints", "IfcInteger", check["count"])
                    prop("FitResidual", "IfcLengthMeasure", check["residual"]/1000)
                    prop("AxisDeviation", "IfcLengthMeasure", check["mm"]/1000)
                    for key, value in zip("XYZ", check["shift"]):
                        prop("MeasuredShift"+key, "IfcLengthMeasure", value/1000)
        elif o.get("inferred"):
            prop("Inferred", "IfcBoolean", True)
            prop("AnchorIDs", "IfcText", ", ".join(map(str,o["templateIds"])))
            prop("InferenceRule", "IfcLabel", o["reason"])
        elif kind!="reference":
            prop("SupportPoints", "IfcInteger", int(o["support"]))
            prop("FitResidual", "IfcLengthMeasure", float(o["residual"]))
        if o["method"] == "scan-addition":
            prop("ScanSource", "IfcText", o["scanSource"])
            prop("ScanStatus", "IfcLabel", "scan-only")
        if "tileCheck" in o:
            prop("HeldOutSupport", "IfcInteger", o["tileCheck"]["points"])
            prop("HeldOutMedian", "IfcLengthMeasure", o["tileCheck"]["median"])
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
        if kind=="reference":
            from scan_mesh import unpack
            coords,faces = unpack(o["surface"])
            mesh = make("IfcTriangulatedFaceSet", make("IfcCartesianPointList3D",coords.tolist()),
                        None,False,(faces+1).tolist())
            reps.append(make("IfcShapeRepresentation",context,"Body","Tessellation",[mesh]))
            prop("GeometryNote","IfcText","Open mesh of scan returns. Not a classified BIM element.")
        elif is_panel(o):
            coords, faces = triangles(o)
            mesh = make("IfcTriangulatedFaceSet", make("IfcCartesianPointList3D", coords.tolist()),
                        None, False, (faces+1).tolist())
            reps.append(make("IfcShapeRepresentation", context, "Body", "Tessellation", [mesh]))
            fp = o["footprint"]
            prop("ObservedArea", "IfcAreaMeasure", positive(o["area"]))
            prop("GridCoverage", "IfcRatioMeasure", float(fp["occupied"]/np.prod(fp["shape"])))
            if o.get("method")=="survey-grid":
                prop("HeldOutCells", "IfcInteger", int(o["tileCheck"]["checkedCells"]))
                prop("MeasuredRelief", "IfcBoolean", True)
                prop("FunctionConfirmed", "IfcBoolean", False)
            elif o.get("method") in ("wall-grid","level-grid"):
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
        elif kind == "layout":
            w,h,_ = map(positive,o["size"])
            profile = make("IfcRectangleProfileDef",ProfileType="AREA",XDim=w,YDim=h)
            prop("LayoutRole","IfcLabel",o["role"])
            prop("GeometryNote","IfcText","Illustrative only. Dimensions, location and function are assumptions.")
        elif kind == "pipe":
            radius = positive(o["radius"])
            profile = make("IfcCircleProfileDef", ProfileType="AREA", Radius=radius)
            prop("DesignDiameter" if design else "ScannedDiameter", "IfcLengthMeasure", 2*radius)
            prop("GeometryNote", "IfcText", "Outer envelope only. Wall thickness and nominal size unknown.")
        elif design and o.get("profile") == "box":
            width, depth, _ = map(positive, o["size"])
            profile = make("IfcRectangleProfileDef", ProfileType="AREA", XDim=width, YDim=depth)
            prop("DrawingRole", "IfcLabel", kind)
        else:
            width, spacing, size_length = map(positive, o["size"])
            if o.get("profile") != "I" or not np.isclose(size_length, length):
                raise ValueError("Expected I-section matching its stated length")
            # See workspace.ui iSection(): the observed planes pass through
            # the middle of the symbolic flanges.
            t = positive(o.get("flange", .010))
            web = positive(o.get("web", .010))
            measured = "flange" in o and "web" in o
            if width <= web or spacing <= t:
                raise ValueError("Profile smaller than symbolic thickness")
            profile = make("IfcIShapeProfileDef", ProfileType="AREA", ProfileName="DWG I" if measured else "I - indicative",
                           OverallWidth=width, OverallDepth=spacing+t, WebThickness=web, FlangeThickness=t)
            prop("FlangeSpacing", "IfcLengthMeasure", spacing)
            prop("FlangeWidth", "IfcLengthMeasure", width)
            prop("WidthFromTemplate", "IfcBoolean", o["method"] in ("trace","steel-gap","frame-inference"))
            prop("ThicknessAssumed", "IfcBoolean", not measured)
            prop("GeometryNote", "IfcText", "DWG section dimensions. Verify against scan." if measured else "Web and flange thickness 10 mm for display only. Section unverified.")
        if kind not in ("bend", "shell", "reference") and not is_panel(o):
            solid = make("IfcExtrudedAreaSolid", profile, zero, direction([0, 0, 1]), length)
        if not reps:
            reps.append(make("IfcShapeRepresentation", context, "Body", "SweptSolid", [solid]))
        key, rgb = appearance(o)
        if key not in styles:
            colour = make("IfcColourRgb", key, *rgb)
            shading = make("IfcSurfaceStyleRendering", SurfaceColour=colour,
                           Transparency=0., DiffuseColour=colour, ReflectanceMethod="NOTDEFINED")
            styles[key] = make("IfcSurfaceStyle", key, "BOTH", [shading])
        for item in body_items(reps):
            make("IfcStyledItem", item, [styles[key]], key)
        shape = make("IfcProductDefinitionShape", Representations=reps)
        element = make(ifc_class(o), GlobalId=guid(kind+"/"+ident), Name=kind+" #"+ident,
                       Tag=ident, ObjectPlacement=place, Representation=shape,
                       PredefinedType="BEND" if kind == "bend" else "NOTDEFINED")
        if kind=="layout":
            element.ObjectType = "Concept only - "+o["role"]
        elif o.get("inferred"):
            element.ObjectType = "Inferred frame - verify on site"
        elif kind=="reference":
            element.ObjectType = "Unclassified survey mesh"
        elif is_panel(o):
            element.ObjectType = ("Vertical" if kind == "wall" else "Horizontal")+" surface - unverified"
        elif kind == "shell":
            element.ObjectType = "Vertical cylindrical surface - unverified"
        products.append(element)
        pset = make("IfcPropertySet", GlobalId=guid("properties/"+ident), Name="DrawingParameters" if design else "ScanBIM_Evidence", HasProperties=props)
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
        for item in body_items(element.Representation.Representations):
            colour = item.StyledByItem[0].Styles[0].Styles[0].SurfaceColour
            np.testing.assert_allclose((colour.Red, colour.Green, colour.Blue), appearance(o)[1])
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
        if o["type"]=="reference":
            mesh = element.Representation.Representations[0].Items[0]
            if mesh.Closed or len(mesh.CoordIndex)!=o["surface"]["triangles"]:
                raise ValueError("Reference mesh mismatch")
            continue
        if is_panel(o):
            mesh = element.Representation.Representations[0].Items[0]
            if not mesh.is_a("IfcTriangulatedFaceSet") or mesh.Closed is not False:
                raise ValueError("Expected an open plane")
            if o["method"]=="survey-grid":
                expected_xyz,expected_faces = triangles(o)
                np.testing.assert_allclose(mesh.Coordinates.CoordList,expected_xyz,atol=1e-7)
                np.testing.assert_array_equal(mesh.CoordIndex,expected_faces+1)
            else:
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
        elif o["type"]=="layout":
            np.testing.assert_allclose(np.ptp(vertices,axis=0),o["size"],atol=1.e-6)
        else:
            np.testing.assert_allclose(np.ptp(vertices[:, :2], axis=0), np.array(o["size"][:2])+[0., o.get("flange",.01) if o.get("profile")=="I" else 0.], atol=1e-6)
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


def layout_objects(scene):
    layout = scene["layout"]
    outside = set(layout["outside"])
    items = [o for o in scene["objects"] if o["type"] in CLASSES and o["id"] not in outside]
    items.extend(scene.get("frameDraft",[]))
    for i,part in enumerate(layout["parts"],1):
        items.append(dict(part,id=f"L{i}",type="layout",method="presentation-layout",inferred=True,
                          reason="Provisional geometry from levels and tread sequences",
                          templateIds=layout["sourceIds"],length=part["size"][2],
                          axis=np.asarray(part["basis"])[:,2]))
    return items


def export(scene, path, *, concept=False, layout=False):
    if scene.get("units") != "m":
        raise ValueError("Expected metres")
    objects = [o for o in scene["objects"] if o["type"] in CLASSES or is_panel(o)]
    if layout:
        objects = layout_objects(scene)
        scene = dict(scene,layoutOnly=True)
    elif concept:
        objects.extend(scene.get("frameDraft",[]))
        if scene.get("surface",{}).get("reference"):
            objects.append(dict(type="reference",id="mesh",center=[0.,0.,0.],
                                method="scan-mesh",surface=scene["surface"]))
    if not objects or len({str(o["id"]) for o in objects}) != len(objects):
        raise ValueError("Expected exportable objects with unique IDs")
    model = build(scene, objects)
    write_verified(model, path, scene, objects)
    if layout and any(scene["origin"]):
        # Keep the canonical IFC in survey coordinates. Reuse GUIDs in the view copy.
        site = model.by_type("IfcSite")[0]
        site.ObjectPlacement.RelativePlacement.Location.Coordinates = (0., 0., 0.)
        site.Description = "LOCAL VIEW ONLY. Add XYZ in metres: " + json.dumps(list(scene["origin"]))
        local = dict(scene, origin=[0., 0., 0.])
        write_verified(model, path.with_suffix(".local.ifc"), local, objects)


def write_verified(model, path, scene, objects):
    # Create beside the destination to inherit its directory ACL on Windows.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".ifc", delete=False) as tmp:
        target = Path(tmp.name)
    try:
        model.write(str(target))
        counts = verify(target, scene, objects)
        target.replace(path)
    finally:
        target.unlink(missing_ok=True)
    print(path, dict(counts), "IFC4 verified", flush=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scene = json.loads(args.scene.read_text(encoding="utf-8"))
    export(scene,args.output)
    if scene.get("frameDraft") or scene.get("surface",{}).get("reference"):
        export(scene,args.output.with_suffix(".concept.ifc"),concept=True)
    if scene.get("layout"):
        export(scene,args.output.with_suffix(".layout.ifc"),layout=True)
