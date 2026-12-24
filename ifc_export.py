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
                  "support":"IfcColumn","girder":"IfcBeam","joist":"IfcBeam","panel":"IfcPlate","vessel":"IfcBuildingElementProxy"}


def ifc_class(o):
    if o["type"]=="layout":
        return LAYOUT_CLASSES.get(o["role"],"IfcMember")
    if o["type"]=="reference":
        return "IfcBuildingElementProxy"
    return "IfcBuildingElementProxy" if is_panel(o) else CLASSES[o["type"]]


CLASSES = {"housing": "IfcBuildingElementProxy", "tee": "IfcPipeFitting", "shell": "IfcBuildingElementProxy", "bend": "IfcPipeFitting", "pipe": "IfcPipeSegment", "column": "IfcColumn", "beam": "IfcBeam"}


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
    if o["type"] in ("shell", "tee", "housing"):
        x = vector(o["branchDir"] if o["type"]=="tee" else o["startDir"])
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
    "panel": (.48,.69,.79), "deck": (.70,.78,.85), "landing": (.71,.78,.85), "tread": (1.,.70,.26),
    "rail": (1.,.73,.19), "post": (1.,.63,.1), "curb": (.97,.56,.11),
    "girder": (.34,.57,.76), "joist": (.51,.72,.87), "stringer": (.34,.54,.73),
    "stand": (.51,.64,.76), "shoe": (.74,.81,.86), "support": (.42,.65,.85),
    "brace": (.62,.76,.87), "base": (.55,.61,.66),
}
OBJECT_RGB = {
    "tee": (.27,.87,.76), "housing": (.43,.83,1.),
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
    if o.get("method") == "scan-structure":
        return "structure-"+o["role"], {
            "vessel":(.66,.77,.81), "panel":(.48,.67,.73), "base":(.41,.52,.62),
            "deck":(.72,.79,.83), "support":(.34,.59,.78), "girder":(.42,.70,.87),
            "pipe":(.94,.83,.57), "tread":(.99,.65,.16)
        }[o["role"]]
    if o["type"] == "layout":
        return o["role"], LAYOUT_RGB[o["role"]]
    key = "draft" if o.get("method") == "frame-inference" else o["type"]
    return key, OBJECT_RGB.get(key, (.78,.82,.87))


def body_items(representations):
    for rep in representations:
        if rep.RepresentationIdentifier == "Body":
            yield from rep.Items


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
            if o["templateIds"]:
                prop("AnchorIDs", "IfcText", ", ".join(map(str,o["templateIds"])))
            prop("InferenceRule", "IfcLabel", o["reason"])
            if o.get("fraction") is not None:
                prop("OccupiedIntervals", "IfcRatioMeasure", float(o["fraction"]))
            if "extension" in o:
                prop("InferredExtension", "IfcLengthMeasure", float(o["extension"]))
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
        if o.get("contacts"):
            prop("GeometricContactIDs", "IfcText", ", ".join(str(c["id"]) for c in o["contacts"]))
            if kind=="pipe":
                prop("ContactExtension", "IfcLengthMeasure", sum(c["extension"] for c in o["contacts"]))
            prop("ContactNote", "IfcText", "Scan proximity only. Process connectivity unknown.")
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
        if "bendCheck" in o:
            audit = o["bendCheck"]
            prop("ConfirmingScans", "IfcText", ", ".join(audit["witnesses"]))
            prop("HeldOutSupport", "IfcInteger", audit["within"])
            prop("HeldOutMedian", "IfcLengthMeasure", audit["median"])
            prop("MinPointsPerArcEighth", "IfcInteger", min(audit["slices"]))
            prop("MaxPortOffset", "IfcLengthMeasure", max(audit["portOffsets"]))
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
        elif "cad" in o:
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
            if "disk" in o:
                disk = o["disk"]
                centre = make("IfcAxis2Placement2D",make("IfcCartesianPoint",disk["offset"]))
                circle = make("IfcCircle",centre,positive(disk["radius"]))
                surface = make("IfcCurveBoundedPlane",make("IfcPlane",zero),circle,[])
                reps.append(make("IfcShapeRepresentation",context,"Reference","Surface3D",[surface]))
                prop("DiskRadius", "IfcLengthMeasure", float(disk["radius"]))
                prop("MaxSampleDistance", "IfcLengthMeasure", float(disk["maxDistance"]))
            if "shellId" in o:
                prop("ShellID", "IfcInteger", int(o["shellId"]))
            prop("ObservedArea", "IfcAreaMeasure", positive(o["area"]))
            prop("GridCoverage", "IfcRatioMeasure", float(fp["occupied"]/np.prod(fp["shape"])))
            if o.get("method")=="survey-grid":
                prop("HeldOutCells", "IfcInteger", int(o["tileCheck"]["checkedCells"]))
                prop("MeasuredRelief", "IfcBoolean", True)
                prop("FunctionConfirmed", "IfcBoolean", False)
            elif o.get("method") in ("wall-grid","level-grid"):
                audit = o["levelCheck"]
                if "pitch" in fp:
                    prop("GridStep", "IfcLengthMeasure", float(fp["pitch"]))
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
            elif fp["neighbours"]:
                prop("AdjacentSurfaceIDs", "IfcText", ", ".join(str(n["id"]) for n in fp["neighbours"]))
            prop("GeometryNote", "IfcText", "Open observed surface. Thickness, function and cause of gaps unknown.")
        elif kind == "housing":
            from housing import mesh as housing_mesh, profile as housing_profile
            coords,faces = housing_mesh(o)
            body = make("IfcTriangulatedFaceSet", make("IfcCartesianPointList3D",coords.tolist()),
                        None,False,(faces+1).tolist())
            reps.append(make("IfcShapeRepresentation",context,"Body","Tessellation",[body]))
            # The generating curve and observed sweep describe the open surface.
            line = [[float(r),0.,float(z)] for z,r in housing_profile(o)]
            ref_curve = make("IfcIndexedPolyCurve",make("IfcCartesianPointList3D",line),None,False)
            reps.append(make("IfcShapeRepresentation",context,"Reference","Curve3D",[ref_curve]))
            check = o["bodyCheck"]
            prop("ObservedArc", "IfcPlaneAngleMeasure", float(o["sweep"]))
            prop("MaxProfileRadius", "IfcLengthMeasure", float(o["radius"]))
            prop("RimIDs", "IfcText", ", ".join(map(str,check["rims"])))
            prop("ProfileScan", "IfcLabel", check["source"])
            prop("HeldOutSupport", "IfcInteger", check["within"])
            prop("HeldOutCount", "IfcInteger", check["tested"])
            prop("HeldOutMedian", "IfcLengthMeasure", check["median"])
            prop("HeldOutP90", "IfcLengthMeasure", check["p90"])
            prop("FunctionConfirmed", "IfcBoolean", False)
            prop("GeometryNote", "IfcText", "Open surface. Rotate reference curve about local Z through ObservedArc.")
        elif kind == "shell":
            horizontal = o.get("orientation")=="horizontal"
            orientation = "Horizontal" if horizontal else "Vertical"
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
            if "shellCheck" in o:
                check = o["shellCheck"]
                prop("SupportedCellsOf240", "IfcInteger", check["cells"])
                prop("MultiStationCells", "IfcInteger", check["shared"])
                prop("ExtraStart" if horizontal else "ExtraBottom", "IfcLengthMeasure", check["addedBottom"])
                prop("ExtraEnd" if horizontal else "ExtraTop", "IfcLengthMeasure", check["addedTop"])
                if check["stations"]:
                    prop("CylinderStations", "IfcText", ", ".join(check["stations"]))
            if "topCheck" in o:
                prop("TopPanelID", "IfcInteger", int(o["topCheck"]["panelId"]))
                prop("RimSectorsOf12", "IfcInteger", o["topCheck"]["sectors"])
            prop("ObservedArc", "IfcPlaneAngleMeasure", sweep)
            prop("HalfRadiusDifference", "IfcLengthMeasure", float(o["halfRadiusDelta"]))
            if "rimCheck" in o:
                check = o["rimCheck"]
                prop("PairedRimID", "IfcInteger", check["partner"])
                prop("AdjacentPipeIDs", "IfcText", ", ".join(map(str,check["pipes"])))
                prop("ConfirmingScans", "IfcText", ", ".join(check["witnesses"]))
            else:
                prop("HalfCentreDifference", "IfcLengthMeasure", float(o["halfCenterDelta"]))
            prop("FunctionConfirmed", "IfcBoolean", False)
            prop("GeometryNote", "IfcText", f"Open {orientation.lower()} cylindrical patch. Ends, wall thickness and function unknown.")
        elif kind == "tee":
            radius, branch = positive(o["radius"]), positive(o["branchRadius"])
            reach = positive(o["branchLength"])
            if branch>radius or length<=2*branch or reach<=radius:
                raise ValueError("Invalid tee dimensions")
            def barrel(r,placement,depth):
                profile = make("IfcCircleProfileDef", ProfileType="AREA", Radius=r)
                return make("IfcExtrudedAreaSolid", profile, placement, direction([0,0,1]), depth)
            side = position([0.,0.,length/2],[1,0,0],[0,1,0])
            union = make("IfcBooleanResult","UNION",barrel(radius,zero,length),barrel(branch,side,reach))
            reps.append(make("IfcShapeRepresentation",context,"Body","CSG",[union]))
            prop("ScannedDiameter", "IfcLengthMeasure", 2*radius)
            prop("BranchDiameter", "IfcLengthMeasure", 2*branch)
            prop("BranchLength", "IfcLengthMeasure", reach)
            prop("SaddlePoints", "IfcInteger", o["teeCheck"]["saddle"])
            prop("ConfirmingScans", "IfcText", ", ".join(o["teeCheck"]["witnesses"]))
            prop("GeometryNote", "IfcText", "Inferred T junction. Model cuts are not measured welds. Flow unknown.")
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
            prop("LayoutRole","IfcLabel",o["role"])
            if o["role"]=="vessel":
                profile = make("IfcCircleProfileDef",ProfileType="AREA",Radius=positive(o["radius"]))
                prop("ObservedArc","IfcPlaneAngleMeasure",o["observedArc"])
                prop("GeometryNote","IfcText","Inferred full cylinder. Back, caps and service unknown.")
            elif "rects" in o:
                # A single element per patch. The union of these local profiles
                # is the observed mask, never the enclosing rectangle.
                nx,ny = o["shape"]
                solids = []
                for a,b,c,d in o["rects"]:
                    profile = make("IfcRectangleProfileDef",ProfileType="AREA",
                                   XDim=w*(c-a)/nx,YDim=h*(d-b)/ny)
                    at = position([w*((a+c)/nx-1)/2,h*((b+d)/ny-1)/2,0.])
                    solids.append(make("IfcExtrudedAreaSolid",profile,at,direction([0,0,1]),length))
                reps.append(make("IfcShapeRepresentation",context,"Body","SweptSolid",solids))
                prop("GridCells","IfcInteger",o["occupied"])
                prop("HeldOutCells","IfcInteger",o["checked"])
                prop("HeldOutSupport","IfcInteger",o["held"])
                prop("HeldOutMedian","IfcLengthMeasure",o["median"])
                prop("GridPitch","IfcLengthMeasure",w/nx)
                prop("FaceSamples","IfcInteger",o["probes"])
                prop("FaceSamplesBeyond50mm","IfcInteger",o["far"])
                prop("ThicknessAssumed","IfcBoolean",True)
                prop("GeometryNote","IfcText","Measured face at local +Z. Thickness and function assumed.")
            else:
                profile = make("IfcRectangleProfileDef",ProfileType="AREA",XDim=w,YDim=h)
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
        if not reps:
            if kind!="bend":
                solid = make("IfcExtrudedAreaSolid", profile, zero, direction([0, 0, 1]), length)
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
                       PredefinedType={"bend":"BEND","tee":"JUNCTION"}.get(kind,"NOTDEFINED"))
        if kind=="layout":
            element.ObjectType = "Concept only - "+o["role"]
        elif o.get("inferred"):
            element.ObjectType = "Inferred "+kind+" - verify on site"
        elif kind=="reference":
            element.ObjectType = "Unclassified survey mesh"
        elif is_panel(o):
            element.ObjectType = ("Vertical" if kind == "wall" else "Horizontal")+" surface - unverified"
        elif kind == "housing":
            element.Name = "Observed housing #"+ident
            element.ObjectType = "Partial housing surface - unverified"
        elif kind == "shell":
            if "rimCheck" in o:
                element.ObjectType = "Possible flange rim - unverified"
                element.Name = "Observed rim #"+ident
            else:
                element.ObjectType = orientation+" cylindrical surface - unverified"
        products.append(element)
        pset = make("IfcPropertySet", GlobalId=guid("properties/"+ident), Name="DrawingParameters" if design else "ScanBIM_Evidence", HasProperties=props)
        make("IfcRelDefinesByProperties", GlobalId=guid("defines/"+ident), RelatedObjects=[element],
             RelatingPropertyDefinition=pset)
    make("IfcRelContainedInSpatialStructure", GlobalId=guid("contents"),
         RelatedElements=products, RelatingStructure=building)
    index = {o["id"]: (o, e) for o, e in zip(objects, products)}
    for o,element in index.values():
        if "rimCheck" in o:
            partner = o["rimCheck"]["partner"]
            if partner not in index:
                continue  # Partial viewer selection.
            other,rim = index[partner]
            if other.get("rimCheck",{}).get("partner")!=o["id"] or partner==o["id"]:
                raise ValueError("Invalid rim pair")
            if o["id"]<partner:
                key = "rims/"+element.Tag+"/"+rim.Tag
                group = make("IfcGroup", GlobalId=guid(key), Name="Possible flange assembly #"+element.Tag+" and #"+rim.Tag,
                             Description="Outer surfaces only. Function and process connection unknown.")
                members = [element,rim]
                housing = o["rimCheck"].get("housing")
                if housing in index:
                    body,product = index[housing]
                    if (body.get("bodyCheck",{}).get("rims")!=[o["id"],partner] or
                            other["rimCheck"].get("housing")!=housing):
                        raise ValueError("Invalid housing association")
                    members.append(product)
                make("IfcRelAssignsToGroup", GlobalId=guid(key+"/members"),
                     RelatedObjects=members,RelatingGroup=group)
            continue
        if "topCheck" not in o:
            continue
        if o["topCheck"]["panelId"] not in index:
            continue  # The lid may be hidden in a selection.
        top,panel = index[o["topCheck"]["panelId"]]
        if top.get("shellId")!=o["id"] or o["type"]!="shell" or not is_panel(top):
            raise ValueError("Invalid cylinder and top association")
        key = "cylinder/"+element.Tag
        group = make("IfcGroup", GlobalId=guid(key), Name="Cylinder and observed top #"+element.Tag,
                     Description="Geometric association only. Function, thickness and bottom unknown.")
        make("IfcRelAssignsToGroup", GlobalId=guid(key+"/members"),
             RelatedObjects=[element,panel],RelatingGroup=group)
    for pair in scene.get("tiling",{}).get("wallPairs",[]):
        a,b = pair["ids"]
        if a not in index or b not in index:
            continue  # A selection may exclude one or both walls.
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
        tee = bend["type"]=="tee"
        if bend["type"] != "bend" and not straight_link and not tee:
            continue
        fitting = index[bend["id"]][1]
        if tee:
            if len(bend["pipeIds"])!=3 or len(set(bend["pipeIds"]))!=3:
                raise ValueError("Invalid tee connections")
        elif straight_link:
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
            if tee and side==2:
                q = port(fitting, "branch", [bend["branchLength"],0,bend["length"]/2], [1,0,0], [0,1,0])
            elif straight_link or tee:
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
            if o["method"]=="survey-grid":
                expected_xyz,expected_faces = triangles(o)
                np.testing.assert_allclose(mesh.Coordinates.CoordList,expected_xyz,atol=1e-7)
                np.testing.assert_array_equal(mesh.CoordIndex,expected_faces+1)
            else:
                np.testing.assert_allclose(vertices[:,2],0.,atol=1e-6)
            faces = np.asarray(shape.geometry.faces).reshape(-1,3)
            a,b,c = vertices[faces].transpose(1,0,2)
            area = np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()/2
            expected_area = o["area"]
            if "disk" in o:
                disk = o["disk"]
                arc = element.Representation.Representations[1].Items[0].OuterBoundary
                np.testing.assert_allclose(arc.Radius,disk["radius"],atol=1e-7)
                np.testing.assert_allclose(arc.Position.Location.Coordinates,disk["offset"],atol=1e-7)
                expected_area *= np.sinc(2/disk["segments"])
            np.testing.assert_allclose(area,expected_area,atol=1e-6)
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
        if o["type"]=="tee":
            if element.PredefinedType!="JUNCTION":
                raise ValueError("Expected pipe junction")
            np.testing.assert_allclose(vertices[:,0].max(),o["branchLength"],atol=1e-6)
            tip = vertices[np.isclose(vertices[:,0],o["branchLength"])]
            np.testing.assert_allclose(np.hypot(tip[:,1],tip[:,2]-o["length"]/2),o["branchRadius"],atol=1e-6)
            continue
        if o["type"] == "housing":
            from housing import profile as housing_profile
            body,reference = element.Representation.Representations
            if body.Items[0].Closed or reference.RepresentationType!="Curve3D":
                raise ValueError("Expected an open housing and meridian")
            line = housing_profile(o)
            np.testing.assert_allclose(reference.Items[0].Points.CoordList,
                                       [[r,0.,z] for z,r in line],atol=1e-7)
            expected = np.repeat(line,65,axis=0)
            actual = np.c_[vertices[:,2],np.hypot(vertices[:,0],vertices[:,1])]
            np.testing.assert_allclose(np.sort(actual,axis=0),np.sort(expected,axis=0),atol=1e-6)
            theta = np.arctan2(vertices[:,1],vertices[:,0])
            theta[theta < -1e-8] += 2*np.pi
            np.testing.assert_allclose([theta.min(),theta.max()],[0.,o["sweep"]],atol=1e-6)
            continue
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
            if o["role"]=="vessel":
                np.testing.assert_allclose(np.linalg.norm(vertices[:,:2],axis=1),o["radius"],atol=1.e-6)
                continue
            np.testing.assert_allclose(np.ptp(vertices,axis=0),o["size"],atol=1.e-6)
            if "rects" in o:
                from planar import footprint_mask
                mask = footprint_mask(o)
                profiles = element.Representation.Representations[0].Items
                area = sum(s.SweptArea.XDim*s.SweptArea.YDim for s in profiles)
                np.testing.assert_allclose(area,mask.mean()*np.prod(o["size"][:2]),atol=1.e-7)
        else:
            np.testing.assert_allclose(np.ptp(vertices[:, :2], axis=0), np.array(o["size"][:2])+[0., o.get("flange",.01) if o.get("profile")=="I" else 0.], atol=1e-6)
    expected = {(str(pid), str(o["id"])) for o in objects if o["type"] in ("bend","tee") or o.get("method") == "scan-link"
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
    contours = layout.get("method","presentation-layout")=="scan-contours"
    if not contours:
        items.extend(scene.get("frameDraft",[]))
    for i,part in enumerate(layout["parts"],1):
        items.append(dict(part,id=part.get("id",f"L{i}"),type="layout",method=layout.get("method","presentation-layout"),inferred=True,
                          reason="Scan mask with symbolic thickness" if contours else "Provisional geometry from levels and tread sequences",
                          templateIds=layout["sourceIds"],length=part["size"][2],
                          axis=np.asarray(part["basis"])[:,2]))
    return items


def structure_objects(scene):
    for p in scene["structure"]["parts"]:
        yield dict(p,type="pipe" if p["role"]=="pipe" else "layout",
                   method="scan-structure",inferred=True,templateIds=p.get("source",[]),
                   axis=np.asarray(p["basis"])[:,2],length=p["size"][2],
                   reason="Connected envelope inferred from survey axes. Joints and profiles unverified.")


def export(scene, path, *, concept=False, layout=False, structure=False):
    if scene.get("units") != "m":
        raise ValueError("Expected metres")
    objects = [o for o in scene["objects"] if o["type"] in CLASSES or is_panel(o)]
    if structure:
        objects = list(structure_objects(scene))
        scene = dict(scene,layoutOnly=True)
    elif layout:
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
    if any(o["type"] in CLASSES or is_panel(o) for o in scene["objects"]) or not (
            scene.get("layout") or scene.get("structure") or scene.get("surface",{}).get("reference")):
        export(scene,args.output)
    if scene.get("frameDraft") or scene.get("surface",{}).get("reference"):
        export(scene,args.output.with_suffix(".concept.ifc"),concept=True)
    if scene.get("layout"):
        export(scene,args.output.with_suffix(".layout.ifc"),layout=True)
    if scene.get("structure"):
        export(scene,args.output.with_suffix(".structure.ifc"),structure=True)
