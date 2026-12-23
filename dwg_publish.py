"""Stream the original mesh bodies as separate IFC4 references without merging revisions."""
import json
from datetime import datetime
import uuid
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from customer_dwg import CACHE


def quoted(s):
    return "'\\X2\\" + s.encode("utf-16-be").hex().upper() + "\\X0\\'"


def reference(row, data, folder, out):
    from ifcopenshell.guid import compress
    def guid(key):
        return "'"+compress(uuid.uuid5(uuid.NAMESPACE_URL, row["sha256"]+"/"+key).hex)+"'"

    def line(value):
        out.write((value+"\n").encode("ascii"))

    line("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('ViewDefinition [ReferenceView_V1.2]'),'2;1');")
    line(f"FILE_NAME('reference.ifc','{datetime.now().isoformat(timespec='seconds')}',('OsBIM'),('OsBIM'),'OsBIM','OsBIM','');")
    line("FILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;")
    line("#1=IFCCARTESIANPOINT((0.,0.,0.));\n#2=IFCAXIS2PLACEMENT3D(#1,$,$);")
    line("#3=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#2,$);")
    line("#4=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);\n#5=IFCUNITASSIGNMENT((#4));")
    line(f"#6=IFCPROJECT({guid('project')},$,{quoted(row['name'])},$,$,$,$,(#3),#5);")
    line("#7=IFCLOCALPLACEMENT($,#2);")
    line(f"#8=IFCBUILDING({guid('building')},$,'DWG reference',$,$,#7,$,$,.ELEMENT.,$,$,$);")
    line(f"#9=IFCRELAGGREGATES({guid('rel')},$,$,$,#6,(#8));")
    refs = []
    with (folder/(str(row["number"])+".bin")).open("rb") as f:
        for i,(handle, layer, label, n, nf) in enumerate(data["items"]):
            xyz = np.fromfile(f, "<f4", n*3).reshape(-1,3)
            faces = np.fromfile(f, "<u4", nf*3).reshape(-1,3)+1
            j = 10+i*5
            vertices = ",".join("(%.4f,%.4f,%.4f)" % tuple(v) for v in xyz)
            triangles = ",".join("(%d,%d,%d)" % tuple(v) for v in faces)
            line(f"#{j}=IFCCARTESIANPOINTLIST3D(({vertices}));")
            line(f"#{j+1}=IFCTRIANGULATEDFACESET(#{j},$,$,({triangles}),$);")
            line(f"#{j+2}=IFCSHAPEREPRESENTATION(#3,'Body','Tessellation',(#{j+1}));")
            line(f"#{j+3}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{j+2}));")
            name = quoted(data["layers"][layer])
            desc = quoted(label) if label else "$"
            line(f"#{j+4}=IFCBUILDINGELEMENTPROXY({guid(handle)},$,{name},{desc},$,#7,#{j+3},'{handle}',.NOTDEFINED.);")
            refs.append(f"#{j+4}")
        if f.read(1):
            raise ValueError("Binary metadata mismatch")
    line(f"#{10+len(refs)*5}=IFCRELCONTAINEDINSPATIALSTRUCTURE({guid('contents')},$,$,$,({','.join(refs)}),#8);")
    line("ENDSEC;\nEND-ISO-10303-21;")


def publish(folder=CACHE):
    out = folder/"catalogue"
    rows = json.loads((folder/"inventory.json").read_text())
    target = out/"reference.tmp"
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=2) as z:
        z.write(folder/"inventory.csv","inventory.csv")
        for r in rows:
            key = str(r["duplicateOf"] or r["number"])
            d = json.loads((out/(key+".json")).read_text())
            if r["sha256"] != d["sha256"]:
                raise ValueError("Stale catalogue entry "+key)
            if "items" in d:
                r.update(bodies=len(d["items"]), missing=len(d["omitted"]), axes=len(d["axes"]),
                         bounds=d["bounds"], title=r["name"].split(" - ")[1].split(". ")[0])
                if not r["duplicateOf"]:
                    with z.open(key+".ifc","w") as stream:
                        reference(r,d,out,stream)
                    z.write(out/(key+".json"),key+".json")
            else:
                r.update(paths=d["paths"], texts=d["texts"], units=d["units"], skipped=d["skipped"])
            print(key,r.get("bodies",r.get("paths")),flush=True)
    target.replace(out/"reference.zip")
    (out/"index.json").write_text(json.dumps(rows,ensure_ascii=False))


if __name__=="__main__":
    publish()
