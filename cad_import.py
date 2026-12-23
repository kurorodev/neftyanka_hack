"""Local DWG conversion and extraction of model-space proxy display shells."""
import base64
import csv
import hashlib
import io
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np


def proxy_graphics(stream):
    """Stream ASCII DXF group pairs, ignoring block definitions and paper space."""
    section = entity = b''
    data = None
    units = 0
    unit_tag = False
    for code, value in zip(stream, stream):
        code, value = code.strip(), value.strip()
        if code == b'0':
            if data and not paper and len(data) >= size:
                yield handle, layer, memoryview(data)[:size], units
            data = None
            entity = value
            if entity == b'ENDSEC':
                section = b''
            if entity == b'ACAD_PROXY_ENTITY':
                paper, handle, layer = False, '', '0'
        elif code == b'2' and entity == b'SECTION':
            section = value; entity = b''
        elif section == b'HEADER':
            if unit_tag:
                units = int(value)
            unit_tag = value == b'$INSUNITS'
        elif section == b'ENTITIES' and entity == b'ACAD_PROXY_ENTITY':
            if code == b'8':
                layer = value.decode('utf-8', 'replace')
            elif code == b'5':
                handle = value.decode('ascii', 'replace')
            elif code == b'67':
                paper = int(value) != 0
            elif code == b'92':
                size = int(value)
                if 8 <= size <= 32*1024**2:
                    data = bytearray()
            elif code == b'310' and data is not None and len(data) < size:
                data.extend(bytes.fromhex(value.decode('ascii')))


def shell_mesh(data):
    # Proxy graphics consist of length-prefixed AcGi commands. Transform each
    # shell by its entire block stack, preserving the original drawing units.
    stack = [np.eye(4)]
    vertices, triangles = [], []
    offset, start, omitted = 8, 0, 0
    while offset + 8 <= len(data):
        size, op = struct.unpack_from('<II', data, offset)
        if size < 8 or offset + size > len(data):
            raise ValueError('Повреждённая графика объекта')
        buf = data[offset+8:offset+size]
        offset += size
        if op in (29, 30):
            if len(stack) > 64:
                raise ValueError('Слишком много вложенных преобразований')
            stack.append(stack[-1] @ np.frombuffer(buf, '<f8', 16).reshape(4,4))
        elif op == 31 and len(stack) > 1:
            stack.pop()
        elif op == 9:
            n, = struct.unpack_from('<I', buf)
            if not 3 <= n <= 500000:
                raise ValueError('Недопустимый размер оболочки')
            points = np.frombuffer(buf, '<f8', n*3, 4).reshape(-1,3)
            count, = struct.unpack_from('<I', buf, 4+24*n)
            indices = np.frombuffer(buf, '<i4', count, 8+24*n).tolist()
            local = []
            j = 0
            while j < count:
                length = indices[j]
                stop = j+1+abs(length)
                face = indices[j+1:stop]
                if length < 3 or stop > count or min(face)<0 or max(face)>=n:
                    # Do not fill the outer contour of faces with holes.
                    local = []
                    omitted += 1
                    break
                j = stop
                local.extend((start+face[0],start+a,start+b) for a,b in zip(face[1:],face[2:]))
            if local:
                matrix = stack[-1]
                vertices.append(points @ matrix[:3,:3].T + matrix[:3,3])
                triangles.extend(local)
                start += n
    if not triangles:
        return None
    pts = np.concatenate(vertices)
    if not np.isfinite(pts).all() or np.max(np.abs(pts)) > 1e10:
        raise ValueError('Некорректные координаты')
    return pts, np.asarray(triangles, dtype=np.int32), omitted


def read_mesh(path):
    parts = []
    skipped = holes = total = 0
    with path.open('rb') as stream:
        for handle, layer, data, units in proxy_graphics(stream):
            try:
                mesh = shell_mesh(data)
            except (ValueError, struct.error):
                mesh = None
            if mesh is None:
                skipped += 1
                continue
            factor = {4:1,5:10,6:1000,1:25.4,2:304.8}.get(units)
            if not factor:
                raise ValueError('В 3D DWG не указаны единицы. Сохраните чертёж в миллиметрах.')
            coords, faces, lost = mesh
            total += len(faces)
            if total > 2500000 or len(parts)>=15000:
                raise ValueError('Слишком сложная сцена. Разделите DWG по конструкциям.')
            holes += lost
            parts.append((handle,layer,coords*factor,faces))
    return parts, skipped, holes


def web_scene(parts, skipped, holes):
    def pack(a, dtype):
        return base64.b64encode(a.astype(dtype).tobytes()).decode('ascii')
    origin = np.floor(parts[0][2][0])
    items = [dict(id=h,layer=l,xyz=pack(p-origin,'<f4'),faces=pack(f,'<u4')) for h,l,p,f in parts]
    return dict(parts=items, origin=origin.tolist(), skipped=skipped, omitted=holes)


def convert(data, drawing):
    if not data.startswith(b'AC10'):
        raise ValueError('Файл не похож на DWG.')
    tool = shutil.which('dwg2dxf') or next((p for p in ('/opt/homebrew/bin/dwg2dxf','/usr/local/bin/dwg2dxf') if Path(p).is_file()),None)
    if not tool:
        raise ValueError('Для DWG нужен LibreDWG (dwg2dxf). Можно открыть DXF или PDF.')
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp)/'input.dwg', Path(tmp)/'output.dxf'
        source.write_bytes(data)
        try:
            proc = subprocess.run([tool,'-o',str(target),str(source)],cwd=tmp,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=100)
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise ValueError('Не удалось завершить конвертацию DWG. Откройте отдельный лист.') from exc
        if proc.returncode or not target.exists():
            raise ValueError('LibreDWG не смог прочитать DWG. Экспортируйте файл в DXF.')
        parts, skipped, holes = read_mesh(target)
        if parts:
            result = web_scene(parts, skipped, holes)
            result['key'] = hashlib.sha256(data).hexdigest()
            return dict(cad=result),parts
        if target.stat().st_size>64*1024**2:
            raise ValueError('Нет доступных оболочек 3D. Выделите план в отдельный DWG.')
        return drawing(target.read_bytes()),None


def bundle(parts, key):
    """Save the same triangles that are shown. Do not invent parametric profiles."""
    import uuid
    import ifcopenshell as ifc
    import ifc_export
    scene = dict(name='DWG-'+key[:12], origin=[0,0,0])
    f = ifc_export.build(scene, [])
    building = f.by_type('IfcBuilding')[0]
    building.Name = 'DWG / model space'
    context = f.by_type('IfcGeometricRepresentationContext')[0]
    items = []
    buf = io.StringIO()
    table = csv.writer(buf, delimiter=';')
    table.writerow(['DWG ID','Слой','X min, мм','Y min, мм','Z min, мм','X max, мм','Y max, мм','Z max, мм','Треугольники'])
    for handle, layer, pts, faces in parts:
        points = f.createIfcCartesianPointList3D((pts/1000).tolist())
        body = f.createIfcTriangulatedFaceSet(points, None, None, (faces+1).tolist())
        shape = f.createIfcShapeRepresentation(context, 'Body', 'Tessellation', [body])
        product = f.createIfcProductDefinitionShape(None, None, [shape])
        guid = ifc.guid.compress(uuid.uuid5(uuid.NAMESPACE_URL, key+'/'+handle).hex)
        items.append(f.create_entity('IfcBuildingElementProxy', GlobalId=guid,
            Name=layer+' #'+handle, Tag=handle, ObjectType='DWG display shell',
            ObjectPlacement=building.ObjectPlacement, Representation=product))
        safe = lambda s: "'"+s if s.lstrip().startswith(('=', '+', '-', '@')) else s
        table.writerow([safe(handle),safe(layer),*pts.min(0).round(3),*pts.max(0).round(3),len(faces)])
    f.by_type('IfcRelContainedInSpatialStructure')[0].RelatedElements = items
    output = io.BytesIO()
    with ZipFile(output,'w', ZIP_DEFLATED, compresslevel=3) as z:
        z.writestr('model.ifc', f.to_string())
        z.writestr('objects.csv', buf.getvalue().encode('utf-8-sig'))
        z.writestr('source.txt','DWG SHA-256 '+key+'\nModel-space proxy shells only. No verification against the point cloud.\n')
    return output.getvalue()


def line_sheet(doc):
    """Large 2D files: a raster underlay with original straight segments for picking."""
    from PIL import Image, ImageDraw
    from ezdxf import units
    lines = []
    for e in doc.modelspace():
        kind = e.dxftype()
        if kind == 'LINE':
            lines.append((tuple(e.dxf.start)[:2],tuple(e.dxf.end)[:2]))
        elif kind == 'LWPOLYLINE':
            pts = list(e.vertices())
            if pts and e.closed:
                pts.append(pts[0])
            lines.extend((a,b) for i,(a,b) in enumerate(zip(pts,pts[1:])) if not e[i][4])
        elif kind == 'CIRCLE':
            x,y,_ = e.dxf.center
            r = e.dxf.radius
            arc = [(x+r*math.cos(i*math.pi/16),y+r*math.sin(i*math.pi/16)) for i in range(33)]
            lines.extend(zip(arc,arc[1:]))
        if len(lines)>200000:
            raise ValueError('Слишком много линий. Выделите один план.')
    if not lines:
        raise ValueError('Нет доступных линий или поверхностей DWG.')
    points = np.asarray(lines,dtype=float)
    low = points.min(axis=(0,1))
    extent = points.max(axis=(0,1))-low
    if not np.isfinite(extent).all() or max(extent)<1e-6:
        raise ValueError('Некорректные границы чертежа.')
    ratio = 3100/max(extent)
    size = tuple(np.ceil(extent*ratio).astype(int)+40)
    img = Image.new('RGB',size,'white')
    draw = ImageDraw.Draw(img)
    segments = (points-low)*ratio+20
    segments[:,:,1] -= size[1]
    for (x,y),(u,v) in segments:
        draw.line((x,-y,u,-v),fill='#1d3043')
    mem = io.BytesIO()
    img.save(mem,'PNG')
    scale = units.conversion_factor(doc.units,4)/ratio if doc.units in (1,2,4,5,6) else None
    order = np.argsort(-np.linalg.norm(segments[:,0]-segments[:,1],axis=1))
    return dict(image=base64.b64encode(mem.getvalue()).decode(),width=int(size[0]),height=int(size[1]),
        scale=scale,pages=1,vectorLines=segments[order[:15000]].round(4).tolist(),pdfLabels=[],elements=[],
        skipped={},partial=True,ratios=[],underlay=True,zero=(20-low*ratio-[0,size[1]]).tolist())
