"""Plan convention for dimensioned, multi-storey 2D DXF drawings in mm."""
import re
import math

ROLES = dict(column="Колонна", beam="Балка", brace="Связь", deck="Настил", rail="Поручень",
             post="Стойка", landing="Площадка", tread="Ступень", stringer="Косоур",
             pipe="Труба", base="Опорная плита", saddle="Опора трубы")
SPEC = re.compile(r"(?:KM|TX)_(\w+?)_(\d+)x(\d+)_Z(-?\d+)_R(-?\d+)", re.I)


def read_plans(doc):
    """Sheet offset is a paper layout choice. Plan coordinates are block-local."""
    refs = [r for r in doc.modelspace().query('INSERT') if re.fullmatch(r'PLAN_-?\d+', r.dxf.name)]
    if not refs:
        return None
    elements, floors = [], []
    for ref in refs:
        block = doc.blocks[ref.dxf.name]
        floor = int(ref.dxf.name[5:])
        if floor in floors or ref.dxf.rotation or (ref.dxf.xscale,ref.dxf.yscale)!=(1,1):
            raise ValueError("Нужна одна вставка каждого плана без поворота и масштабирования.")
        floors.append(floor)
        for obj in block:
            layer = obj.dxf.layer
            match = SPEC.fullmatch(layer)
            if not match:
                if layer.startswith(("KM_", "TX_")):
                    raise ValueError("Неизвестный формат слоя "+layer)
                continue
            role = match[1].lower()
            w, d, z, rise = map(int, match.groups()[1:])
            if role not in ROLES or not (0 < w <= 5000 and 0 < d <= 5000):
                raise ValueError("Проверьте сечение и тип в слое "+layer)
            if obj.dxftype() == 'LINE':
                a, b = [list(v)[:2] for v in (obj.dxf.start, obj.dxf.end)]
                if math.dist(a,b)<1:
                    raise ValueError("Нулевая длина на слое "+layer)
            elif obj.dxftype() == 'CIRCLE' and rise>0:
                a, b = list(obj.dxf.center)[:2], None
            else:
                raise ValueError("Ожидается ось LINE или центр вертикального элемента CIRCLE.")
            elements.append(dict(a=a,b=b,r=0,z=z,level=z,rise=rise,kind=role,layer=layer,
                                 floor=floor,width=w,depth=d,height=rise,diameter=w,
                                 source="DXF / "+ref.dxf.name, edited=[], manual=False))
            if len(elements)>5000:
                raise ValueError("Больше 5000 элементов.")
    if not elements:
        return None
    if doc.units != 4:
        raise ValueError("Для поэтажных планов установите единицы DXF в мм.")
    return dict(elements=elements,scale=1,skipped={},floors=sorted(floors),roles=ROLES)
