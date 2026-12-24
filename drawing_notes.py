"""Conservative interpretation of explicit DXF labels, in model space."""
import math
import re
from collections import defaultdict

SECTION = re.compile(r'(?<!\d)(\d{2,4})\s*[xх×]\s*(\d{2,4})(?![\d.,хx×])', re.I)
DIAMETER = re.compile(r'(?:%%c|[Ø⌀Ф]|Dнар\.?|Наружный диаметр)\s*=?\s*(\d{2,4})(?![\d.,])', re.I)
LEVEL = re.compile(r'(?:\b(?:отм\.?|Z)\s*[:=]?\s*([+−-]?\d+(?:[.,]\d+)?)\s*(мм|м)?|(?<!\S)([+−-]\d+[.,]\d{3})(?!\d|[.,]\d|[-–—]))', re.I)
ROLES = {'pipe':r'\b(?:pipe|труб[аы]?|трубопровод)\b',
         'column':r'\b(?:column|колонн[аы]?)\b', 'beam':r'\b(?:beam|балк[аи])\b'}


def interpret(text):
    """No DN→outside diameter conversion, and no guessing unsigned unitless Z."""
    values = {}
    kinds = [k for k, pattern in ROLES.items() if re.search(pattern, text, re.I)]
    if len(kinds) == 1:
        values['kind'] = kinds[0]
    ds = DIAMETER.findall(text)
    if len(ds) == 1 and 2 <= int(ds[0]) <= 10000:
        values['diameter'] = int(ds[0])
    sizes = SECTION.findall(text)
    if len(sizes) == 1 and 'diameter' not in values:
        w, d = map(int, sizes[0])
        if min(w,d) >= 30 and max(w,d) <= 5000:
            values.update(width=w, depth=d)
    levels = LEVEL.findall(text)
    if len(levels) == 1:
        number, unit, signed = levels[0]
        token = (signed or number).replace(',', '.').replace('−', '-')
        if unit or signed or re.fullmatch(r'[+-]?\d+\.\d{3}', token):
            z = float(token) * (1 if unit.lower() == 'мм' else 1000)
            if abs(z) <= 1e7:
                values['level'] = round(z, 6)
    return values


def note(entity):
    name = entity.dxftype()
    if name in ('TEXT','MTEXT','ATTRIB'):
        label = entity.plain_text().strip()[:180]
        if not label:
            return
        if name == 'MTEXT':
            p, h = entity.dxf.insert, entity.dxf.char_height
        else:
            p = entity.ocs().to_wcs(entity.dxf.get('align_point') if
                (entity.dxf.halign or entity.dxf.valign) and entity.dxf.hasattr('align_point') else entity.dxf.insert)
            h = entity.dxf.height
        return dict(text=label, p=list(p)[:2], h=h)
    if name == 'DIMENSION' and entity.dimtype in (0, 1):
        a,b = entity.dxf.defpoint2,entity.dxf.defpoint3
        if a is None or b is None:
            return
        # A rotated dimension measures a projection. Never compare it to a slope's 3D length.
        value = abs(entity.get_measurement())
        if not math.isclose(value, math.hypot(a.x-b.x, a.y-b.y), abs_tol=1e-6):
            return
        override = (entity.dxf.text or '').strip()
        return dict(a=list(a)[:2], b=list(b)[:2], value=value,
                    override=override if override not in ('','<>') else '')


def distance(p,e):
    a,b=e['a'],e['b']
    if b is None:
        return math.dist(p,a)
    x,y=b[0]-a[0],b[1]-a[1]
    t=max(0,min(1,((p[0]-a[0])*x+(p[1]-a[1])*y)/(x*x+y*y)))
    return math.hypot(p[0]-a[0]-x*t,p[1]-a[1]-y*t)


def annotate(elements, notes, scale):
    """Keep proposals separate from source geometry. Ambiguous values stay unassigned."""
    claims = defaultdict(lambda: defaultdict(list))
    unresolved = []
    for n in notes:
        if 'p' not in n:
            continue
        v=interpret(n['text'])
        if not v:
            continue
        candidates=[]
        role=v.get('kind')
        for i,e in enumerate(elements):
            if (role and (role=='column') != (e['b'] is None)) or (e['kind'] and role and e['kind']!=role):
                continue
            if 'diameter' in v and (e['b'] is None or e['kind'] not in ('','pipe')):
                continue
            if 'width' in v and e['kind']=='pipe':
                continue
            d=distance(n['p'],e)
            if d <= n['h']*4:
                candidates.append((d,i))
        candidates.sort()
        if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0] <= n['h']*.5):
            unresolved.append(n['text'])
            continue
        i=candidates[0][1]
        for k,value in v.items():
            claims[i][k].append((value,n['text']))
    for i,fields in claims.items():
        e=elements[i]
        for k,items in fields.items():
            values=set(x[0] for x in items)
            if k=='diameter' and e['diameter']:
                values.add(e['diameter'])
            if k=='level' and scale and (e['z'] or e['dz']):
                values.add(round(e['z']*scale,6))
            if len(values)>1:
                e.setdefault('conflicts',{})[k]=sorted(values)
            else:
                e.setdefault('suggestions',{})[k]=dict(value=items[0][0],text=items[0][1])
    return unresolved
