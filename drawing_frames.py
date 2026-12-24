"""Recover candidate framing from repeated, dimensioned steel plans in model space.

A repeated row of column insertion points defines a common local datum. Reject
multi-level titles, unmatched grids and details instead of assigning guessed Z.
"""
from collections import defaultdict
import math
import re
from platform_dxf import ROLES

TITLE = re.compile(r'^(?:схема (?:расположения )?элементов|план)\s+на\s+отм\.?\s*([+−-]?\d+[.,]\d{3})\s*м?\s*$', re.I)


def frames(doc):
    if doc.units not in (0, 4):
        return
    columns = defaultdict(dict)
    titles, axes, members = [], [], []
    for ent in doc.modelspace():
        layer = ent.dxf.layer.casefold().strip('_')
        kind = ent.dxftype()
        if kind in ('TEXT','MTEXT'):
            match = TITLE.fullmatch(ent.plain_text().strip())
            if match:
                z = round(float(match[1].replace(',','.').replace('−','-'))*1000)
                if 0 < z < 300000:
                    titles.append((ent.dxf.insert.x,ent.dxf.insert.y,z))
        elif kind=='INSERT' and layer in ('kolonna','колонны','column'):
            x,y,_ = ent.dxf.insert
            columns[round(x,2)][round(y,2)] = ent.dxf.handle
        elif kind=='LINE':
            a,b = (tuple(v)[:2] for v in (ent.dxf.start,ent.dxf.end))
            if layer in ('axes','оси') and abs(a[1]-b[1])<1 and abs(a[0]-b[0])>2000:
                axes.append((min(a[0],b[0]),max(a[0],b[0]),a[1]))
            elif layer in ('balka','балки','beam','ограждения','rail') and math.dist(a,b)>=300:
                members.append((a,b,'rail' if layer in ('ограждения','rail') else 'beam',ent))
    grids = defaultdict(list)
    for x,row in columns.items():
        ys = sorted(row)
        if len(ys)<4:
            continue
        baseline = ys[0]
        if ys[-1]-baseline < 5000:
            continue
        spans = [x-left for left,right,y in axes if left<x<right and min(abs(v-y) for v in ys)<2]
        if len(spans)<3:
            continue
        width = sorted(spans)[len(spans)//2]
        nearby = [(math.hypot(tx-x,ty-ys[-1]),z) for tx,ty,z in titles
                  if x-width<tx<x+width*.3 and 0<ty-ys[-1]<width]
        if len(nearby)!=1:
            continue
        grids[tuple(round(y-baseline) for y in ys)].append((nearby[0][1],x,baseline,width))
    if not grids:
        return
    grid,plans = max(grids.items(),key=lambda item:len(item[1]))
    if len(plans)<2 or len(set(p[0] for p in plans))!=len(plans):
        return
    elements, floors, records = [], [], []
    seen = set()
    for z,x,y,w in sorted(plans):
        def project(p):
            return [round(p[0]-x,1),round(p[1]-y,1)]
        def inside(p):
            return x-w<=p[0]<=x+w*.28 and y-150<=p[1]<=y+grid[-1]+150
        candidates = [(project(a),project(b),role,e) for a,b,role,e in members if inside(a) and inside(b)]
        if sum(role=='beam' for a,b,role,e in candidates)<4:
            continue
        previous = floors[-1] if floors else 0
        if z-previous<100:
            continue
        floors.append(z)
        records.append(dict(level=z,shift=[x,y],columns=len(grid)))
        def add(kind,a,b,level,width,depth,handle,layer):
            key = (kind,z,tuple(sorted((tuple(a),tuple(b or a)))))
            if key in seen:
                return
            seen.add(key)
            if len(elements)>=5000:
                raise ValueError('Разделите комплект на несколько планов.')
            origins = dict(kind='слой '+layer,level='отметка плана' if kind=='beam' else 'расчёт по ярусам')
            if kind=='column':
                origins['height']='разность отметок'
            elements.append(dict(a=a,b=b,level=level,z=level,kind=kind,floor=z,rise=0,r=0,
                height=z-previous,width=width,depth=depth,diameter=width,layer=layer,
                source='DWG/DXF #'+handle+' · сечение условное',cadHandle=handle,origins=origins,
                edited=[],manual=False))
        for yy,handle in sorted(columns[x].items()):
            add('column',project((x,yy)),None,previous,250,250,handle,'KOLONNA')
        for a,b,role,ent in candidates:
            if role=='beam':
                add(role,a,b,z,100,200,ent.dxf.handle,ent.dxf.layer)
            else:
                add(role,a,b,z+1100,40,40,ent.dxf.handle,ent.dxf.layer)
    if len(floors)>=2:
        return dict(scale=1,roles=ROLES,floors=floors,elements=elements,skipped={},
                    framing=dict(plans=records,assumeMM=not doc.units,grid=grid,
                                 assumptions='Сечения, высота ограждения 1100 мм и низ первых колонн 0 условны. Только линии выбранных слоёв.'))
