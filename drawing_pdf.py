"""Optional vector and text aids. No layer or engineering semantics inferred from a PDF path."""
import ctypes
import math
import re

from drawing_notes import interpret


def aids(page, zoom):
    import pypdfium2 as pdf
    api = pdf.raw
    left, bottom, right, top = page.get_bbox()
    rotation = page.get_rotation()
    width, height = (v * zoom for v in page.get_size())

    def pixel(x, y):
        # Page rotation is clockwise. Like the plan, the displayed Y axis points up.
        u,v = {0:(x-left, y-top), 90:(y-bottom, left-x),
               180:(right-x, bottom-y), 270:(top-y, x-right)}[rotation]
        return [round(u*zoom,5), round(v*zoom,5)]

    labels, ratios, lines = [], set(), {}
    truncated = False
    text = page.get_textpage()
    try:
        count = text.count_rects()
        truncated = count > 2500
        for i in range(min(count,2500)):
            bounds = text.get_rect(i)
            value = text.get_text_bounded(*bounds).strip()[:180]
            if not value:
                continue
            ratios.update(int(s) for s in re.findall(r'(?<!\d)1\s*:\s*(\d{1,4})(?![\d:])', value) if int(s))
            fields = interpret(value)
            fields.pop('kind',None)
            if not fields:
                continue
            x0,y0,x1,y1 = bounds
            a,b = pixel(x0,y0),pixel(x1,y1)
            labels.append(dict(text=value,values=fields,a=a,b=b))

    finally:
        text.close()
    budget = 40000
    for obj in page.get_objects(filter=[api.FPDF_PAGEOBJ_PATH],max_depth=1):
        if obj.level:
            continue
        n = api.FPDFPath_CountSegments(obj)
        budget -= max(1,n)
        if budget < 0 or len(lines)>=10000:
            truncated = True
            break
        fill, stroke = ctypes.c_int(), ctypes.c_int()
        if not api.FPDFPath_GetDrawMode(obj,fill,stroke) or not stroke.value:
            continue
        previous = None
        matrix = obj.get_matrix()
        for i in range(n):
            segment = api.FPDFPath_GetPathSegment(obj,i)
            kind = api.FPDFPathSegment_GetType(segment)
            x,y = ctypes.c_float(),ctypes.c_float()
            if not api.FPDFPathSegment_GetPoint(segment,x,y):
                previous = None
                continue
            pt = pixel(*matrix.on_point(x.value,y.value))
            if not (0 <= pt[0] <= width and -height <= pt[1] <= 0):
                previous = None
                continue
            if (previous and kind == api.FPDF_SEGMENT_LINETO and
                    math.dist(previous,pt) > 3 and len(lines)<10000):
                key = tuple(sorted((tuple(previous),tuple(pt))))
                lines[key] = [previous,pt]
            previous = None if api.FPDFPathSegment_GetClose(segment) else pt
    return dict(pdfLabels=labels, ratios=sorted(ratios), vectorLines=list(lines.values()),
                partial=truncated, mmPerPoint=25.4/(72*zoom))
