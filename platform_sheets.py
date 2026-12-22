"""Vector A2 sheets produced from the exported DXF. Dimensions in model mm."""
from collections import Counter
import math
from pathlib import Path
import os

from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from make_platform import OUT, X, Y
from platform_dxf import ROLES
from track2 import drawing

INK='#192f45'
BLUE='#1a557a'
LIGHT='#a6b6bf'
TEAL='#007266'
GOLD='#9f560d'


def line(a,b,color=INK,width=.25):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(width); c.line(*a,*b)


def text(x,y,value,h=3.5,color=INK,bold=False,center=False):
    c.setFillColor(HexColor(color)); c.setFont('bold' if bold else 'normal',h)
    (c.drawCentredString if center else c.drawString)(x,y,str(value))


def rect(x,y,w,h,fill='#ffffff',color=INK,weight=.23):
    c.setLineWidth(weight); c.setStrokeColor(HexColor(color))
    if fill: c.setFillColor(HexColor(fill))
    c.rect(x,y,w,h,stroke=1,fill=int(bool(fill)))


def badge(x,y,s):
    c.setFillColor(HexColor('#ffffff')); c.setStrokeColor(HexColor(INK)); c.setLineWidth(.3)
    c.circle(x,y,4.1,fill=1); text(x,y-1.25,s,3.8,INK,True,True)


def dim(a,b,value):
    c.saveState(); c.translate(*a)
    c.rotate(math.degrees(math.atan2(b[1]-a[1],b[0]-a[0])))
    d=math.dist(a,b)
    line((0,0),(d,0),INK,.17)
    for x in (0,d):
        line((x,-2),(x,2),INK,.18); line((x-1,-1),(x+1,1),INK,.45)
    text(d/2,1.7,value,3.5,center=True)
    c.restoreState()


def frame(n,title,desc,scale='1:50'):
    c.scale(mm,mm)
    rect(12,10,572,400,None,INK,.55)
    text(22,398,'КУ-02    /    ТЕХНОЛОГИЧЕСКАЯ ПЛОЩАДКА     •     УЧЕБНЫЙ КОМПЛЕКТ     /     КМ + ТХ',3.6,BLUE,True)
    text(22,380,title,10,INK,True)
    text(22,369,desc,4)
    text(541,382,f'{n:02} / 06',8,BLUE,True)
    line((12,361),(584,361),INK,.55)
    line((12,49),(584,49),INK,.5)
    line((444,49),(444,361))
    for x in (291,453,520,552): line((x,10),(x,49))
    text(22,36,'УЧЕБНАЯ РЕКОНСТРУКЦИЯ  /  НЕ ДЛЯ СТРОИТЕЛЬСТВА',4.4,GOLD,True)
    text(22,26,'Размеры приняты по аналогии. Обмеры и проектная документация отсутствуют.',3.7)
    text(22,17,'Линейные размеры в мм. Высотные отметки в м. Условный ноль — верх нижнего настила.',3.5)
    for x,k,v in [(299,'Обозначение','КУ-02–УЧ–КМ.ТХ'),(460,'Масштаб',scale),(525,'Лист',n),(557,'Листов',6)]:
        text(x,37,k,3.4,BLUE);text(x,23,v,6,INK,True)
    text(299,15,'Рев. 01    /    Ось BIM    /    Трек 2',3.2)


def grid(xs,ys,ox,oy,scale=50):
    for i,x in enumerate(xs):
        a=ox+x/scale
        c.setDash([6,1,1,1]);line((a,oy-30),(a,oy+ys[-1]/scale+12),LIGHT,.2);c.setDash()
        badge(a,oy-36,i+1)
        if i: dim((ox+xs[i-1]/scale,oy-14),(a,oy-14),x-xs[i-1])
    dim((ox,oy-25),(ox+xs[-1]/scale,oy-25),xs[-1])
    for i,y in enumerate(ys):
        b=oy+y/scale
        c.setDash([6,1,1,1]);line((ox-30,b),(ox+xs[-1]/scale+10,b),LIGHT,.2);c.setDash()
        badge(ox-36,b,'АБВГ'[i])
        if i: dim((ox-13,oy+ys[i-1]/scale),(ox-13,b),y-ys[i-1])
    dim((ox-25,oy),(ox-25,oy+ys[-1]/scale),ys[-1])


def member(a,b,w,role):
    col=TEAL if role=='pipe' else GOLD if role in ('post','rail') else BLUE
    fill={'pipe':'#c6e8df','deck':'#f0f4f6','landing':'#e3eaee','tread':'#dae5ed',
          'column':'#497da0','rail':'#f3bf6b','beam':'#c1d5e4'}.get(role,'#dbe6ed')
    if math.dist(a,b)<.01:
        c.setLineWidth(.35);c.setStrokeColor(HexColor(col));c.setFillColor(HexColor(fill))
        c.circle(*a,w/2,fill=1)
        return
    c.saveState();c.translate(*a)
    c.rotate(math.degrees(math.atan2(b[1]-a[1],b[0]-a[0])))
    length=math.dist(a,b)
    rect(0,-w/2,length,w,fill,col,.28 if role!='rail' else .18)
    if role=='pipe':
        c.setDash([4,1,1,1]);line((-2,0),(length+2,0),col,.18);c.setDash()
    if role in ('deck','landing'):
        for j in range(1,int(length/4)):
            line((j*4,-w/2),(j*4,w/2),LIGHT,.09)
    c.restoreState()


def sidebar(parts,extra):
    text(453,346,'СОСТАВ ЛИСТА',4,BLUE,True)
    counts=Counter(p['kind'] for p in parts)
    y=333
    for role,n in counts.items():
        text(453,y,ROLES[role],3.7);text(566,y,n,3.7,INK,True,True)
        line((453,y-3),(575,y-3),LIGHT,.14);y-=10
    text(453,199,'ПРИМЕЧАНИЯ',4,BLUE,True)
    for i,note in enumerate(extra):
        text(453,186-8*i,note,3.5)
    for j,(role,color) in enumerate([('Каркас и связи',BLUE),('Трубопроводы',TEAL),('Ограждения',GOLD)]):
        line((454,92-11*j),(466,92-11*j),color,1.6);text(472,91-11*j,role,3.6)


def plan(n,floor,parts):
    frame(n,f'План на отм. +{floor/1000:.3f}', 'Расположение элементов площадки и трубных трасс' if floor<9600 else 'Схема верхних балок. Кровля не предусмотрена.')
    ox,oy=68,127
    pos=lambda a:(ox+a[0]/50,oy+a[1]/50)
    grid(X,Y,ox,oy)
    order='deck landing base brace beam stringer tread rail column post saddle pipe'.split()
    for e in sorted(parts,key=lambda e:order.index(e['kind'])):
        a,b=pos(e['a']),pos(e['b'] or e['a'])
        if e['b']: member(a,b,e['width']/50,e['kind'])
        else:
            w,d=e['width']/50,e['depth']/50
            rect(a[0]-w/2,a[1]-d/2,w,d,GOLD if e['kind']=='post' else BLUE)
        if e['kind']=='pipe':
            if a[1]==b[1]:
                text(a[0]+32,a[1]+4.5,f"Ø{e['width']}   +{e['level']/1000:.3f}",3.5,TEAL,True)
            else:
                x,y=b
                line((x,y),(x,y+4),TEAL)
                text(x,y+6,'Ø'+str(e['width']),3.4,TEAL,True,True)
                text(x,y+11,f"+{e['level']/1000:.3f}",3.3,TEAL,False,True)
    if floor<6400:
        for i,y in enumerate((900,2100)):
            a,b=(205,246) if i==0 else (246,205)
            yy=oy+y/50
            line((a,yy),(b,yy),INK,.55)
            for s in (-1,1):line((b,yy),(b+(4 if i else -4),yy+s*1.6),INK,.55)
        text(301,151,'ЛМ-1   /   см. лист 06',3.5,BLUE,True)
    if floor==0:
        text(120,119,'Вход',3.5,center=True)
    if floor!=3200 and floor!=9600:
        dim((284,345),(322,345),1900);dim((322,345),(356,345),1700);dim((356,345),(376,345),1000)
        for x in (284,322,356,376):line((x,339),(x,348),INK,.18)
    text(68,62,'1:50    /    100 мм на листе = 5 м на объекте',3.5,BLUE)
    for i in range(5):rect(284+i*20,64,20,2,INK if i%2==0 else '#ffffff')
    text(284,58,'0',3);text(384,58,'5 м',3,center=True)
    sidebar(parts,['Сетка осей общая для всех планов.','Начало координат — пересечение 1/А.',
                   'Сечения и отметки — по слоям DXF.', 'Привязки трасс даны по оси трубы.',
                   'Высоты балок см. на листе 05.', 'Лестничный узел см. на листе 06.',
                   'Марки и размеры условные.'])
    c.showPage()


def elevation(parts):
    frame(5,'Вид со стороны оси А','Ортогональная проекция вдоль оси Y. Показаны элементы разной глубины.')
    ox,oy=58,107
    for i,x in enumerate(X):
        a=ox+x/50
        line((a,oy-22),(a,oy+210),LIGHT,.17)
        badge(a,oy-28,i+1)
        if i:dim((ox+X[i-1]/50,oy-17),(a,oy-17),x-X[i-1])
    for z in [0,3200,6400,9600]:
        y=oy+z/50
        line((30,y),(430,y),LIGHT,.22)
        text(402,y+2,f'+{z/1000:.3f}',3.7,BLUE,True)
    for e in sorted(parts,key=lambda v:-v['a'][1]):
        a,b=e['a'],e['b'] or e['a']
        z=e['level']
        if a[0]==b[0] and e['rise']==0 and e['kind']!='pipe':continue
        member((ox+a[0]/50,oy+z/50),(ox+b[0]/50,oy+(z+e['rise'])/50),
               (e['depth'] if e['b'] else e['width'])/50,e['kind'])
    for z in (0,3200,6400):
        dim((37,oy+z/50),(37,oy+(z+3200)/50),3200)
    sidebar(parts,['Шаг по высоте — 3200 мм.','Колонны 260 × 300 и 240 × 280 мм.',
                   'Балки 180 × 300 мм.','Полки и стенка приняты по 10 мм.',
                   'Верх настила на отметке яруса.','Балка расположена под настилом.',
                   'Связи 110 × 110 мм показаны условно.','Стыки и узлы крепления не рассчитаны.'])
    c.showPage()


def stairs(parts):
    frame(6,'ЛМ-1   /   Разрез по маршам','Два встречных марша. Проекция по X, развёртка высот. Повторить между уровнями +3.200 и +6.400.', '1:20')
    ox,oy=87,112
    for z in [0,1600,3200,4300]:
        y=oy+z/20;line((45,y),(408,y),LIGHT,.2);text(365,y+2,f'+{z/1000:.3f}',4,BLUE,True)
    for z,x,x1 in [(0,5400,6600),(1600,9200,10400),(3200,5400,6600)]:
        member((ox+(x-5400)/20,oy+z/20-1.5),(ox+(x1-5400)/20,oy+z/20-1.5),3,'landing')
    for e in parts:
        if e['kind'] not in ('tread','rail','stringer','post') or not (6600<=e['a'][0]<=9200 and e['a'][1] in (900,2100,1430,1570)):continue
        if e['kind']=='post' and e['rise']!=1100:continue
        a,b=e['a'],e['b'] or e['a']
        z=e['level']
        member((ox+(a[0]-5400)/20,oy+z/20),(ox+(b[0]-5400)/20,oy+(z+e['rise'])/20),
               e['depth']/20,e['kind'])
    for x,val in [(87,1200),(147,2600),(277,1200)]:dim((x,89),(x+val/20,89),val)
    dim((87,75),(337,75),5000)
    for z in [0,1600]:dim((63,oy+z/20),(63,oy+(z+1600)/20),1600)
    dim((63,272),(63,327),1100)
    sidebar([p for p in parts if p['kind'] in ('tread','landing','stringer')],
            ['Ведомость для одной пары маршей.','На один марш — 10 подъёмов по 160.',
             '9 проступей на длине 2600 мм.','Ширина ступени — 1060 мм.','Косоуры 80 × 150 мм.',
             'Промежуточная площадка 1200 × 2400.','Отметки площадок +1.600 и +4.800.',
             'Поручень на высоте 1100 мм.','Схема не является расчётом лестницы.'])
    c.showPage()


if __name__=='__main__':
    for name,file in [('normal','Arial'),('bold','Arial Bold')]:
        pdfmetrics.registerFont(TTFont(name,str(Path(os.getenv('FONT_DIR','/System/Library/Fonts/Supplemental'))/(file+'.ttf'))))
    c=Canvas(str(OUT/'KU02.pdf'),pagesize=(594*mm,420*mm))
    c.setTitle('КУ-02 · Учебный комплект КМ и ТХ')
    doc=drawing((OUT/'KU02.dxf').read_bytes())
    for i,z in enumerate(doc['floors'],1):
        plan(i,z,[e for e in doc['elements'] if e['floor']==z])
    elevation(doc['elements'])
    stairs([e for e in doc['elements'] if e['floor']==0])
    c.save()
