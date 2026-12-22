"""Synthetic industrial training drawings. No scan-derived dimensions."""
import math
from pathlib import Path
import ezdxf

OUT = Path(__file__).parent / "drawings"
X = [0,5400,10800,16800]
Y = [0,3000,6000,9000]
LEVELS = [0,3200,6400,9600]
COLORS = dict(column=5,beam=5,brace=4,deck=8,rail=30,post=30,landing=8,tread=7,
              stringer=4,pipe=3,base=8,saddle=6)


def make():
    doc = ezdxf.new('R2010',setup=True,units=4)
    model = doc.modelspace()
    for name,color in [('NOTE',7),('AXIS',8),('OUTLINE',9)]:
        doc.layers.add(name,color=color)
    posts=set()

    def part(role,a,b,z,w,d,rise=0):
        name=f'{"TX" if role=="pipe" else "KM"}_{role.upper()}_{w}x{d}_Z{z}_R{rise}'
        if name not in doc.layers:
            doc.layers.add(name,color=COLORS[role])
        attrs={'layer':name}
        if b is None:
            block.add_circle(a,w/2,dxfattribs=attrs)
        else:
            block.add_line(a,b,dxfattribs=attrs)
            if role in ('deck','landing','tread'):
                x,y=a
                block.add_lwpolyline([(x,y-w/2),(b[0],y-w/2),(b[0],y+w/2),(x,y+w/2)],
                                     close=True,dxfattribs={'layer':'OUTLINE'})

    def plate(x,y,x1,y1,z,role='deck',t=60):
        part(role,(x,(y+y1)/2),(x1,(y+y1)/2),z-t//2,y1-y,t)

    def guard(a,b,z,rise=0):
        for h in (550,1100):
            part('rail',a,b,z+h,42,42,rise)
        n=math.ceil(math.dist(a,b)/1400)
        for j in range(n+1):
            p=tuple(round(x+(y-x)*j/n) for x,y in zip(a,b))
            bottom=z+round(rise*j/n)
            if (p,bottom) not in posts:
                posts.add((p,bottom))
                part('post',p,None,bottom,45,45,1100)

    def beam(a,b,z):
        part('beam',a,b,z-210,180,300)

    def note(x,y,label,h=160):
        block.add_text(label,height=h,dxfattribs={'layer':'NOTE'}).set_placement((x,y))

    for floor in LEVELS:
        block=doc.blocks.new(f'PLAN_{floor}')
        off=(floor//3200*23000,0)
        model.add_blockref(block.name,off)
        note(-1000,11100,f'KU-02   /   PLAN   +{floor/1000:.3f}   /   mm   /   STUDY ONLY',300)
        for i,x in enumerate(X):
            block.add_line((x,-850),(x,9600),dxfattribs={'layer':'AXIS','linetype':'CENTER'})
            note(x-65,-1150,str(i+1),230)
        for i,y in enumerate(Y):
            block.add_line((-800,y),(17600,y),dxfattribs={'layer':'AXIS','linetype':'CENTER'})
            note(-1150,y-70,'ABCD'[i],230)
        for x0,x1 in zip(X,X[1:]):
            model.add_linear_dim(base=(off[0],-1700),p1=(off[0]+x0,0),p2=(off[0]+x1,0),
                                 override={'dimtxt':150,'dimasz':110,'dimscale':1}).render()
        for y0,y1 in zip(Y,Y[1:]):
            model.add_linear_dim(base=(off[0]-1700,0),p1=(off[0],y0),p2=(off[0],y1),angle=90,
                                 override={'dimtxt':150,'dimasz':110,'dimscale':1}).render()
        z=floor
        if z==9600:
            for y in (0,2000,4000,6000):
                for a,b in zip(X[:2],X[1:3]):
                    beam((a,y),(b,y),z)
            for x in X[:3]:
                beam((x,0),(x,6000),z)
            continue
        if z==0:
            for x,y in [(x,y) for x in X[:3] for y in (0,6000)]+[(10800,3000),(10800,9000),(16800,3000),(16800,9000)]:
                part('base',(x,y),None,-420,500,500,150)
        for x in X[:3]:
            for y in (0,6000):
                part('column',(x,y),None,z-270,260,300,3200)
        if z<6400:
            for x in (10800,16800):
                for y in (3000,9000):
                    part('column',(x,y),None,z-270,240,280,3200)
            for a,b in [((0,6000),(5400,6000)),((16800,3000),(16800,9000))]:
                part('brace',a,b,z,110,110,2930)
                part('brace',b,a,z,110,110,2930)
        for y in (0,3000,6000):
            beam((0,y),(5400,y),z)
            beam((5400,y),(10800,y),z)
        for x in X[:3]:
            beam((x,0),(x,6000),z)
        plate(0,0,5400,3000,z)
        plate(0,3000,10800,6000,z)
        # Keep a clear opening for the flights at both elevated levels.
        if z==0:
            plate(5400,0,10800,3000,z)
        else:
            plate(5400,0,6600,3000,z,'landing')
            plate(6600,0,10800,300,z)
            plate(6600,2700,10800,3000,z)
            plate(10400,300,10800,2700,z)
            guard((6600,2700),(10400,2700),z)
            guard((10400,2700),(10400,300),z)
        for a,b in [((0,0),(10800,0)),((0,0),(0,6000)),((0,6000),(10800,6000)),((10800,0),(10800,3000))]:
            if z==0 and a==(0,0) and b==(10800,0):
                guard(a,(2000,0),z);guard((3400,0),b,z)
            else:
                guard(a,b,z)
        if z!=3200:
            for y in Y[1:]:
                beam((10800,y),(16800,y),z)
            for x in X[2:]:
                # The main span already runs along X=10800 from Y=0 to 6000.
                beam((x,6000 if x == 10800 else 3000),(x,9000),z)
            for y in (3000,6000):
                plate(10800,y,16800,y+3000,z)
            for a,b in [((10800,3000),(16800,3000)),((16800,3000),(16800,9000)),
                        ((16800,9000),(10800,9000)),((10800,9000),(10800,6000))]:
                guard(a,b,z)
        else:
            guard((10800,3000),(10800,6000),z)
        if z<6400:
            plate(9200,300,10400,2700,z+1600,'landing')
            guard((10400,300),(10400,2700),z+1600)
            for y in (300,2700):
                guard((9200,y),(10400,y),z+1600)
            for x in (6600,9200,10400):
                for y in (300,2700):
                    part('post',(x,y),None,z-60,120,120,3200)
            for x0,x1,y,h in [(6600,9200,900,z),(9200,6600,2100,z+1600)]:
                for j in range(9):
                    ends=sorted([x0+round((x1-x0)*k/9) for k in (j,j+1)])
                    plate(ends[0],y-530,ends[1],y+530,h+160*(j+1),'tread',40)
                for side in (-1,1):
                    a,b=(x0,y+side*530),(x1,y+side*530)
                    part('stringer',a,b,h-80,80,150,1600)
                    guard(a,b,h,1600)
        for y,diam,h in [(4350,325,1450),(5100,219,1350)]:
            part('pipe',(-650,y),(10500,y),z+h,diam,diam)
            for x in (900,4800,9400):
                part('saddle',(x,y),None,z,120,120,h-diam//2)
            note(300,y+240,f'D{diam}  +{(z+h)/1000:.3f}')
        if z!=3200:
            for x,diam,h in [(12700,426,1610),(14400,219,1320),(15400,159,930)]:
                part('pipe',(x,3450),(x,9600),z+h,diam,diam)
                for y in (3900,6200,8550):
                    part('saddle',(x,y),None,z,130,130,h-diam//2)
                note(x-250,9780,f'D{diam}')
    return doc


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    make().saveas(OUT/'KU02.dxf')
