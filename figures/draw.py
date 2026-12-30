"""Redraw the five vector figures at publication size with Python 3 and ReportLab 4."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import json, reportlab
ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'data.json').read_text())
for f,name in [('r','Vera'),('b','VeraBd')]:
    pm.registerFont(TTFont(f,str(Path(reportlab.__file__).parent/'fonts'/(name+'.ttf'))))
ink='#15283C'; grey='#43566A'; grid='#D3DEE6'; teal='#006F64'; blue='#225D9E'
amber='#AF510A'; red='#B33437'; light='#E5F3F0'; pale='#EAF1FA'; white='#FFFFFF'
def start(file,h):
    global c,H
    H=h
    c=canvas.Canvas(str(ROOT/(file+'.pdf')),pagesize=(504,h),invariant=1,initialFontName="r")
    c.setAuthor("Yang Xu and Hui Ma")
    c.setTitle(file.replace('-',' ').title())
def end():
    c.showPage()
    c.save()
def txt(x,y,s,size=7.6,col=ink,align='l',bold=False):
    f='b' if bold else 'r'
    w=pm.stringWidth(str(s),f,size)
    x=x-{'l':0,'r':1,'c':.5}[align]*w
    assert x>=-.5 and x+w<=504.5 and y<=H-1,(x,y,s,w)
    c.setFillColor(HexColor(col)); c.setFont(f,size)
    c.drawString(x,H-y,str(s))
def line(x,y,u,v,col=grid,w=.55,dash=None):
    c.setStrokeColor(HexColor(col)); c.setLineWidth(w)
    c.setDash(dash or []); c.line(x,H-y,u,H-v)
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col)); c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def dot(x,y,col,kind=0,r=2.35):
    c.setFillColor(HexColor(col))
    if kind==0:c.circle(x,H-y,r,stroke=0,fill=1)
    if kind==1:rect(x-r*.9,y-r*.9,r*1.8,r*1.8,col)
    if kind==2:
        p=c.beginPath(); p.moveTo(x,H-y+1.25*r)
        for i,j in [(1.15,0),(0,-1.25),(-1.15,0)]:p.lineTo(x+i*r,H-y+j*r)
        p.close(); c.drawPath(p,fill=1,stroke=0)
    if kind==3:
        line(x-r,y-r,x+r,y+r,col,1.4);line(x-r,y+r,x+r,y-r,col,1.4)
def err(x,y,d,col,horizontal=False):
    if horizontal:
        line(x-d,y,x+d,y,col,.8)
        for a in (x-d,x+d):line(a,y-2,a,y+2,col,.75)
    else:
        line(x,y-d,x,y+d,col,.75)
        for a in (y-d,y+d):line(x-2,a,x+2,a,col,.75)
def title(x,s): txt(x,8,s,8.6,ink,bold=True)
def legend(x,y,s,col,k=0):
    line(x,y-2.5,x+12,y-2.5,col,1.1,[3,2] if k==1 else None)
    dot(x+6,y-2.5,col,k,2.0); txt(x+16,y,s,7.25,grey)
def axes(x,y,w,h,xmax,ymin,ymax,xt,yt,caption,suffix=''):
    X=lambda a:x+a*w/xmax
    Y=lambda b:y+h-(b-ymin)*h/(ymax-ymin)
    for a in yt:
        line(x,Y(a),x+w,Y(a));txt(x-5,Y(a)+2.4,f'{a}'+suffix,7.15,grey,'r')
    for a in xt:
        txt(X(a),y+h+10,str(a),7.2,grey,'c')
    line(x,y+h,x+w,y+h,grey)
    txt(x+w/2,y+h+22,caption,7.6,grey,'c')
    return X,Y
def curve(X,Y,xs,vals,col,k,off=0):
    pts=[(X(x)+off,Y(v),abs(Y(v)-Y(v+s))) for x,(v,s) in zip(xs,vals)]
    for (x,y,_),(a,b,_) in zip(pts,pts[1:]):
        line(x,y,a,b,col,1.4,[[ ],[4,2],[1.5,1.7]][k])
    for x,y,d in pts:
        err(x,y,d,col);dot(x,y,col,k)
def motivation():
    start('motivation',146)
    title(0,'(a)  Cached tokens (%)')
    title(158,'(b)  First token (ms)')
    title(323,'(c)  Label accuracy (%)')
    xs=[0,10,30,50]
    X,Y=axes(20,32,122,89,50,50,100,xs,[50,60,70,80,90,100],'Rows updated (%)')
    curve(X,Y,xs,zip(*D['apc']),blue,0)
    txt(3,22,'In-place rebuild',7.5,blue,bold=True)
    txt(25,45,'88.95%',7.4,blue,bold=True)
    txt(137,116,'59.43%',7.4,blue,'r',True)
    X,Y=axes(182,32,122,89,50,0,270,xs,[0,60,120,180,240],'Rows updated (%)')
    for k,(key,col) in enumerate([('median',amber),('mean',blue)]):
        legend(163+74*k,22,key.title(),col,k)
        curve(X,Y,xs,zip(*D[key]),col,k,-2 if k else 1)
    txt(193,55,'9.94× median',7.6,amber,bold=True)
    xs=[0,20,40]
    X,Y=axes(344,32,151,89,40,50,100,xs,[50,60,70,80,90,100],'Rows affected (%)')
    for k,(key,lab,col,xx) in enumerate([('clean_rebuild','Rebuild',grey,323),('additive','Add',blue,385),('destructive','Override',amber,431)]):
        legend(xx,22,lab,col,k)
        curve(X,Y,xs,zip(*D[key]),col,k,[-3,1,5][k])
    txt(494,115,'60.53%',7.5,amber,'r',True)
    end()
def architecture():
    """Algorithm 1 on a cohort miss, followed by an illustrative four-read trace."""
    start('architecture',194)
    mint='#DDF2EC'; peach='#FFF0DC'; amber_edge='#D89142'
    def arrow(pts,col=grey,dash=False):
        for (x,y),(a,b) in zip(pts,pts[1:]):
            line(x,y,a,b,col,1.05,[2.6,1.7] if dash else None)
        (u,v),(x,y)=pts[-2:]
        dx=(x>u)-(x<u); dy=(y>v)-(y<v)
        p=c.beginPath(); p.moveTo(x,H-y)
        for d in (-2.4,2.4):
            p.lineTo(x-4.7*dx+d*dy,H-y+4.7*dy+d*dx)
        p.close(); c.setFillColor(HexColor(col)); c.drawPath(p,stroke=0,fill=1)
    def box(x,y,w,h,fill,border,weight=.65):
        c.setStrokeColor(HexColor(border)); c.setFillColor(HexColor(fill))
        c.setLineWidth(weight); c.setDash([])
        c.roundRect(x,H-y-h,w,h,2,stroke=1,fill=1)
    def node(x,y,w,name,note,col=blue,bg=pale):
        box(x,y,w,26,bg,col)
        txt(x+w/2,y+10.6,name,7.7,col,'c',True)
        txt(x+w/2,y+21,note,7.05,ink,'c')
    def mathlabel(x,y,v,sub,col=ink,size=7.65):
        txt(x,y,v,size,col,'l',True)
        txt(x+pm.stringWidth(v,'b',size)+.12,y+1.8,sub,size*.73,col,'l',True)

    title(0,'(a)  Cross-template reuse in LineageCache-IVM')
    c.saveState()
    c.translate(0,-13)
    arrow([(40,16.4),(40,5.5),(270,5.5),(270,16.4)],blue)
    rect(87,-.2,136,11,white)
    txt(155,8,'Membership and ordering keys',7.3,blue,'c',True)
    node(.5,17,78,'SQL snapshot','Rows + versions')
    node(96,17,93,'Shared row store','Check tuple versions')
    node(231,17,78,'CPU assembly','Flags, counts, top K')
    arrow([(79,30),(95,30)],blue)
    arrow([(189.5,30),(230,30)],teal)
    txt(210,25.8,'Cached',7.25,teal,'c',True)
    txt(210,39,'labels',7.15,teal,'c')

    node(96,69,93,'PrefixBatch-IVM','vLLM + APC',amber,peach)
    arrow([(158,43.6),(158,68.3)],amber)
    txt(163,58.8,'Misses',7.2,amber,'l',True)
    arrow([(107,68.5),(107,43.6)],teal,True)
    txt(102,54,'Guarded',7.1,teal,'r',True)
    txt(102,63,'writeback',7.1,teal,'r',True)
    arrow([(189.5,82),(243,82),(243,43.6)],amber)
    txt(216,77.5,'New labels',7.15,amber,'c',True)
    arrow([(285,43.6),(285,69.5)],blue)
    box(261,70,48,24,blue,blue)
    txt(285,84.5,'Answer',7.6,white,'c',True)
    arrow([(35,67),(35,43.6)],grey)
    txt(35,77,'SQL writes',7.5,ink,'c',True)
    txt(35,88,'Advance epochs',7.1,grey,'c')

    # A filled cell is a hit, an outlined cell a model input. Dashes are absent rows.
    line(0,102,309,102,grid,.7)
    txt(1,114,'Read',7.5,ink,'l',True)
    def chip(x,y,ch,hit):
        if hit:
            rect(x,y,17,12,teal); color=white
        else:
            box(x+.35,y+.35,16.3,11.3,peach,amber_edge,.7); color=amber
        if ch:txt(x+8.5,y+8.7,ch,7.65,color,'c',True)
    for x,s,hit in [(105,'Reuse',True),(163,'Infer',False)]:
        if hit:rect(x,106.6,10,8,teal)
        else:box(x,106.6,10,8,peach,amber_edge,.7)
        txt(x+14,114,s,7.2,ink,'l',True)
    txt(221,114,'GPU work',7.35,ink,'l',True)
    reads=[('A','cold','abcd','abcd','Classify four rows'),
           ('B','next','bcde','e','Classify e'),
           ('A','after an edit to c','abcd','c','Refresh c'),
           ('B','again','bcde','','No inference')]
    for i,(q,event,rows,miss,work) in enumerate(reads):
        y=126+15.5*i
        mathlabel(1,y+2.3,'Q',q)
        txt(18,y+2.3,event,7.35,grey)
        for j,v in enumerate('abcde'):
            x=105+21*j
            if v in rows:chip(x,y-6,v,v not in miss)
            else:line(x+6,y,x+11,y,'#A9B7C5',.7)
        txt(221,y+2.5,work,7.25,teal if not miss else ink,'l',not miss)

    c.restoreState()

    # The waiting reader and the current cache entry have separate lifetimes.
    line(318,.7,318,192,grid,.8)
    title(327,'(b)  A commit during inference')
    def inline(x,y,label,size,col,bold=True):
        # Underscores introduce a one-character subscript, as in the paper.
        import re
        fs = 'b' if bold else 'r'
        runs = [(part.lstrip('_'),size*.75 if part.startswith('_') else size,
                 1.8 if part.startswith('_') else 0) for part in re.split('(_[0-9])',label) if part]
        x -= sum(pm.stringWidth(part,fs,sz) for part,sz,_ in runs)/2
        for part,sz,dy in runs:
            txt(x,y+dy,part,sz,col,'l',bold)
            x+=pm.stringWidth(part,fs,sz)
    for x,name in [(365,'Reader Q_1'),(420,'Writer'),(476,'Reader Q_2')]:
        inline(x,24,name,7.3,ink)
        line(x,28,x,145,grid,.75,[2,2])
    for i,y in enumerate([39,64,89,114,139]):
        line(342,y,503,y,grid,.55)
        mathlabel(327,y+2.2,'t',str(i+1),grey,7.45)
    def event(x,y,w,lab,col,bg):
        rect(x,y-7.6,w,15.2,bg)
        inline(x+w/2,y+2.4,lab,7.15,col)
    event(341,39,57,'Read at e_1',blue,pale)
    rect(341,46.6,48,59.8,'#F4F7FB')
    txt(365,73,'Infer',7.25,blue,'c')
    inline(365,83,'at e_1',7.25,blue,False)
    event(393,64,54,'Commit e_2',amber,peach)
    event(439,89,65,'Publish e_2',teal,light)
    event(341,114,68,'Return e_1',blue,pale)
    event(413,114,91,'Reject e_1 writeback',red,'#FCECEE')
    event(341,139,163,'Q_3 reuses e_2 without inference',teal,light)
    line(327,155,504,155,grid,.7)
    stats=D['publication']
    txt(327,167,'Experiment 1',7.45,ink,'l',True)
    txt(503,167,'LC-IVM, b = 4',7.35,grey,'r')
    txt(327,179,'Row writes blocked per run',7.1,grey)
    txt(503,179,'%.2f ± %.2f'%tuple(stats[0]),7.5,teal,'r',True)
    txt(327,191,'Stale overwrites observed',7.1,grey)
    txt(503,191,'%d'%stats[1][0],7.5,teal,'r',True)
    end()


def frontier():
    start('frontier',180)
    title(0,'(a)  High cache pressure')
    title(308,'(b)  Fixed concurrency, b = 4')
    line(298,0,298,176,grid,.8)
    txt(128,24,'Reads/s',7.6,grey,'c',True);txt(240,24,'Accuracy (%)',7.6,grey,'c',True)
    X=lambda v:81+v*21.4
    Y=lambda v:193+(v-88)*13.5
    for i in [0,1]:
        rect(0,30+12*i,290,12,light if not i else pale)
    for fn,gridvals in [(X,[0,1,2,3,4]),(Y,[88,90,92,94])]:
        for v in gridvals:
            line(fn(v),30,fn(v),156)
            txt(fn(v),167,v,7.2,grey,'c')
    line(0,104,290,104,grey,.5,[2,2])
    labels=['LC-IVM (4)','LC-IVM (1)','Template-Col','Template-Full','Query-MVCC','Uncached-PB','SQL-plan','Template-Mono','Table flush','Mono-APC']
    for i,(label,((q,sq),(a,sa))) in enumerate(zip(labels,D['main'])):
        col=teal if i==0 else blue if i==1 else red if i==6 else grey if i<6 else amber
        k=0 if i<6 else 3 if i==6 else 1
        y=36+12*i+(6 if i>=6 else 0)
        txt(2,y+2.6,label,7.45,col,'l',i<2)
        for fn,v,sd in [(X,q,sq),(Y,a,sa)]:
            err(fn(v),y,fn(v+sd)-fn(v),col,True)
            dot(fn(v),y,col,k,2.3)
    txt(0,178,'Peak in flight',7.2,grey)
    for x,l,k,col in [(66,'16–18',0,grey),(116,'6',1,amber),(154,'6, unsafe',3,red)]:
        dot(x,175,col,k)
        txt(x+7,178,l,7.3,col)
    for i,(lab,col) in enumerate([('High pressure',blue),('Low pressure',teal)]):
        rect(309+116*i,18,9,6,col)
        txt(322+116*i,24,lab,7.2,col)
    X=lambda v:352+v*32
    for v in range(5):
        line(X(v),32,X(v),135)
        txt(X(v),146,str(v)+'×',7.2,grey,'c')
    for i,lab in enumerate(['Neither','APC','IVM','Both']):
        y=44+i*26
        txt(308,y+2,lab,7.45,ink,'l',i==3)
        for j,col in enumerate([blue,teal]):
            val,d=D['fact'][j][i]
            u=y-4.5+9*j
            rect(352,u-3.4,X(val)-352,6.8,col)
            if d:err(X(val),u,d*32,ink,True)
            if i:
                if val>3.9:txt(X(val)-8,u+2.5,f'{val:.3f}',7.05,white,'r',True)
                else:txt(X(val)+d*32+3,u+2.5,f'{val:.3f}',7.15,col)
    txt(308,162,'Speedup over both mechanisms off',7.5,grey)
    txt(308,176,'Peak in flight = 12 in all four cells',7.5,grey)
    end()
def bounds():
    start('boundaries',161)
    title(0,'(a)  Speedup as the write rate increases')
    title(256,'(b)  Speedup by access pattern')
    X,Y=axes(21,35,208,95,35,.8,4.8,[0,10,20,35],[1,2,3,4],'Target writes per 100 reads','×')
    line(21,Y(1),229,Y(1),grey,.7,[2,2])
    for k,(x,s,col) in enumerate([(1,'Uncached-PB',teal),(81,'Query-MVCC',blue),(157,'Template-Full',amber)]):
        legend(x,23,s,col,k)
        curve(X,Y,[0,10,20,35],D['sweep'][k],col,k,1 if k==2 else -1 if k==1 else 0)
    txt(227,Y(2.574)+12,'2.574×',7.7,blue,'r',True)
    txt(20,Y(1.341)-8,'1.341×',7.6,blue,'l',True)
    line(244,0,244,158)
    for j,s in enumerate(['Hot sets','Zipf','Low overlap']):
        t = f"{D['repeat_fraction'][j]:.2%}"
        x=357+j*57
        txt(x,24,s,7.15,grey,'c',True);txt(x,35,t,7.2,grey,'c')
    txt(256,24,'Baseline',7.4,grey,'l',True)
    txt(256,35,'Repeat visits',7.2,grey)
    for i,(k,col) in enumerate([('Mono-APC',grey),('Uncached-PB',teal),('Query-MVCC',blue),('Template-Col',amber)]):
        y=52+23*i
        line(256,y-11,503,y-11)
        txt(256,y+2,k,7.5,col,'l',i==3)
        for j,(v,sd) in enumerate(D['overlap'][i]):
            x=357+j*57
            txt(x,y+1,f'{v:.3f}×',7.6,col,'c',True)
            txt(x,y+9.2,f'±{sd:.3f}',7.05,grey,'c')
    line(256,133,503,133)
    txt(256,146,'All ratios use the same LC-IVM configuration (b = 4).',7.25,grey)
    txt(256,158,'Values above 1× favor LC-IVM.',7.25,grey)
    end()
def trace_evidence():
    start('evidence',132)
    title(0,'(a)  Inference calls by seed')
    title(276,'(b)  Label accuracy by corpus')
    line(265,0,265,130)
    neutral='#CAD8E5'
    rect(0,17,10,6,neutral)
    txt(14,23,'First occurrence',7.3,grey)
    for x,col in [(88,blue),(94,teal)]:rect(x,17,6,6,col)
    txt(104,23,'Repeat',7.3,grey)
    txt(219,23,'Calls',7.2,grey,'r',True)
    txt(254,23,'Repeats',7.2,grey,'r',True)
    x0=80
    scale=.102
    for i,series in enumerate(D['repeat_calls']):
        y=36+i*30
        txt(0,y+8,str(42+i),7.65,ink,'l',True)
        for j,(label,col) in enumerate([('Template-Col',blue),('LC-IVM',teal)]):
            cy=y+j*11
            total,extra=series[j]
            txt(20,cy+2.6,label,7.25,col,'l',j==1)
            w=(total-extra)*scale
            rect(x0,cy-3.5,w,7,neutral)
            rect(x0+w,cy-3.5,extra*scale,7,col)
            txt(219,cy+2.6,f'{total:,}',7.45,ink,'r')
            txt(254,cy+2.6,str(extra),7.6,col,'r',True)
        line(0,y+20,255,y+20)
    txt(0,129,'Repeat calls across runs',7.4,grey)
    txt(254,129,'1,204 to 131   (−89.12%)',7.65,teal,'r',True)

    x0=337
    X=lambda v:x0+(v-84)*11
    for v in (84,86,88,90,92,94):
        line(X(v),30,X(v),103)
        txt(X(v),22,f'{v}%',7.1,grey,'c')
    txt(503,22,'Mean',7.25,grey,'r',True)
    for i,(base,lc,delta) in enumerate(D['corpora']):
        y=33+41*i
        txt(276,y,['FEVER','MultiNLI'][i],7.6,ink,'l',True)
        for j,((v,sd),label,col) in enumerate([(base,'Mono-APC',grey),(lc,'LC-IVM',teal)]):
            yy=y+10+12*j
            txt(282,yy+2.6,label,7.3,col,'l',j==1)
            dot(X(v),yy,col,1-j,2.6)
            err(X(v),yy,sd*11,col,True)
            txt(503,yy+2.6,f'{v:.2f}%',7.45,col,'r',j==1)
        if i==0:line(276,y+30,503,y+30)
    line(276,116,503,116)
    txt(276,129,'Change (pp)',7.3,grey)
    txt(392,129,'FEVER  −0.25',7.45,ink,'r',True)
    txt(503,129,'MultiNLI  +7.01',7.45,teal,'r',True)
    end()


if __name__=='__main__':
    motivation(); architecture(); trace_evidence(); frontier(); bounds()
