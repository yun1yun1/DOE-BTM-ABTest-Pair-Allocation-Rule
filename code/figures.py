"""Build the paper's vector illustrations from the result tables, using TikZ."""
from pathlib import Path
import csv, math, json, itertools
from collections import Counter
from fractions import Fraction
import sympy as sp
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
def rows(name,where='results'):
    with (ROOT/where/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def start(height):
    global g
    g=[r'\begin{tikzpicture}[x=1pt,y=1pt,every node/.style={inner sep=0pt,outer sep=0pt,font=\sffamily\fontsize{9}{11}\selectfont,text=ink}]',
       fr'\path[use as bounding box] (0,0) rectangle (456,{height});']
def finish(name):
    g.append(r'\end{tikzpicture}')
    (OUT/(name+'.tikz')).write_text('\n'.join(g)+'\n')
def node(x,y,text,col='ink',anchor='center',bold=False,size=9):
    g.append(fr'\node[anchor={anchor},text={col}] at ({x:.3f},{y:.3f}) {{\fontsize{{{size}}}{{{size+1}}}\selectfont '+(r'\bfseries ' if bold else '')+str(text)+'};')
def line(x1,y1,x2,y2,col='grid',width=.5,style=''):
    g.append(fr'\draw[{col},line width={width}pt{style}] ({x1:.3f},{y1:.3f}) -- ({x2:.3f},{y2:.3f});')
def mark(x,y,col='sea',r=2.5,kind=0):
    if kind==0:g.append(fr'\filldraw[fill={col},draw=white,line width=0.4pt] ({x:.3f},{y:.3f}) circle ({r}pt);')
    if kind==1:g.append(fr'\filldraw[fill={col},draw=white,line width=0.4pt] ({x-r:.3f},{y-r:.3f}) rectangle ({x+r:.3f},{y+r:.3f});')
    if kind==2:g.append(fr'\draw[fill=white,draw={col},line width=1.1pt] ({x:.3f},{y:.3f}) circle ({r-.4}pt);')
def rect(x,y,dx,dy,c):
    g.append(fr'\fill[{c}] ({x:.3f},{y:.3f}) rectangle ({x+dx:.3f},{y+dy:.3f});')
def graph():
    # Compute all displayed design values in exact rational arithmetic.
    def v(extra):
        L=sp.zeros(4)
        for e in ['AB','BC','CD']*2+extra:
            i,j=map('ABCD'.index,e)
            d=sp.eye(4)[:,i]-sp.eye(4)[:,j]
            L+=d*d.T/4
        J=sp.ones(4)/4
        return ((L+J).inv()-J).trace()/4
    combos=[('AD','BC'),('AC','BD'),('AB','CD')]
    assert [v(list(c)) for c in combos]==[sp.Rational(19,28),sp.Rational(2,3),1]
    assert v(list(combos[0]))-v(list(combos[1]))==sp.Rational(1,84)
    start(139)
    node(63,126,'이전 응답',bold=True)
    node(229,126,'첫 질문 뒤',bold=True)
    node(383,126,'두 질문 뒤',bold=True)
    line(140,5,140,135)
    pos={'A':(31,93),'B':(95,93),'C':(95,45),'D':(31,45)}
    for p,q in ['AB','BC','CD']:
        line(*pos[p],*pos[q],'slate',1.25)
        node((pos[p][0]+pos[q][0])/2+(17 if p=='B' else 0),(pos[p][1]+pos[q][1])/2+(10 if p!='B' else 0),'1 대 1','slate',size=8)
    for label,(x,y) in pos.items():
        g.append(fr'\draw[draw=sea,fill=white,line width=1pt] ({x},{y}) circle (10pt);')
        node(x,y,label,'sea',bold=True,size=10)
    node(63,12,'세 쌍을 두 번씩 비교','slate',size=8.4)
    for j,(a,b) in enumerate(combos):
        y=97-36*j
        c1='sea' if j==0 else 'ink'
        c2='sea' if j==1 else 'ink'
        if j==0:rect(168,y-13,109,26,'mist')
        if j==1:rect(321,y-13,129,26,'mist')
        node(190,y,a,c1,bold=True,size=10)
        node(246,y,format(float(v([a])),'.3f'),c1)
        line(282,y,313,y,'slate',.8,',->')
        node(360,y,a+' + '+b,c2,bold=True,size=10)
        node(421,y,format(float(v([a,b])),'.3f'),c2)
    finish('fig01_choices')
def profile():
    start(160)
    data=rows('original_positions')
    colors=['sea','rust','slate']
    for j,key in enumerate(['A 기준','D 기준','무작위']):
        x=238+j*73
        mark(x,151,colors[j],3.2,j)
        node(x+8,151,key,colors[j],'west',True)
    node(3,151,'평균 순위 오차(등)',bold=True,anchor='west')
    X=lambda j:65+86*j
    Y=lambda z:30+(z-2)*30
    for tick in [2,3,4,5]:
        node(20,Y(tick),str(tick),'slate','east')
        line(28,Y(tick),445,Y(tick))
    for j in range(5):
        vals=[sum(float(row['mae']) for row in data if int(row['rule'])==rule and (int(row['rank'])-1)//10==j)/10 for rule in range(3)]
        node(X(j),11,f'{10*j+1}–{10*j+10}위','ink',bold=True)
        for rule in range(3):
            x=X(j)+(rule-1)*20
            y=Y(vals[rule])
            line(x,30,x,y,colors[rule]+'!38',1)
            mark(x,y,colors[rule],3.3,rule)
            node(x,y+10,format(vals[rule],'.2f'),colors[rule],size=7.7)
    finish('fig02_ranks')
def interaction():
    start(146)
    for j,(label,kind,lo,hi) in enumerate([('(가) 제품 10개','small',1.32,1.35),('(나) 제품 50개','factor',6.66,6.75)]):
        m=[r for r in rows(kind+'_scope') if r['metric']=='mae' and r['term'] in ('L0','L1')]
        a=j*234
        node(a+4,136,label,'ink','west',True,10)
        Y=lambda z:26+(z-lo)*88/(hi-lo)
        for t in range(4):
            v=lo+(hi-lo)*t/3
            node(a+26,Y(v),format(v,'.2f'),'slate','east',size=8)
            line(a+32,Y(v),a+211,Y(v))
        for k,z in enumerate(m):
            x=a+56;u=a+152
            p,q=Y(float(z['current'])),Y(float(z['plan']))
            col=['slate','sea'][k]
            line(x,p,u,q,col,1.5,',dashed' if not k else '')
            for w,y in [(x,p),(u,q)]:mark(w,y,col,3.3,k)
            node(x-5,p+(9 if k else -10),['최소 횟수 없음','최소 2회'][k],col,'west',True,8)
            if j or k==1:
                node(u+6,q+([0,0][k] if j else 8),format(float(z['estimate']),'+.4f'),col,'west',True,8.5)
            else:node(u+6,q-7,format(float(z['estimate']),'+.4f'),col,'west',True,8.5)
        node(a+56,8,'지금 물을 쌍만','ink')
        node(a+152,8,'남은 질문까지','ink')
    finish('fig03_interaction')

def switch():
    df=rows('switch_means')
    start(141)
    node(4,130,'A 기준으로 한 번 이상 질문을 고른 조사 수','ink','west',True,10)
    node(450,130,'각 조건에서 총 256회 조사','slate','east',False,8.5)
    for j,head in enumerate(['연결 직후','최소 5회','최소 10회','최소 15회']):
        node(136+89*j,105,head,'ink',bold=True)
    node(45,105,'편중도','slate')
    for i,group in enumerate((0,.5,1)):
        y=78-30*i
        node(48,y,fr'$\gamma_{{\mathrm{{testers}}}} = {group}$',bold=True,size=10)
        for j,h in enumerate((0,5,10,15)):
            z=next(r for r in df if int(r['h'])==h and float(r['gamma'])==group)
            n=round(float(z['active'])*256)
            x=136+89*j
            rect(x-43,y-14,86,28,'sea!'+str(5+round(95*n/256)))
            node(x,y,str(n),'white' if n>165 else 'ink',bold=True,size=11)
    finish('fig05_switch')
def response():
    grid=rows('surface_grid')
    dt={(int(v['b']),int(v['h'])):v for v in grid}
    start(171)
    node(4,160,'반응표면이 예측한 순위 오차(등)','ink','west',True,10)
    node(446,160,'진한 색일수록 작은 오차 · 전체 차이 '+format(max(float(v['predicted']) for v in grid)-min(float(v['predicted']) for v in grid),'.4f')+'등','slate','east',False,8.7)
    for i in range(5):
        y=135-23*i
        node(45,y,'$b='+str(i+1)+'$','ink','east',True,9.5)
        for j in range(11):
            r=dt[i+1,j+5]
            v=float(r['predicted']);x=73+j*35
            t=12+round(72*(max(float(row['predicted']) for row in grid)-v)/(max(float(row['predicted']) for row in grid)-min(float(row['predicted']) for row in grid) or 1))
            rect(x-17,y-11,34,22,'sea!'+str(t))
            node(x,y,format(v,'.3f'),'white' if t>57 else 'ink',bold=bool(r['observed']),size=8.3)
            if r['observed']:
                g.append(fr'\draw[draw=ink,line width=0.9pt] ({x-16.4},{y-10.3}) rectangle ({x+16.4},{y+10.3});')
    for j in range(11):node(73+j*35,25,j+5,'ink',bold=j in (0,5,10))
    node(245,8,'A 기준을 쓰기 전에 제품마다 채워야 할 최소 횟수 '+r'$\theta_{\mathrm{exp}}$','ink',size=9)
    finish('fig06_surface')
def resources():
    start(162)
    colors=['sea','rust','slate']
    for j,(kind,head,bound,step) in enumerate([('equal','(가) 총 3,000문항 · 아는 제품 11개',3.15,.10),('budget','(나) 총 600문항 · 아는 제품 5개',6.5,.2)]):
        df=rows(kind+'_means')
        xbase=234*j
        node(xbase+5,152,head,'ink','west',True,9.4)
        xp=lambda i:xbase+50+i*77
        yp=lambda v:42+(v-bound)*23/step
        for t in range(5):
            v=bound+t*step
            node(xbase+24,yp(v),format(v,'.2f'),'slate','east',size=8.0)
            line(xbase+30,yp(v),xbase+219,yp(v))
        for i,k in enumerate([100,150,300]):
            node(xp(i),25,f'{k}명','ink',bold=True)
        for c,col in enumerate(colors):
            pts=[(xp(i),yp(float(next(r['mae'] for r in df if int(r['C'])==c and int(r['people'])==k)))) for i,k in enumerate((100,150,300))]
            for w,z in zip(pts,pts[1:]):line(*w,*z,col,1.3,',dashed' if c==2 else '')
            for x,y in pts:mark(x,y,col,3.2,c)
    for j,key in enumerate(['A 기준','D 기준','무작위']):
        x=123+j*86
        mark(x,7,colors[j],3.1,j)
        node(x+8,7,key,colors[j],'west',True)
    finish('fig04_budget')
def calibration():
    # True pair probabilities are known here. Calculate all n(n-1)/2 pairs.
    import numpy as np
    from scipy.special import expit
    arr=[];first=[]
    for r in rows('original','data'):
        b=np.array(json.loads(r['beta']))
        a=np.array(json.loads(r['estimate']))
        i,j=np.triu_indices(len(b),k=1)
        p=expit(b[i]-b[j]);est=expit(a[i]-a[j])
        arr.append(dict(block=int(r['block']),C=int(r['C']),pairs=len(i),
                        prob_loss=np.mean((p-est)**2),prob_mae=np.mean(abs(p-est))))
        if r['block']=='0' and r['C']=='0':
            first=[dict(id=int(k+1),beta=b[k],fit=a[k],rank=int(1+sum(b>b[k])),fitted_rank=int(1+sum(a>a[k]))) for k in range(len(b))]
    assert len(arr)==768 and len(first)==50
    for name,tab in [('probability_loss',arr),('first_survey',first)]:
        with (ROOT/'results'/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(tab[0]));w.writeheader();w.writerows(tab)
    for c in range(3):
        print('rule',c,[(label,np.mean([r[label] for r in arr if r['C']==c])) for label in ['prob_loss','prob_mae']])
    start(187)
    for j,params in enumerate([('beta','fit',-1.8,1.8,[-1.5,-.75,0,.75,1.5],'(가) 선호도 점수','참점수','추정 점수'),('rank','fitted_rank',0,51,[1,10,20,30,40,50],'(나) 순위','참순위','추정 순위')]):
        x,y,lo,hi,ticks,head,xlab,ylab=params
        x0=j*231
        X=lambda z:x0+37+173*(z-lo)/(hi-lo)
        Y=lambda z:34+117*(z-lo)/(hi-lo)
        node(x0+3,177,head,'ink','west',True,10)
        node(x0+28,160,ylab,'slate','east',False,8)
        for t in ticks:
            line(X(t),Y(lo),X(t),Y(hi),'grid',.4)
            line(X(lo),Y(t),X(hi),Y(t),'grid',.4)
            node(X(t),22,format(t,'g'),'slate',size=8)
            node(x0+31,Y(t),format(t,'g'),'slate','east',size=8)
        node(x0+124,6,xlab,'ink',bold=True,size=8.5)
        line(X(lo),Y(lo),X(hi),Y(hi),'slate',.7,',dashed')
        for r in first:
            if r['id'] not in (21,44):mark(X(r[x]),Y(r[y]),'sea',2.45)
        for r in first:
            if r['id'] in (21,44):
                a=X(r[x]);b=Y(r[y]);mark(a,b,'rust',3.3,1)
                offset={21:(24,-14),44:(-15,19)} if j==0 else {21:(-9,11),44:(19,-3)}
                dx,dy=offset[r['id']]
                line(a,b,a+.56*dx,b+.56*dy,'rust',.6)
                node(a+dx,b+dy,str(r['id'])+'번','rust',bold=True,size=8.3)
    finish('fig07_survey')

def exposure():
    table={(z['group'],z['rule']):z for z in rows('exposure_summary') if z['analysis']=='fixed'}
    start(120)
    node(4,110,'제품을 아는 사람 중 실제로 비교한 비율',anchor='west',bold=True,size=10)
    for x,name,col in [(321,'무작위','slate'),(395,'D 기준','rust')]:
        rect(x,106,11,7,col)
        node(x+16,110,name,col,'west',True)
    for tick in (0,25,50,75,100):
        x=115+tick*3.06
        line(x,20,x,98)
        node(x,10,str(tick)+r'\%','slate',size=8)
    for group, label, y in [('top10','처음 표시한 10개',80),('other40','나머지 40개',40)]:
        node(103,y,label,'ink','east',True,9.2)
        for rule,offset,col in [('random',7,'slate'),('D',-7,'rust')]:
            row=table[group,rule]
            pct=100*int(row['selected'])/int(row['eligible'])
            rect(115,y+offset-4.5,3.06*pct,9,col)
            node(120+3.06*pct,y+offset,format(pct,'.2f')+r'\%',col,'west',True,8.5)
    finish('fig04b_exposure')

def batch():
    data={(int(z['h']),int(z['b'])):z for z in rows('verify_means')}
    start(131)
    node(3,120,'모형을 적합한 횟수',anchor='west',bold=True,size=10)
    node(262,120,'평균 순위 오차(등)',anchor='west',bold=True,size=10)
    for x,name,col in [(361,'1쌍씩','slate'),(409,'5쌍씩','sea')]:
        mark(x,120,col,3.2,int(col=='sea'))
        node(x+6,120,name,col,'west',True,8.3)
    line(243,4,243,114)
    for t in range(5):
        x=66+t*38
        line(x,19,x,106)
        node(x,10,t*100,'slate',size=8)
        x=265+t*42
        line(x,19,x,106)
        node(x,10,format(6.7+t*.05,'.2f'),'slate',size=8)
    for h,label,y in [(0,'연결 직후',83),(5,'최소 5회',40)]:
        node(57,y,label,'ink','east',True,8.9)
        for b,offset,col in [(1,9,'slate'),(5,-9,'sea')]:
            z=data[h,b];fits=float(z['fits']);mae=float(z['mae'])
            rect(66,y+offset-5,.38*fits,10,col)
            node(70+.38*fits,y+offset,format(fits,'.2f'),col,'west',True,8)
            x=265+(mae-6.7)*840
            mark(x,y+offset,col,3.5,int(b==5))
            node(x+6,y+offset,format(mae,'.4f'),col,'west',True,8.6)
    finish('fig06b_batch')

if __name__=='__main__':
    graph();profile();interaction();resources();switch();response();calibration();batch()
    if (ROOT/'results/exposure_summary.csv').exists():
        exposure()
