import sys,glob,zipfile,json,collections,statistics as S,pickle
sys.path.insert(0,'d:/GitHixy Repos/AutoPalace/tools'); import fight_recording as fr
T=('PLD','WAR','DRK','GNB'); D=lambda a,b:((a[1]-b[1])**2+(a[2]-b[2])**2)**.5
def at(tr,t):
    p=None
    for q in tr:
        if q[0]>t: break
        p=q
    return p
J=[];F=[]
for f in glob.glob('E:/Deep Dungeon Data/recordings/autoheaven/*.zip'):
    z=zipfile.ZipFile(f)
    for i in map(json.loads,z.read('index.jsonl').decode().splitlines()):
        if i['job'] not in T or i['floor']%10==0 or i['floor']<51: continue
        try: _,mx,ev=fr.read(z.read(f"{i['id']}.ddf"))
        except Exception: continue
        act={e[2]:e[3:] for e in ev if e[1]=='actor'}
        tr=collections.defaultdict(list);hp=collections.defaultdict(list)
        for e in ev:
            if e[1]=='move': tr[e[2]].append((e[0],e[3],e[4]))
            elif e[1]=='hp': hp[e[2]].append((e[0],e[3]))
        ch=[(e[0],e[3]) for e in ev if e[1]=='choice']; st=[(e[0],e[3]) for e in ev if e[1]=='state']
        acts=[(e[0],e[4]) for e in ev if e[1]=='act' and e[2]==0]
        on=set();cur=None
        for e in ev:
            t,k,w=e[0],e[1],e[2]
            if k=='on_us' and e[3] and w not in on and w in act and act[w][0]==5:
                if cur is None:
                    cur=dict(id=i['id'],floor=i['floor'],ver=i['version'],who=str(i['install_id'])[:6],t=t,first=w,firstname=act[w][1],n=1,join=0,died=False,low=1,peak=1,at=at(tr[0],t)); F.append(cur)
                else:
                    u=at(tr[0],t);u5=at(tr[0],t-4);m=at(tr[w],t);m3=at(tr[w],t-3);m0=tr[w][0] if tr[w] else None
                    b=next((h for q,h in reversed(hp[w]) if q<=t-1.5),1.0); a=min([h for q,h in hp[w] if t-1.5<q<=t+.8],default=b)
                    s=next((s for q,s in reversed(st) if q<=t),{})
                    nearest=min((D(at(tr[0],q[0]),q) for q in tr[w] if q[0]<=t and at(tr[0],q[0])),default=None)
                    J.append(dict(cur,dt=t-cur['t'],joiner=w,name=act[w][1],hit=a<b-.001,d=D(u,m) if u and m else None,us=D(u,u5) if u and u5 else 0,it=D(m,m3) if m and m3 else 0,
                      wander=max((D(m0,q) for q in tr[w] if q[0]<=t-1.5),default=0) if m0 else 0,choice=any(t-4<=q<=t+.5 and c=='pull_in' for q,c in ch),out=s.get('heading_out'),passage=s.get('passage'),onnow=len(on),
                      off=D(cur['at'],u) if cur['at'] and u else 0,f=cur,m3d=D(at(tr[0],t-3),m3) if m3 and at(tr[0],t-3) else None))
                    if t-cur['t']>2: cur['join']+=1
                on.add(w); cur['peak']=max(cur['peak'],len(on))
            elif k in('on_us','dead') and w in on:
                on.discard(w)
                if not on: cur['end']=t; cur=None
            elif k=='hp' and w==0 and cur: cur['low']=min(cur['low'],e[3])
        if i['died']:
            if cur: cur['died']=True
            elif F and F[-1]['id']==i['id']: F[-1]['died']=True
pickle.dump((F,J),open('hj.pkl','wb'))
for lo,hi in((51,60),(61,70),(71,99)):
    f=[x for x in F if lo<=x['floor']<=hi]; j=[x for x in J if lo<=x['floor']<=hi]
    print('\n==',lo,hi,'fights',len(f),'floors',len({x['id'] for x in f}),'deaths',sum(x['died'] for x in f),'in fights with a later join',sum(x['died'] and x['join']>0 for x in f),'fights with join',sum(x['join']>0 for x in f))
    def cls(x):
        if x['dt']<=2: return 'came together (<=2s)'
        if x['choice']: return 'pulled in on purpose'
        if x['hit']: return 'hit by us'
        if x['wander']>=12: return 'walks around (wandered 12+)'
        if x['it']>=3 and x['m3d'] and x['d']<x['m3d']-2 and x['us']<3: return 'moved to us, we still'
        if x['us']>=4: return 'we moved near it (4+ y in 4s)'
        return 'still nearby, we still'
    g=collections.defaultdict(list)
    for x in j: g[cls(x)].append(x)
    for k,v in sorted(g.items(),key=lambda q:-len(q[1])): print(f"  {k:32} {len(v):4}  per 100 fights {100*len(v)/len(f):.0f}  dist med {S.median(x['d'] or 0 for x in v):.0f}  into fight {S.median(x['dt'] for x in v):.0f}s  moved from start {S.median(x['off'] for x in v):.0f}y  fights died {len({(x['id'],x['t']) for x in v if x['f']['died']})}  low<30% {sum(x['f']['low']<.3 for x in v)}")
print({k:sum(1 for x in F if x['floor']>=71 and x['ver']==k) for k in sorted({x['ver'] for x in F})})
