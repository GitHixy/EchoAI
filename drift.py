"""Non-tanks: is it still so in recent versions, how far fights drift, and where the joiner was."""
import sys,glob,os,collections,math,datetime
sys.path.insert(0,'.')
from concurrent.futures import ProcessPoolExecutor
from reading import *
from joins import spot
def one(a):
    plugin,path=a; out=[]
    for info,_,mx,ev in recordings(path):
        if info["floor"]%10==0 or ROLES.get(info["job"])==0: continue
        tr=collections.defaultdict(list); hp=collections.defaultdict(list)
        for e in ev:
            if e[1]=="move": tr[e[2]].append((e[0],e[3],e[4]))
            elif e[1]=="hp" and e[2]: hp[e[2]].append((e[0],e[3]))
        kind={e[2] for e in ev if e[1]=="actor" and e[3]==5}
        on=set(); f=None; fl=[]; ended=0; D=lambda p,q:math.hypot(p[1]-q[1],p[2]-q[2])
        for e in ev:
            t,k,w=e[0],e[1],e[2]
            if k=="on_us" and e[3] and w in kind and w not in on:
                if f is None: f=dict(p=plugin,when=str(info.get("played_at") or info.get("received_at"))[:10],v=info.get("version"),who=info["install_id"],t=t,js=[],died=False,low=1.,far=0.,o=spot(tr[0],t)); fl.append(f)
                elif t-f["t"]>3 and f["o"]:
                    u,u0=spot(tr[0],t),spot(tr[0],t-3); m=spot(tr[w],t-.2); mi=spot(tr[w],f["t"]); m9=spot(tr[w],t-8) or next(iter(tr[w]),None)
                    if u and u0 and m: f["js"].append((D(u,f["o"]),D(u,u0)>2,D(m9,m)>3 if m9 else None,D(f["o"],mi) if mi else None,any(t-1.5<p[0]<=t+1 and p[1]<1 for p in hp[w]),t-f["t"]))
                on.add(w)
            elif k=="move" and w==0 and f and f["o"]: f["far"]=max(f["far"],D((0,e[3],e[4]),f["o"]))
            elif k=="hp" and w==0 and f: f["low"]=min(f["low"],e[3])
            elif k in("on_us","dead") and w in on:
                on.discard(w)
                if not on: ended=t; f["s"]=t-f["t"]; f=None
            elif k=="end":
                if fl and e[3] and (f or t-ended<5): fl[-1]["died"]=True
                on.clear(); f=None
        out+=fl
    return out
if __name__=="__main__":
    with ProcessPoolExecutor(4) as x: F=sum(x.map(one,[(p,f) for p in PLUGINS for f in glob.glob(os.path.join(RECORDINGS,p,"*.zip"))]),[])
    walk=lambda f:any(j[1] for j in f["js"])
    c=collections.defaultdict(list)
    for f in F: c[f["p"],f["when"]].append(f)
    for k in sorted(c): v=c[k]; print(f"  {k[0]:12} {k[1]} fights {len(v):5d} joined while walking {sum(map(walk,v))/len(v):.1%} deaths {sum(f['died'] for f in v)} (of those {sum(f['died'] and walk(f) for f in v)})")
    print("farthest from where it began: fights, joined while walking, deaths")
    for p in PLUGINS:
        for a,b in ((0,8),(8,15),(15,25),(25,40),(40,999)):
            v=[f for f in F if f["p"]==p and a<=f["far"]<b]
            if v: print(f"  {p[4:]:8} {a:3d}-{b:3d} y {len(v):5d} {sum(map(walk,v))/len(v):.1%} {sum(f['died'] for f in v)}")
    J=[(j,f) for f in F for j in f["js"] if j[1]]
    q=lambda v:[round(sorted(v)[int(len(v)*k)]) for k in (.25,.5,.75)]
    print("joins while walking",len(J),"; our distance from the start then",q([j[0] for j,_ in J]),"; joiner had moved in 8 s",sum(bool(j[2]) for j,_ in J),"; not in sight (40 y) at the start",sum(j[3] is None for j,_ in J),"; hit by us",sum(j[4] for j,_ in J),"; its distance from the start",q([j[3] for j,_ in J if j[3] is not None]))
