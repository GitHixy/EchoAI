"""How each monster that comes into a fight already begun got there, and which of those fights kill."""
import sys,glob,os,collections,pickle
sys.path.insert(0,'.')
from concurrent.futures import ProcessPoolExecutor
from reading import *
def spot(track,t):
    p=None
    for q in track:
        if q[0]>t: break
        p=q
    return p
def one(a):
    plugin,path=a; out=[]
    for info,_,mx,ev in recordings(path):
        if info["floor"]%10==0: continue
        tr=collections.defaultdict(list); hp=collections.defaultdict(list); wanted=[]
        for e in ev:
            if e[1]=="move": tr[e[2]].append((e[0],e[3],e[4]))
            elif e[1]=="hp": hp[e[2]].append((e[0],e[3]))
            elif e[1]=="choice" and e[3] in("pull","pull_in"): wanted.append(e[0])
        kind={e[2]:e[4] for e in ev if e[1]=="actor" and e[3]==5}
        on=set(); f=None; fl=[]; ended=0
        dist=lambda p,q:((p[1]-q[1])**2+(p[2]-q[2])**2)**.5
        for e in ev:
            t,k,w=e[0],e[1],e[2]
            if k=="on_us" and e[3] and w in kind and w not in on:
                if f is None: f=dict(plugin=plugin,job=info["job"],tank=ROLES.get(info["job"])==0,floor=info["floor"],who=info["install_id"],id=info["id"],t=t,joins=[],died=False,low=1.0,first=1); fl.append(f)
                elif t-f["t"]<=3: f["first"]+=1
                else:
                    u,u0=spot(tr[0],t),spot(tr[0],t-3); m,m0=spot(tr[w],t-.2),spot(tr[w],t-3)
                    ours=next((p[1] for p in reversed(hp[0]) if p[0]<=t),1.0)
                    before=next((p[1] for p in reversed(hp[w]) if p[0]<=t-1.5),1.0); after=min([p[1] for p in hp[w] if t-1.5<p[0]<=t+1.0],default=before)
                    f["joins"].append(dict(dt=t-f["t"],n=len(on),hp=ours,d=dist(u,m) if u and m else None,us=dist(u,u0) if u and u0 else 0,it=dist(m,m0) if m and m0 else 0,hit=after<before-.001,kind=str(kind[w]),chosen=any(t-8<=c<=t+.5 for c in wanted),rec=bool(wanted)))
                on.add(w)
            elif k=="hp" and w==0 and f: f["low"]=min(f["low"],e[3])
            elif k in("on_us","dead") and w in on:
                on.discard(w)
                if not on: ended=t; f=None
            elif k=="end":
                if fl and e[3] and (f or t-ended<5): fl[-1]["died"]=True
                on.clear(); f=None
        out+=fl
    return out
def cause(j):
    if j["d"] is None: return "unknown"
    if j["hit"]: return "we hit it"
    if j["it"]>2 and j["us"]<=2: return "it walked to us"
    if j["us"]>2 and j["it"]<=2: return "we walked to it"
    if j["us"]>2: return "both walking"
    return "neither moved"
if __name__=="__main__":
    with ProcessPoolExecutor(4) as x: F=sum(x.map(one,[(p,f) for p in PLUGINS for f in glob.glob(os.path.join(RECORDINGS,p,"*.zip"))]),[])
    pickle.dump(F,open(os.path.join(DATA,"joins.pkl"),"wb"))
    for tank in (True,False):
        G=[f for f in F if f["tank"]==tank]; print("TANKS" if tank else "OTHERS",len(G),"fights,",sum(f["died"] for f in G),"deaths")
        c=collections.defaultdict(lambda:[0,0,0,[],0])
        for f in G:
            if not f["joins"]: continue
            for k in {cause(j) for j in f["joins"]}: c[k][0]+=1; c[k][1]+=f["died"]; c[k][2]+=f["low"]<.5
            for j in f["joins"]: c[cause(j)][3].append((j["d"] or 0,j["hp"],j["n"]))
        for k,(n,d,l,v,_) in sorted(c.items(),key=lambda kv:-kv[1][1]):
            v.sort(); m=len(v)//2; print(f"   {k:16} fights {n:5d}  deaths {d:3d} (one in {n/max(d,1):.0f})  under half {l/n:.0%}  joins {len(v)}, distance {v[m][0]:.0f} y, our HP {sorted(q[1] for q in v)[m]:.2f}, already on us {sum(q[2] for q in v)/len(v):.1f}")
        print("   joins below 70% HP:",*(f"{k} {n}" for k,n in collections.Counter(cause(j) for f in G for j in f["joins"] if j["hp"]<.7).most_common()))
    r=[(j["chosen"],cause(j)) for f in F for j in f["joins"] if j["rec"]]; print("where choices are recorded:",collections.Counter(r).most_common())
    print("last joins of the deaths:")
    D=[f for f in F if f["died"] and f["joins"]]; print("  cause of the last one:",collections.Counter((("tank " if f["tank"] else "other ")+cause(f["joins"][-1])) for f in D).most_common())
