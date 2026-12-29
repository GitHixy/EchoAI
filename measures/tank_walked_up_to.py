# what the tank was doing when it walked up to a sleeper: 71+, joins of still monsters it got >3 y closer to
import sys,glob,zipfile,json,collections,bisect
sys.path.insert(0,'d:/GitHixy Repos/AutoPalace/tools'); import fight_recording as fr
T=('PLD','WAR','DRK','GNB'); D=lambda a,b:((a[1]-b[1])**2+(a[2]-b[2])**2)**.5
def at(tr,t):
    k=bisect.bisect_right(tr,(t,9e9,9e9))-1
    return tr[k] if k>=0 else None
C=collections.Counter();V=collections.Counter();who=collections.Counter();n=0;casts=collections.Counter();steps=collections.Counter()
for f in glob.glob('E:/Deep Dungeon Data/recordings/autoheaven/*.zip'):
    z=zipfile.ZipFile(f)
    for i in map(json.loads,z.read('index.jsonl').decode().splitlines()):
        if i['job'] not in T or i['floor']%10==0 or i['floor']<71: continue
        try: _,mx,ev=fr.read(z.read(f"{i['id']}.ddf"))
        except Exception: continue
        act={e[2]:e[3:] for e in ev if e[1]=='actor' and e[3]==5}; tr=collections.defaultdict(list)
        for e in ev:
            if e[1]=='move': tr[e[2]].append((e[0],e[3],e[4]))
        st=[(e[0],e[3]) for e in ev if e[1]=='state']; on={};t0=None;first=None
        for e in ev:
            if e[1]=='on_us' and e[2] in act and e[3]:
                w=e[2];t=e[0]
                if not on: t0=t;first=w;who['fights']+=1
                elif t>t0+2 and w not in on:
                    p=at(tr[w],t0); 
                    if p and max(D(tr[w][0],q) for q in tr[w] if q[0]<=t)<12:
                        A=at(tr[0],t0);u=at(tr[0],t)
                        if D(u,p)<D(A,p)-3:
                            n+=1
                            foe=[x for x in on]; 
                            fd=[round(D(at(tr[x],t),u)) for x in foe if at(tr[x],t)]
                            run=0;prev=u;tt=t
                            while tt>t0 and D(at(tr[0],tt-1),at(tr[0],tt))>2: tt-=1;run+=1
                            cs=[x for x in ev if x[1]=='cast' and x[2] in on and t0<=x[0]<=t and x[0]>t-6]
                            s=next((s for q,s in reversed(st) if q<=t),{})
                            print(i['id'],i['version'],i['job'],i['floor'],f"t+{t-t0:.0f}s join {act[w][1]} was {D(A,p):.0f}y now {D(u,p):.0f}y, foes at {fd}, moved {D(A,u):.0f}y, running {run}s, casts6s {[(x[2],x[3],round(t-x[0],1)) for x in cs]}, heading_out {s.get('heading_out')} died {i['died']}")
                on[w]=1
            elif e[1] in('on_us','dead'): on.pop(e[2],None)
print(n,who)
