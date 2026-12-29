import sys,glob,zipfile,json,collections,pickle,statistics as S,bisect
sys.path.insert(0,'d:/GitHixy Repos/AutoPalace/tools'); import fight_recording as fr
T=('PLD','WAR','DRK','GNB'); D=lambda a,b:((a[1]-b[1])**2+(a[2]-b[2])**2)**.5
nec={m['Id']:m for m in json.load(open('d:/GitHixy Repos/AutoHeaven/data/necrolens-mobs.json',encoding='utf-8-sig'))}
print(list(nec.values())[:1])
def at(tr,t):
    k=bisect.bisect_right(tr,(t,9e9,9e9))-1
    return tr[k] if k>=0 else None
ex=collections.defaultdict(lambda:collections.Counter()); names=collections.defaultdict(collections.Counter); mv=[];why=collections.Counter()
for f in glob.glob('E:/Deep Dungeon Data/recordings/autoheaven/*.zip'):
    z=zipfile.ZipFile(f)
    for i in map(json.loads,z.read('index.jsonl').decode().splitlines()):
        if i['job'] not in T or i['floor']%10==0 or i['floor']<61: continue
        try: _,mx,ev=fr.read(z.read(f"{i['id']}.ddf"))
        except Exception: continue
        band='71+' if i['floor']>70 else '61-70'
        act={e[2]:e[3:] for e in ev if e[1]=='actor' and e[3]==5}; tr=collections.defaultdict(list); dead={}
        for e in ev:
            if e[1]=='move': tr[e[2]].append((e[0],e[3],e[4]))
            elif e[1]=='dead': dead[e[2]]=e[0]
        casts=[(e[0],e[2],e[3],e[4]) for e in ev if e[1]=='cast' and e[2] in act]
        fights=[];on={};s=None
        for e in ev:
            if e[1]=='on_us' and e[2] in act:
                if e[3]:
                    if not on: s=[e[0],None,{e[2]:e[0]}]; fights.append(s)
                    else: s[2].setdefault(e[2],e[0])
                    on[e[2]]=1
                else: on.pop(e[2],None)
            elif e[1]=='dead': on.pop(e[2],None)
            if s and not on and s[1] is None: s[1]=e[0]
        for t0,t1,who in fights:
            t1=t1 or ev[-1][0]; A0=at(tr[0],t0)
            if not A0 or t1-t0<4: continue
            c=ex[band]; c['fights']+=1
            spots={}
            for back in(6,12,20):
                b=at(tr[0],t0-back); spots[back]=b if b else A0
            for w in act:
                if w in who and who[w]<=t0+2: continue
                if dead.get(w,9e9)<t0 or w not in tr: continue
                stop=min(t1,who.get(w,9e9),dead.get(w,9e9))
                p0=at(tr[w],t0)
                if not p0: continue
                pts=[p0]+[q for q in tr[w] if t0<q[0]<=stop]
                roam=max((D(tr[w][0],q) for q in tr[w] if q[0]<=stop),default=0)>=12
                k='roam' if roam else 'still'
                near=min(D(at(tr[0],q[0]) or A0,q) for q in pts)
                if not roam:
                    near=min([near]+[D(q,p0) for q in tr[0] if t0<=q[0]<=stop])
                c[k+' near us']+=near<11
                c[k+' joined']+=w in who
                c[k+' near start']+=min(D(A0,q) for q in pts)<11
                for b,s0 in spots.items(): c[f'{k} near {b}s back']+=min(D(s0,q) for q in pts)<11
                if w in who:
                    n=act[w][1]; names[band][(n,k,nec.get(act[w][2],{}).get('AggroType'),nec.get(act[w][2],{}).get('Patrol'))]+=1
                    if k=='still' and band=='71+':
                        u=at(tr[0],who[w]); mv.append((D(A0,u),D(u,p0),D(A0,p0),who[w]-t0))
                        cc=[x for x in casts if who[w]-5<x[0]<who[w]]; why['a cast in the 5 s before' if cc else 'no cast']+=1
for b,c in ex.items():
    print(b); [print('  ',k,v,'%.1f per 100 fights'%(100*v/c['fights'])) for k,v in c.items()]
    print('  ',names[b].most_common(14))
print(why); print('still joins 71+: closer than at start by >3y:',sum(x[1]<x[2]-3 for x in mv),'of',len(mv),'| start dist',sorted(round(x[2]) for x in mv),'| join dist',sorted(round(x[1]) for x in mv))
