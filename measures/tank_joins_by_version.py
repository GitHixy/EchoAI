import pickle,collections
F,J=pickle.load(open('hj.pkl','rb')); v=lambda x:int(x['ver'].split('.')[2])
for lo,hi in((61,70),(71,99)):
    for a,b in((0,13),(14,18),(19,25),(26,28),(29,40)):
        f=[x for x in F if lo<=x['floor']<=hi and a<=v(x)<=b]; 
        if not f: continue
        j=[x for x in J if lo<=x['floor']<=hi and a<=v(x)<=b and x['dt']>2 and not x['choice']]
        r=[x for x in j if x['wander']>=12]; m=[x for x in j if x['wander']<12 and x['us']>=4]; s=[x for x in j if x['wander']<12 and x['us']<4]
        p=lambda q:f'{len(q)} ({100*len(q)/len(f):.0f})'
        print(lo,f'v0.1.{a}-{b}','fights',len(f),'floors',len({x["id"] for x in f}),'players',dict(collections.Counter(x['who'] for x in f)),'| patrols',p(r),'we moved',p(m),'other still',p(s),'| 2+ on us',p([x for x in f if x['peak']>1]),'deaths',sum(x['died'] for x in f))
