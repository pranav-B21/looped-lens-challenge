"""Score cached photo lines one by one, as Dataset A does, for v1-v3 and a direct ridge reader.

Offline and read-only. Run from the r6-accuracy tree:
    cd .worktrees/r6-accuracy && ../../.venv/bin/python ../../research/line_score.py
"""
import sys,torch
sys.path.insert(0,'research'); sys.dont_write_bytecode=True
from r6_confirm import *
torch.set_num_threads(6)
with torch.inference_mode():
    names_t,test,_=select(); qs=questions(); states,_=collect_panel(test,qs)
    train=photos(); names,areas=labels(train); ta=torch.cat([r['areas'] for r in test]); n=len(ta)
    owners=vocabulary(names); w=load_file(str(DATA/'unembed.safetensors')); w['head']=w.pop('unembed')[:lenses.VOCABULARY].float().T
    v1,v2=candidate(),checkpoint(); J=load_file(str(OUT/'joint.safetensors'))
    truth=ta>=.2; lab=truth.any(1); print('names',len(names),'patches',n,'labelled',int(lab.sum()),'pure bg',int((ta.amax(1)==0).sum()))
    def hit(ids):  # any top-10 token naming an object truly on the patch
        o=owners[ids]; return ((o>=0)&truth.gather(1,o.clamp_min(0))).any(1)
    raw={v:decode(states[v][:n,0],w) for v in VISITS}
    L={'plain':raw,'v1':dict(raw),'v2':dict(raw),'v3':dict(raw)}
    e=lambda f,v:apply_edit(f,states[v][:n,0],raw[v],w)[0]
    L['v1'][46]=e(v1,46); L['v2'][46]=L['v1'][46]; L['v2'][24]=e(lambda a:project(a,v2),24)
    for v in JOINT:
        h=states[v][:n,0]; z=features(states[v][:n],True); p=[J[f'{v}.{k}'] for k in('A','bias','threshold')]
        ch=torch.stack([edit(a,b,p,J['B']) for a,b in zip(h,z)]); m=(ch!=h).any(1); ids=raw[v].clone()
        if m.any(): ids[m]=decode(ch[m],w)
        L['v3'][v]=ids
    for k,d in L.items():
        r=[hit(d[v])[lab].float().mean().item() for v in VISITS]; c=sum((d[v]!=raw[v]).any(1).float().mean().item() for v in VISITS)/7
        print(k,'per-line object hit, labelled patches:',round(sum(r)/7,3),{v:round(x,2) for v,x in zip(VISITS,r)},'lines changed',round(c,3))
    ty=(areas>=.2).flatten(0,1).float(); prior=ty.sum(0)
    b=prior.topk(7).indices; print('constant line of 7 commonest objects:',round(truth[:,b].any(1)[lab].float().mean().item(),3),[names[i] for i in b])
    def ridge(X,Y,lam):
        mu,my=X.mean(0),Y.mean(0); X0=X-mu; K=X0@X0.T; s=K.diagonal().mean()
        A=X0.T@torch.linalg.solve(K+lam*s*torch.eye(len(K)),Y-my); return lambda q:(q-mu)@A+my
    for v in JOINT:
        X=unit(torch.cat([r['states'][v] for r in train])); Q=unit(states[v][:n]); 
        for nm,f in {'block0':lambda a:a[:,0+1],'h':lambda a:a[:,0],'joint':lambda a:a.flatten(1)}.items():
            for lam in (.1,1.):
                s=ridge(f(X).float(),ty,lam)(f(Q).float()); g=lambda k:truth.gather(1,s.topk(k).indices).any(1)[lab].float().mean().item()
                print('visit',v,nm,'lam',lam,'top1',round(g(1),3),'top7',round(g(7),3))
    b0={v:(states[v][:n,1].float().pow(2).mean(1).sqrt()) for v in JOINT}; t0={v:states[v][n:,1].float().pow(2).mean(1).sqrt() for v in JOINT}
    for v in JOINT: print('block0 rms patch max',round(b0[v].max().item(),3),'text min',round(t0[v].min().item(),3),len(t0[v]))
    print('block0 identical across visits', all(torch.equal(states[24][:n,1],states[v][:n,1]) for v in JOINT))
