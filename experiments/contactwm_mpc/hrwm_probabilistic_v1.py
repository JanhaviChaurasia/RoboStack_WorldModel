"""Development-only hierarchical mixture dynamics. No simulator or reserved data.
K=1 and K=3 use the same state decoder and planning objective. Each mixture
component has its own successor belief and outcome distribution. Rich context
is predicted recursively, not read from future observations during imagination.
Composite mixture energy is a surrogate, not a calibrated physical likelihood.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import hrwm_branch_compositional_v1 as v

MODES={'compact1':(False,1,False),'rich1':(True,1,False),'rich3':(True,3,False),'masked3':(True,3,True)}
R=124; U=248

def rich(b):
    hist=v.arr(b['history']); assert hist.shape==(8,4,164)
    # Full eight local history tokens; mean shared command/action history.
    # Local tokens: x,p,v,size,visibility,age. Global history: q + action block.
    r=np.concatenate([hist[:,:,:14].transpose(1,0,2).reshape(4,-1),v.arr(b['bounds']).reshape(4,6)/.1,v.arr(b['filter']['x']),v.arr(b['filter']['size'])],-1)
    u=np.concatenate([v.arr(b['core_state']).reshape(-1),v.arr(b['core_q']).reshape(-1),v.arr(b['rotation']).reshape(-1),hist[:,0,14:].mean(0)])
    assert r.shape==(4,R) and u.shape==(U,), (r.shape,u.shape)
    return r,u

def load():
    records,trees,seq,pairs,seeds=v.load(); extra={}
    for e in v.read(v.DATA/'branch_index.json'):
        path=Path(e['file']); assert v.sha(path)==e['sha256']; row=v.read(path)
        ids=trees[e['seed']][e['root_priority'],e['child_priority']]['ids']
        assert len(ids)==len(row['macro_transitions'])
        for i,t in zip(ids,row['macro_transitions']):
            assert all(np.array_equal(records[i][k],z) for k,z in v.make_record(t).items())
            r,u=rich(t['initial']); rr,uu=rich(t['successor']) if t['successor'] is not None else (np.zeros_like(r),np.zeros_like(u))
            z=dict(r=r,u=u,rr=rr,uu=uu)
            if i in extra: assert all(np.array_equal(extra[i][k],a) for k,a in z.items())
            else: extra[i]=z
    assert len(extra)==len(records)
    for i,j in seq:
        assert np.array_equal(extra[i]['rr'],extra[j]['r']) and np.array_equal(extra[i]['uu'],extra[j]['u'])
    return records,trees,seq,pairs,seeds,{k:np.stack([extra[i][k] for i in range(len(records))]) for k in extra[0]}

def normalize(raw,ids,dev):
    out={}; norm={}
    for a,b in [('r','rr'),('u','uu')]:
        x=raw[a][ids]; axes=tuple(range(x.ndim-1)); mu=x.mean(axes); sd=x.std(axes).clip(.05)
        norm[a]=(torch.from_numpy(mu),torch.from_numpy(sd))
        for k in (a,b): out[k]=torch.as_tensor(np.clip((raw[k]-mu)/sd,-8,8),device=dev,dtype=torch.float32)
    return out,norm

def batch(records,extra,ids,dev):
    b=v.batch(records,ids,dev); b.update({k:t[ids] for k,t in extra.items()}); return b

class Model(nn.Module):
    def __init__(self,mode,w=64):
        super().__init__(); self.rich,self.k,self.mask=MODES[mode]; self.mode=mode
        self.enc=v.mlp(v.D+1,w,w); self.hist=nn.GRU(14,32,batch_first=True); self.re=v.mlp(44,w,w); self.ue=v.mlp(U,w,w)
        self.edge=v.mlp(2*w+7,w,w); self.rel=v.mlp(2*w,w,w); self.asm=v.mlp(2*w,w,w); self.scene=v.mlp(4*w+v.G,w,w)
        self.mix=nn.Linear(w,self.k); self.mode_emb=nn.Parameter(torch.randn(self.k,w)*.1); self.mode_scene=v.mlp(2*w,w,w)
        self.node=v.mlp(2*w,w,v.D+R); self.glob=v.mlp(w,w,v.G+U); self.head=v.mlp(w,w,13); self.phys=v.mlp(2*w,w,3)
    def forward(self,x,g,r,u,a):
        n=len(x); k=self.k; ac=F.one_hot(a,4).float(); ac=ac*0 if self.mask else ac
        h=self.enc(torch.cat([x,ac[:,:,None]],-1))
        if self.rich:
            _,hh=self.hist(r[:,:,:112].reshape(n*4,8,14)); h=h+self.re(torch.cat([hh[-1].reshape(n,4,32),r[:,:,112:]],-1)); gu=self.ue(u)
        else: gu=torch.zeros_like(h[:,0])
        i=h[:,:,None,:].expand(-1,-1,4,-1); j=h[:,None,:,:].expand(-1,4,-1,-1)
        delta=x[:,None,:,:3]-x[:,:,None,:3]; overlap=(x[:,:,None,3:6]+x[:,None,:,3:6])/2-delta.abs(); geo=torch.cat([delta,overlap,x[:,:,None,12:13]*x[:,None,:,12:13]],-1)
        mask=(1-torch.eye(4,device=x.device))[None,:,:,None]; h=self.rel(torch.cat([h,(self.edge(torch.cat([i,j,geo],-1))*mask).sum(2)/3],-1))
        s=x[:,:,12:13].clamp(0,1); asm=self.asm(torch.cat([(h*s).sum(1)/s.sum(1).clamp_min(1),(h*(1-s)).sum(1)/(1-s).sum(1).clamp_min(1)],-1)); scene=self.scene(torch.cat([h.mean(1),h.amax(1),asm,gu,g],-1))
        q=self.mode_scene(torch.cat([scene[:,None].expand(-1,k,-1),self.mode_emb[None].expand(n,-1,-1)],-1)); joint=torch.cat([h[:,None].expand(-1,k,-1,-1),q[:,:,None].expand(-1,-1,4,-1)],-1)
        dd=self.node(joint); d=dd[...,:v.D]; dg=self.glob(q); o=self.head(q); xx=x[:,None].expand(-1,k,-1,-1); gg=g[:,None].expand(-1,k,-1)
        dur=dg[...,25].sigmoid(); terminal=dg[...,27].sigmoid()
        y=torch.cat([xx[...,:3]+d[...,:3],(xx[...,3:6]+.2*d[...,3:6]).clamp_min(.001),d[...,6:9].softmax(-1),d[...,9:12],d[...,12:17].sigmoid(),d[...,17:18].sigmoid()*1.25,xx[...,18:19],d[...,19:20].sigmoid()],-1)
        z=torch.cat([gg[...,:25]+dg[...,:25],(gg[...,25]-dur).clamp_min(0)[...,None],dg[...,26:27].sigmoid(),terminal[...,None]],-1)
        rr=dd[...,v.D:].clamp(-8,8) if self.rich else torch.zeros_like(r[:,None].expand(-1,k,-1,-1)); uu=dg[...,v.G:].clamp(-8,8) if self.rich else torch.zeros_like(u[:,None].expand(-1,k,-1))
        return dict(y=y,z=z,r=rr,u=uu,peak=o[...,:5],count=o[...,5:10],assembly=o[...,10:13].sigmoid(),physical=y[...,:3]+self.phys(joint),duration=dur,terminal=terminal,logw=self.mix(scene).log_softmax(-1))

def forward(m,b): return m(b['x'],b['g'],b['r'],b['u'],b['a'])
def exp(o,key): return (o['logw'].exp()*v.expected(o[key])).sum(-1)
def mean(o,key):
    x=o[key]; w=o['logw'].exp(); return (x*w.reshape(w.shape+(1,)*(x.ndim-w.ndim))).sum(1)
def energy(m,o,b):
    # Fixed relative scales, composite per-component energy. All targets shared
    # by one component, so outcomes and physical successors cannot mix modes.
    n,k=o['logw'].shape
    def target(key): return b[key][:,None].expand_as(o[key])
    def avg(x): return x.reshape(n,k,-1).mean(-1)
    def smooth(key): return avg(F.smooth_l1_loss(o[key],target(key),reduction='none'))
    def ce(key): return -o[key].log_softmax(-1).gather(-1,b[key][:,None,None].expand(n,k,1)).squeeze(-1)
    def bce(x,y): return avg(F.binary_cross_entropy(x.clamp(1e-6,1-1e-6),y.clamp(0,1),reduction='none'))
    y=o['y']; ty=target('y'); valid=b['valid'][:,None]
    state=3*avg(F.smooth_l1_loss(y[...,:3],ty[...,:3],reduction='none'))+avg(F.smooth_l1_loss(y[...,3:12],ty[...,3:12],reduction='none'))+bce(y[...,12:17],ty[...,12:17])+avg(F.smooth_l1_loss(y[...,17:18],ty[...,17:18],reduction='none'))+bce(y[...,19:20],ty[...,19:20])+avg(F.smooth_l1_loss(o['z'][...,:27],target('z')[...,:27],reduction='none'))
    if m.rich: state=state+.5*avg(F.smooth_l1_loss(o['r'],b['rr'][:,None].expand_as(o['r']),reduction='none'))+.25*avg(F.smooth_l1_loss(o['u'],b['uu'][:,None].expand_as(o['u']),reduction='none'))
    dist=torch.cdist(o['physical'].reshape(n*k,4,3),target('physical').reshape(n*k,4,3)); phys=((dist.min(1).values.mean(-1)+dist.min(2).values.mean(-1))/2).reshape(n,k)
    return state*valid+phys+.5*avg((o['assembly']-target('assembly')).square())+2*smooth('duration')+bce(o['terminal'][...,None],target('terminal')[...,None])+ce('peak')+ce('count')

def repeat_batch(b,k): return {name:a.repeat_interleave(k,dim=0) for name,a in b.items()}
def rollout(m,o,b):
    n,k=o['logw'].shape; bb=repeat_batch(b,k)
    q=m(o['y'].flatten(0,1),o['z'].flatten(0,1),o['r'].flatten(0,1),o['u'].flatten(0,1),bb['a']); return q,bb

def mixture_loss(o,e): return -torch.logsumexp(o['logw']-e,-1)
def fit(records,extra,seq,pairs,train,mode,fold,epochs,dev):
    torch.manual_seed(v.SEED+fold); rng=np.random.default_rng(v.SEED+fold)
    m=Model(mode).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=8e-4,weight_decay=1e-3)
    ids=np.array([i for i,r in enumerate(records) if r['seed'] in train]); seq=[p for p in seq if records[p[0]]['seed'] in train]; groups=[p for p in pairs if records[p[0]]['seed'] in train]; assert seq and groups
    for ep in range(epochs):
        m.train(); logs=[]
        for ix in np.array_split(rng.permutation(ids),math.ceil(len(ids)/64)):
            b=batch(records,extra,ix,dev); o=forward(m,b); loss=mixture_loss(o,energy(m,o,b)).mean()
            pp=[seq[j] for j in rng.integers(len(seq),size=len(ix))]; a=batch(records,extra,[i for i,j in pp],dev); c=batch(records,extra,[j for i,j in pp],dev); q=forward(m,a); k=m.k
            e1=energy(m,q,a); s,bb=rollout(m,q,c); e2=energy(m,s,bb).reshape(len(ix),k,k)
            # Marginalize the complete two-step path. Training posterior weights
            # can use the first label, but no true successor enters the model.
            joint=q['logw'][:,:,None]+s['logw'].reshape(len(ix),k,k)-e1[:,:,None]-e2
            conditional=-torch.logsumexp(joint.flatten(1),-1)-mixture_loss(q,e1)
            loss=loss+.5*conditional.mean()
            pp=[rng.choice(groups[j],2,replace=False) for j in rng.integers(len(groups),size=len(ix))]; l=batch(records,extra,[i for i,j in pp],dev); r=batch(records,extra,[j for i,j in pp],dev); lo=forward(m,l); ro=forward(m,r)
            cf=sum(F.smooth_l1_loss(exp(lo,key)-exp(ro,key),(l[key]-r[key]).float()) for key in ('peak','count'))+F.smooth_l1_loss(mean(lo,'duration')-mean(ro,'duration'),l['duration']-r['duration']); vm=l['valid']*r['valid']; cf+=((mean(lo,'y')[...,:3]-mean(ro,'y')[...,:3]-l['y'][...,:3]+r['y'][...,:3]).abs().mean((1,2))*vm).sum()/vm.sum().clamp_min(1)
            loss=loss+.5*cf; assert torch.isfinite(loss); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),5); opt.step(); logs.append(float(loss.detach()))
        if ep==0 or (ep+1)%10==0: print('[EPOCH]',fold,mode,ep+1,round(float(np.mean(logs)),5),flush=True)
    return m.eval()

@torch.no_grad()
def predict(m,x,g,r,u,actions,dev):
    a=torch.as_tensor(actions,device=dev,dtype=torch.long); n=len(a)
    def t(z): return torch.as_tensor(z,device=dev,dtype=torch.float32)[None].expand((n,)+tuple(z.shape))
    o=m(t(x),t(g),t(r),t(u),a); o['peak']=o['peak'].softmax(-1); o['count']=o['count'].softmax(-1); o['w']=o.pop('logw').exp(); return {k:z.cpu().numpy() for k,z in o.items()}

VALUES=np.arange(5)
def value(p,c,d,prefix,prior=None):
    # E[max(prefix,P1,P2)] conditional on a mode path. Conditional independence
    # of peak heads within that path is an approximation, explicitly not max(E).
    cdf=np.cumsum(p,axis=-1)
    if prior is not None: cdf=cdf*np.cumsum(prior,axis=-1)
    pmf=np.diff(cdf,axis=-1,prepend=np.zeros_like(cdf[...,:1])); return pmf@np.maximum(VALUES,prefix)+.1*(c@VALUES)-.02*d

def scores(m,x,g,r,u,actions,dev,depth):
    o=predict(m,x,g,r,u,actions,dev); prefix=float(x[:,12].sum()); result=[]
    for i in range(len(actions)):
        vals=[]
        for j in range(m.k):
            p,c,d=o['peak'][i,j],o['count'][i,j],o['duration'][i,j]; y,z=o['y'][i,j],o['z'][i,j]
            val=float(value(p,c,d,prefix))
            if depth==2:
                aa=v.next_targets(y,z)
                if aa:
                    q=predict(m,y,z,o['r'][i,j],o['u'][i,j],aa,dev)
                    vv=value(q['peak'],q['count'],d+q['duration'],prefix,p)
                    val=float((vv*q['w']).sum(-1).max())
            vals.append(val)
        result.append(float(np.dot(o['w'][i],vals)))
    return result

def pick(x): return next(i for i,z in enumerate(x) if z>=max(x)-1e-6)
def inputs(records,extra,i): return records[i]['x'],records[i]['g'],extra['r'][i].cpu().numpy(),extra['u'][i].cpu().numpy()
def choose(m,records,extra,tree,dev,depth):
    roots=sorted(r for r,s in tree if s==0); first=[tree[r,0] for r in roots]; ids=first[0]['ids'][0]; aa=first[0]['candidates'][0]; assert aa==[row['targets'][0] for row in first]
    vals=scores(m,*inputs(records,extra,ids),aa,dev,depth)
    if m.mask: assert np.ptp(vals)<1e-5,vals
    root=roots[pick(vals)]; children=sorted(s for r,s in tree if r==root); child=children[0]
    if len(children)>1:
        rows=[tree[root,s] for s in children]; aa=rows[0]['candidates'][1]; assert aa==[row['targets'][1] for row in rows]; vals2=scores(m,*inputs(records,extra,rows[0]['ids'][1]),aa,dev,1); child=children[pick(vals2)]
    row=tree[root,child]; return dict(peak=row['peak'],final=row['final'],choice=[root,child],root_values=vals)

@torch.no_grad()
def diagnostic(m,records,extra,seq,pairs,seed,dev):
    ids=[i for i,r in enumerate(records) if r['seed']==seed]; b=batch(records,extra,ids,dev); o=forward(m,b); valid=b['valid'].bool(); res={}
    def num(x):return float(x.cpu())
    def nll(o,k,b): return -(o['logw'].exp()[...,None]*o[k].softmax(-1)).sum(1).gather(-1,b[k][:,None]).clamp_min(1e-8).log().mean()
    for k in ('peak','count'):
        res[k+'_mae']=num((exp(o,k)-b[k]).abs().mean()); res[k+'_nll']=num(nll(o,k,b))
    res['mixture_energy']=num(mixture_loss(o,energy(m,o,b)).mean()); w=o['logw'].exp(); res['effective_modes']=num((-(w*o['logw']).sum(-1)).exp().mean()); res['mode_weights']=w.mean(0).cpu().tolist()
    if valid.any():
        dist=torch.linalg.vector_norm(o['y'][valid,...,:3]-b['y'][valid,None,:,:3],dim=-1).mean(-1)*100
        res['weighted_component_position_mm']=num((dist*w[valid]).sum(-1).mean()); res['best_component_position_mm']=num(dist.min(-1).values.mean()); res['mean_position_mm']=num(torch.linalg.vector_norm(mean(o,'y')[valid,:,:3]-b['y'][valid,:,:3],dim=-1).mean())*100
    ss=[(i,j) for i,j in seq if records[i]['seed']==seed]
    if ss:
        a=batch(records,extra,[i for i,j in ss],dev); c=batch(records,extra,[j for i,j in ss],dev); q=forward(m,a); s,bb=rollout(m,q,c); weights=q['logw'].exp()[:,:,None]*s['logw'].exp().reshape(len(ss),m.k,m.k)
        for key in ('peak','count'):
            p=(weights[...,None]*s[key].softmax(-1).reshape(len(ss),m.k,m.k,5)).sum((1,2)); res['two_step_'+key+'_nll']=num(-p.gather(1,c[key][:,None]).clamp_min(1e-8).log().mean()); res['two_step_'+key+'_mae']=num(((p*torch.arange(5,device=dev)).sum(1)-c[key]).abs().mean())
        ok=c['valid'].bool(); y=s['y'].reshape(len(ss),m.k,m.k,4,v.D)
        if ok.any(): res['two_step_mean_position_mm']=num(torch.linalg.vector_norm((weights[...,None,None]*y).sum((1,2))[ok,:,:3]-c['y'][ok,:,:3],dim=-1).mean())*100
    pp=[(i,j) for group in pairs if records[group[0]]['seed']==seed for n,i in enumerate(group) for j in group[n+1:]]
    if pp:
        l=batch(records,extra,[i for i,j in pp],dev); r=batch(records,extra,[j for i,j in pp],dev); lo=forward(m,l); ro=forward(m,r)
        for key in ('peak','count'):
            truth=l[key]-r[key]; pred=exp(lo,key)-exp(ro,key); mask=truth!=0; res[key+'_cf_mae']=num((truth-pred).abs().mean()); res[key+'_zero_effect_mae']=num(truth.float().abs().mean()); res[key+'_rank']=num(((truth[mask]*pred[mask]>1e-6).float()+.5*(pred[mask].abs()<=1e-6).float()).mean()) if mask.any() else None
    return res

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda'); ap.add_argument('--epochs',type=int,default=60); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args(); dev=torch.device(a.device); torch.set_num_threads(2)
    records,trees,seq,pairs,seeds,raw=load(); old=v.ROOT/'hrwm_branch_compositional_v1'; p=v.read(old/'protocol.json'); folds=p['folds']; assert sorted(sum(folds,[]))==sorted(seeds); assert p['source_index_sha256']==v.sha(v.DATA/'branch_index.json')
    a.out.mkdir(parents=True,exist_ok=False); rows={s:dict(seed=s,nominal={k:trees[s][0,0][k] for k in ('peak','final')}) for s in seeds}
    oldrows={r['seed']:r for r in v.read(old/'rows.json')}; assert set(oldrows)==set(seeds)
    for seed in seeds: rows[seed]['old_d2']=oldrows[seed]['hierarchical_d2']; assert rows[seed]['nominal']==oldrows[seed]['nominal']
    v.dump(a.out/'protocol.json',dict(folds=folds,modes=MODES,epochs=a.epochs,source_index_sha256=v.sha(v.DATA/'branch_index.json'),script_sha256=v.sha(__file__),base_sha256=v.sha(v.__file__),development_only=True,simulator=False,objective='expected_max_conditional_mode_paths',rich_context='local_8x14_full_bounds_filter; core+mean_command_history',physical_labels='aggregate_and_set_position_supervision_only'))
    for f,held in enumerate(folds):
        train=set(seeds)-set(held); ids=np.array([i for i,r in enumerate(records) if r['seed'] in train]); ex,norm=normalize(raw,ids,dev)
        for mode in MODES:
            m=fit(records,ex,seq,pairs,train,mode,f,a.epochs,dev); torch.save(dict(state_dict=m.state_dict(),norm=norm),a.out/f'fold{f}_{mode}.pt')
            for s in held:
                for d in (1,2): rows[s][f'{mode}_d{d}']=choose(m,records,ex,trees[s],dev,d)
                rows[s][mode+'_dyn']=diagnostic(m,records,ex,seq,pairs,s,dev)
            print('[PASS FOLD]',f,mode,flush=True)
        v.dump(a.out/'partial_rows.json',list(rows.values()))
    rows=list(rows.values()); report={f'{m}_d{d}':v.metrics(rows,f'{m}_d{d}','nominal') for m in MODES for d in (1,2)}
    for label,l,r in [('rich_vs_compact','rich1_d2','compact1_d2'),('mixture_vs_single','rich3_d2','rich1_d2'),('mixture_depth','rich3_d2','rich3_d1'),('mixture_vs_masked','rich3_d2','masked3_d2'),('mixture_vs_old','rich3_d2','old_d2')]: report[label]=v.metrics(rows,l,r)
    report['dynamics']={}
    for m in MODES:
        ds=[r[m+'_dyn'] for r in rows]; report['dynamics'][m]={k:float(np.mean([d[k] for d in ds if d.get(k) is not None])) for k in sorted(set().union(*(d.keys() for d in ds)))-{'mode_weights'} if any(d.get(k) is not None for d in ds)}; report['dynamics'][m]['mode_weights']=np.mean([d['mode_weights'] for d in ds],axis=0).tolist()
    report.update(scenes=len(rows),closed_loop_tested=False,original_validation_opened=0,reserved_opened=0); v.dump(a.out/'rows.json',rows); v.dump(a.out/'summary.json',report); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
