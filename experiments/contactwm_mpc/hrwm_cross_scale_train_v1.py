"""Scene-cross-fitted shared fine/macro dynamics with synchronized bridge ablation.
Only observed state enters the model. Recorded future motor actions enter *fine*
rollouts for training/diagnostics, never macro search. Bridge spans are exact
camera-aligned subintervals of recorded manipulations; full macro targets use
original (possibly off-grid) boundaries. No simulator imports.
"""
import argparse, hashlib, itertools, json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import hrwm_branch_compositional_v1 as v

ROOT=v.ROOT/'hrwm_cross_scale_bridge46_v1'
BRIDGE_SHA='4d2bdaa980b12d52f1dd21e932e0d95081d57e93f319e5fa3227403dd6bc0042'
MODES=('macro_only','joint','consistent')
PERMS=np.array(list(itertools.permutations(range(4))))
TRIU=np.triu_indices(4)
PHASES=('select','clear','approach','descend','close','lift','transport','lower','release','retreat','settle','other')
P= len(PHASES)
SPAN=(8,16)

def phase(s):
    p=str(s).split('/')[-1]; return PHASES.index(p) if p in PHASES else P-1

def observed(a,i):
    x=np.zeros((4,v.D),np.float32);g=np.zeros(v.G,np.float32)
    x[:,:3]=a['filter_x'][i];x[:,3:6]=a['filter_size'][i]
    x[:,6:9]=a['filter_p'][i];x[:,9:12]=a['filter_v'][i]
    x[:,13]=a['visible'][i];x[:,14]=np.minimum(a['ages'][i],40)/40
    g[:25]=a['filter_q'][i];g[25]=max(0,v.H-int(a['obs_tick'][i]))/v.H
    assert np.isfinite(x).all() and np.isfinite(g).all() and (x[:,3:6]>=0).all()
    return x,g

def physical(fields,xyz,valid=True):
    pose=v.arr(fields['object_pose']); assert pose.shape==(4,7)
    pos=pose[:,:3]/.1; costs=np.linalg.norm(xyz[None,:,:]-pos[PERMS],axis=-1);rank=np.argsort(costs.sum(1));perm=PERMS[rank[0]]
    # Same conservative geometric thresholds as the information audit.
    good=bool(valid and costs[rank[0]].max()<=.6 and costs[rank[1]].sum()-costs[rank[0]].sum()>=.2)
    quat=pose[perm,3:];quat=quat/np.maximum(np.linalg.norm(quat,axis=1,keepdims=True),1e-8)
    orient=(quat[:,:,None]*quat[:,None,:])[:,TRIU[0],TRIU[1]]
    vel=v.arr(fields['object_velocity']).reshape(4,-1)[perm];assert vel.shape==(4,6),vel.shape
    edge=v.arr(fields['object_support']);assert edge.shape==(4,4)
    def per(k):return v.arr(fields[k]).reshape(4,-1)
    hand=(per('object_hand_contacts')>0).any(1);table=(per('object_table_support')>0).any(1);ground=(per('object_ground_contacts')>0).any(1)
    force=np.log1p(np.maximum(per('object_hand_normal_force'),0).sum(1))
    contact=np.stack([table,hand,ground],-1).astype(np.float32)
    return dict(physical=pos,aligned_pos=pos[perm],orient=orient,velocity=np.arcsinh(vel),edge=edge[perm][:,perm],contacts=contact[perm],force=force[perm],good=np.float32(good),assembly=np.array([edge.sum()/12,table.mean(),hand.mean()],np.float32))

def digest_state(x,g):
    h=hashlib.sha256();h.update(x.tobytes());h.update(g.tobytes());return h.digest()

def same(old,new,ignore=()):
    for k in new:
        if k not in ignore:assert np.array_equal(old[k],new[k]),('dedup mismatch',k)

def load():
    records,trees,seq,pairs,seeds=v.load()
    idx=v.read(ROOT/'bridge_index.json');summ=v.read(ROOT/'summary.json');proto=v.read(ROOT/'protocol.json')
    assert v.sha(ROOT/'bridge_index.json')==BRIDGE_SHA==summ['bridge_index_sha256']
    assert summ['exact_replay'] and len(idx)==286 and summ['observed_transition_blocks']==67889
    assert proto['source_index_sha256']==v.sha(v.DATA/'branch_index.json') and set(proto['seeds'])==set(seeds)
    extras={}; fine=[]; fmap={}; bridges=[]; bmap=set(); chains=set(); raw=0; observed_total=0
    for n,e in enumerate(idx):
        ent=e['entry'];seed=int(ent['seed']);r=int(ent['root_priority']);s=int(ent['child_priority']); assert seed in seeds
        path=Path(e['archive']);assert path.parent in (ROOT,v.ROOT/'hrwm_cross_scale_bridge8_v3') and v.sha(path)==e['npz_sha256']
        assert v.sha(e['metadata'])==e['metadata_sha256'] and v.sha(ent['file'])==ent['sha256']
        ref=v.read(ent['file']); tids=trees[seed][r,s]['ids'];assert len(tids)==len(e['macro_intervals'])==len(ref['macro_transitions'])
        with np.load(path,allow_pickle=False) as f:a={k:f[k] for k in f.files}
        ot={int(t):i for i,t in enumerate(a['obs_tick'])};pt={int(t):i for i,t in enumerate(a['physical_tick'])};actions=a['executed_actions'];score=a['score_trace'];labels=ref['executed_labels'];assert len(actions)==len(labels)==e['steps'] and len(score)==len(actions)+1
        assert np.array_equal(score,np.asarray(ref['score_trace']))
        observed_total+=len(ot)
        # Exact executed-action prefix keys; distinct decisions with identical
        # commands AND observed state are equivalent fine transitions.
        hh=hashlib.sha256();prefix=[hh.digest()]
        for ac in actions:hh.update(np.ascontiguousarray(ac).tobytes());prefix.append(hh.digest())
        xs={t:observed(a,i) for t,i in ot.items()}
        def phys(t,xyz):return physical({k[9:]:z[pt[t]] for k,z in a.items() if k.startswith('physical_object_')},xyz)
        for mid,m,tr in zip(tids,e['macro_intervals'],ref['macro_transitions']):
            rec=records[mid];same(rec,v.make_record(tr)); assert (m['start'],m['end'],m['target'])==(tr['start_step'],tr['end_step'],rec['a'])
            ex=physical(tr['physical_successor']['fields'],rec['y'][:,:3],bool(rec['valid']));ex['physical']=rec['physical']
            if mid in extras:same(extras[mid],ex)
            else:extras[mid]=ex
            tidsfine=[];ticks=m['observed_transition_blocks'];raw+=len(ticks)
            for t in ticks:
                t=int(t); assert t in ot and t+5 in ot and t in pt and t+5 in pt and m['start']<=t<t+5<=m['end']
                x,g=xs[t];y,z=xs[t+5];ac=actions[t:t+5].astype(np.float32);assert ac.shape==(5,25)
                rr=dict(seed=seed,x=x,g=g,y=y,z=z,motor=ac.reshape(125),peak=int(score[t:t+6,0].max()),count=int(score[t+5,1]),duration=np.float32(5/v.H),**phys(t+5,y[:,:3]))
                key=(seed,t,prefix[t+5],digest_state(x,g))
                if key in fmap:i=fmap[key];same(fine[i],rr)
                else:i=len(fine);fmap[key]=i;fine.append(rr)
                tidsfine.append(i)
            # Consecutive full blocks; never bridge across gaps or macro boundaries.
            for j in range(len(ticks)-3):
                if ticks[j+3]-ticks[j]==15:chains.add(tuple(tidsfine[j:j+4]))
            for span in SPAN:
                for j in range(0,len(ticks)-span+1,span):
                    if ticks[j+span-1]-ticks[j]!=5*(span-1):continue
                    ids=tuple(tidsfine[j:j+span]);start=int(ticks[j]);end=start+5*span; x,g=xs[start];y,z=xs[end];ph=phase(labels[start-1]) if start else P-1
                    key=(ids,int(m['target']),ph)
                    if key in bmap:continue
                    bmap.add(key);bridges.append(dict(seed=seed,x=x,g=g,y=y,z=z,a=int(m['target']),phase=ph,duration=np.float32((end-start)/v.H),peak=int(score[start:end+1,0].max()),count=int(score[end,1]),**phys(end,y[:,:3]),ids=ids))
        if (n+1)%50==0:print('[LOAD]',n+1,'fine unique',len(fine),'bridge',len(bridges),flush=True)
    assert raw==67889 and observed_total==91773 and len(extras)==len(records)==1026
    for i,r in enumerate(records):r.update(extras[i])
    print('[DATA]',len(fine),'unique fine transitions',len(chains),'four-block chains',len(bridges),'bridges',len(records),'macro transitions',flush=True)
    print('[IDENTITY] confident fine',sum(int(r['good']) for r in fine),'/',len(fine),'macro',sum(int(r['good']) for r in records),'/',len(records),flush=True)
    return records,trees,seq,pairs,seeds,fine,sorted(chains),bridges

class Model(nn.Module):
    def __init__(self,w=64):
        super().__init__();self.w=w
        self.motor=v.mlp(125,w,w);self.goal=v.mlp(4+P+1,w,w);self.scale=nn.Embedding(3,w)
        self.node_enc=v.mlp(v.D+1,w,w);self.edge_enc=v.mlp(2*w+7,w,w);self.rel=v.mlp(2*w,w,w)
        self.assembly=v.mlp(2*w,w,w);self.global_enc=v.mlp(4*w+v.G,w,w)
        self.duration=v.mlp(w,w,1);self.time=v.mlp(1,w,w)
        self.global_update=v.mlp(2*w,w,w);self.node_update=v.mlp(3*w,w,w)
        self.node_out=v.mlp(w,w,v.D);self.global_out=v.mlp(w,w,27);self.task=v.mlp(w,w,13)
        self.physical=v.mlp(w,w,17);self.edge_out=v.mlp(3*w,w,1)
    def run(self,x,g,kind,a=None,motor=None,phase_id=None,span=None):
        n=len(x);dev=x.device;macro=kind==0
        if not macro:
            # Fine and duration-conditioned bridge states do not contain
            # controller queue/stable labels. Visibility and age are observed.
            x=torch.cat([x[:,:,:12],torch.zeros_like(x[:,:,12:13]),x[:,:,13:15],torch.zeros_like(x[:,:,15:])],-1)
            g=torch.cat([g[:,:26],torch.zeros_like(g[:,26:])],-1)
        if kind==1:
            ac=self.motor(motor);target=torch.zeros(n,4,device=dev)
        else:
            target=F.one_hot(a,4).float();ph=torch.zeros(n,dtype=torch.long,device=dev) if phase_id is None else phase_id
            ac=self.goal(torch.cat([target,F.one_hot(ph,P).float(),torch.full((n,1),float(kind==2),device=dev)],-1))
        ac=ac+self.scale.weight[kind]
        h=self.node_enc(torch.cat([x,target[:,:,None]],-1));i=h[:,:,None,:].expand(-1,-1,4,-1);j=h[:,None,:,:].expand(-1,4,-1,-1)
        delta=x[:,None,:,:3]-x[:,:,None,:3];overlap=(x[:,:,None,3:6]+x[:,None,:,3:6])/2-delta.abs();s=x[:,:,12:13] if macro else x[:,:,8:9]
        geo=torch.cat([delta,overlap,s[:,:,None]*s[:,None,:]],-1);mask=(1-torch.eye(4,device=dev))[None,:,:,None]
        e=self.edge_enc(torch.cat([i,j,geo],-1));msg=(e*mask).sum(2)/3;h=self.rel(torch.cat([h,msg],-1))
        s=s.clamp(0,1);asm=self.assembly(torch.cat([(h*s).sum(1)/s.sum(1).clamp_min(1),(h*(1-s)).sum(1)/(1-s).sum(1).clamp_min(1)],-1))
        q=self.global_enc(torch.cat([h.mean(1),h.amax(1),asm,ac,g],-1));duration=self.duration(q).squeeze(-1).sigmoid() if macro else span
        q=self.global_update(torch.cat([q,self.time(duration[:,None])],-1));j=self.node_update(torch.cat([h,msg,q[:,None].expand(-1,4,-1)],-1));d=self.node_out(j);dg=self.global_out(q);r=self.task(q)
        y=torch.cat([x[:,:,:3]+d[:,:,:3],(x[:,:,3:6]+.2*d[:,:,3:6]).clamp_min(.001),d[:,:,6:9].softmax(-1),d[:,:,9:12],d[:,:,12:17].sigmoid(),d[:,:,17:18].sigmoid()*1.25,x[:,:,18:19],d[:,:,19:20].sigmoid()],-1)
        terminal=dg[:,26].sigmoid();z=torch.cat([g[:,:25]+dg[:,:25],(g[:,25]-duration).clamp_min(0)[:,None],dg[:,25:26].sigmoid(),terminal[:,None]],-1)
        pp=self.physical(j);quat=F.normalize(pp[:,:,3:7],dim=-1,eps=1e-6);tri=torch.triu_indices(4,4,device=dev);ori=(quat[:,:,:,None]*quat[:,:,None,:])[:,:,tri[0],tri[1]];ii=j[:,:,None].expand(-1,-1,4,-1);jj=j[:,None].expand(-1,4,-1,-1);edge=self.edge_out(torch.cat([ii,jj,e],-1)).squeeze(-1)
        return dict(y=y,z=z,duration=duration,terminal=terminal,peak=r[:,:5],count=r[:,5:10],assembly=r[:,10:13].sigmoid(),physical=y[:,:,:3]+pp[:,:,:3],orient=ori,velocity=pp[:,:,7:13],contacts=pp[:,:,13:16],force=pp[:,:,16],edge=edge)
    def forward(self,x,g,a):return self.run(x,g,0,a=a)
    def fine(self,x,g,motor):return self.run(x,g,1,motor=motor,span=torch.full((len(x),),5/v.H,device=x.device))
    def bridge(self,b):return self.run(b['x'],b['g'],2,a=b['a'],phase_id=b['phase'],span=b['duration'])

FIELDS=('physical','aligned_pos','orient','velocity','contacts','force','edge','good','assembly')
BASE=('x','g','y','z','peak','count','duration')+FIELDS

def batch(rows,ids,dev,kind):
    keys=BASE+({'macro':('a','valid','terminal'),'fine':('motor',),'bridge':('a','phase')}[kind]);return {k:torch.as_tensor(np.stack([rows[int(i)][k] for i in ids]),device=dev,dtype=torch.long if k in ('a','phase','peak','count') else torch.float32) for k in keys}

def masked_mean(x,mask):return (x.reshape(len(mask),-1).mean(1)*mask).sum()/mask.sum().clamp_min(1)

def phys_loss(o,b):
    good=b['good'];dist=torch.cdist(o['physical'],b['physical']);setloss=(dist.min(1).values.mean()+dist.min(2).values.mean())/2
    off=~torch.eye(4,device=good.device,dtype=torch.bool)
    def sm(k,t=None):return masked_mean(F.smooth_l1_loss(o[k],b[t or k],reduction='none'),good)
    return setloss+.5*sm('physical','aligned_pos')+.2*sm('orient')+.1*sm('velocity')+.1*sm('force')+.3*masked_mean(F.binary_cross_entropy_with_logits(o['edge'][:,off],b['edge'][:,off],reduction='none'),good)+.3*masked_mean(F.binary_cross_entropy_with_logits(o['contacts'],b['contacts'],reduction='none'),good)

def common(o,b):
    y=o['y'];t=b['y'];return 3*F.smooth_l1_loss(y[:,:,:3],t[:,:,:3])+F.smooth_l1_loss(y[:,:,3:12],t[:,:,3:12])+F.smooth_l1_loss(y[:,:,13:15],t[:,:,13:15])+F.smooth_l1_loss(o['z'][:,:26],b['z'][:,:26])

def fine_loss(o,b):return common(o,b)+phys_loss(o,b)+.5*F.mse_loss(o['assembly'],b['assembly'])+.3*(F.cross_entropy(o['peak'],b['peak'])+F.cross_entropy(o['count'],b['count']))
def macro_loss(o,b):return v.state_loss(o,b)+phys_loss(o,b)+masked_mean(F.smooth_l1_loss(o['y'][:,:,3:6],b['y'][:,:,3:6],reduction='none'),b['valid'])

def unroll(m,fine,paths,dev,grad=True):
    b=batch(fine,[p[0] for p in paths],dev,'fine');x,g=b['x'],b['g'];o=None
    for j in range(len(paths[0])):
        q=batch(fine,[p[j] for p in paths],dev,'fine');o=m.fine(x,g,q['motor']);x,g=o['y'],o['z']
    return o,q

def cf_loss(m,l,r):
    a=m(l['x'],l['g'],l['a']);b=m(r['x'],r['g'],r['a']);vm=l['valid']*r['valid']
    return sum(F.smooth_l1_loss(v.expected(a[k])-v.expected(b[k]),(l[k]-r[k]).float()) for k in ('peak','count'))+F.smooth_l1_loss(a['duration']-b['duration'],l['duration']-r['duration'])+masked_mean((a['y'][:,:,:3]-b['y'][:,:,:3]-l['y'][:,:,:3]+r['y'][:,:,:3]).abs(),vm)

def consistency(a,b,good):
    # Same camera state, same known option target, same fixed horizon.
    # Fine rollout uses recorded commands; detach the teacher. No future
    # observation, command array, physical labels, or actual duration is passed
    # to full macro search. This is conditional consistency, not policy rollout.
    return 3*F.smooth_l1_loss(a['y'][:,:,:3],b['y'][:,:,:3].detach())+F.smooth_l1_loss(a['y'][:,:,3:12],b['y'][:,:,3:12].detach())+.5*masked_mean(F.smooth_l1_loss(a['physical'],b['physical'].detach(),reduction='none'),good)+.5*F.mse_loss(a['assembly'],b['assembly'].detach())

def fit(records,seq,pairs,fine,chains,bridges,train,mode,fold,epochs,steps,dev):
    torch.manual_seed(v.SEED+fold);rng=np.random.default_rng(v.SEED+fold);m=Model().to(dev);opt=torch.optim.AdamW(m.parameters(),lr=8e-4,weight_decay=1e-3)
    ids=np.array([i for i,r in enumerate(records) if r['seed'] in train]);ss=[p for p in seq if records[p[0]]['seed'] in train];groups=[p for p in pairs if records[p[0]]['seed'] in train]
    fi=np.array([i for i,r in enumerate(fine) if r['seed'] in train]);ch=[p for p in chains if fine[p[0]]['seed'] in train];bi={n:[i for i,r in enumerate(bridges) if r['seed'] in train and len(r['ids'])==n] for n in SPAN};assert len(ids) and ss and groups and len(fi) and ch and all(bi.values())
    for ep in range(epochs):
        logs=[];m.train()
        for step in range(steps):
            # Fixed RNG schedule across ablations, including unused fine draws.
            ii=rng.choice(ids,48);p=[ss[j] for j in rng.integers(len(ss),size=32)];pp=[rng.choice(groups[j],2,replace=False) for j in rng.integers(len(groups),size=32)]
            ff=rng.choice(fi,64);cc=[ch[j] for j in rng.integers(len(ch),size=24)];span=SPAN[step%len(SPAN)];bb=rng.choice(bi[span],16)
            b=batch(records,ii,dev,'macro');o=m(b['x'],b['g'],b['a']);loss=macro_loss(o,b)
            a=batch(records,[i for i,j in p],dev,'macro');c=batch(records,[j for i,j in p],dev,'macro');q=m(a['x'],a['g'],a['a']);loss=loss+.5*macro_loss(m(q['y'],q['z'],c['a']),c)
            l=batch(records,[i for i,j in pp],dev,'macro');r=batch(records,[j for i,j in pp],dev,'macro');loss=loss+.5*cf_loss(m,l,r);lm=float(loss.detach());lf=lb=lc=0.
            if mode!='macro_only':
                f=batch(fine,ff,dev,'fine');fine1=fine_loss(m.fine(f['x'],f['g'],f['motor']),f);fo,ft=unroll(m,fine,cc,dev);fl=fine1+.5*fine_loss(fo,ft);loss=loss+fl;lf=float(fl.detach())
                b=batch(bridges,bb,dev,'bridge');bo=m.bridge(b);bl=fine_loss(bo,b);loss=loss+.5*bl;lb=float(bl.detach())
                if mode=='consistent' and ep>=epochs//4:
                    with torch.no_grad():teacher,_=unroll(m,fine,[bridges[i]['ids'] for i in bb],dev)
                    cl=consistency(bo,teacher,b['good']);loss=loss+.5*cl;lc=float(cl.detach())
            assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();logs.append([lm,lf,lb,lc])
        if ep==0 or (ep+1)%5==0 or ep+1==epochs:print('[EPOCH]',fold,mode,ep+1,dict(zip(('macro','fine','bridge','cross'),np.mean(logs,0).round(5).tolist())),flush=True)
    return m.eval()

@torch.no_grad()
def values(m,x,g,aa,depth,dev):
    def pred(x,g,aa):
        o=m(torch.as_tensor(x,device=dev)[None].expand(len(aa),-1,-1),torch.as_tensor(g,device=dev)[None].expand(len(aa),-1),torch.as_tensor(aa,device=dev));o['peak']=o['peak'].softmax(-1);o['count']=o['count'].softmax(-1);return {k:t.cpu().numpy() for k,t in o.items()}
    def utility(p,c,d,prefix,prior=None):
        cdf=np.cumsum(p,axis=-1)
        if prior is not None:cdf=cdf*np.cumsum(prior,axis=-1)
        pmf=np.diff(cdf,axis=-1,prepend=np.zeros_like(cdf[...,:1]));return pmf@np.maximum(np.arange(5),prefix)+.1*(c@np.arange(5))-.02*d
    o=pred(x,g,aa);prefix=float(x[:,12].sum());vals=[]
    for i in range(len(aa)):
        p,c,d=o['peak'][i],o['count'][i],o['duration'][i];val=float(utility(p,c,d,prefix));nxt=v.next_targets(o['y'][i],o['z'][i]) if depth==2 else []
        if nxt:
            q=pred(o['y'][i],o['z'][i],nxt);val=float(utility(q['peak'],q['count'],d+q['duration'],prefix,p).max())
        vals.append(val)
    return vals

def pick(a):return next(i for i,z in enumerate(a) if z>=max(a)-1e-6)
def choose(m,records,tree,dev,depth):
    roots=sorted(r for r,s in tree if s==0);first=[tree[r,0] for r in roots];rec=records[first[0]['ids'][0]];aa=first[0]['candidates'][0];assert aa==[r['targets'][0] for r in first]
    root=roots[pick(values(m,rec['x'],rec['g'],aa,depth,dev))];children=sorted(s for r,s in tree if r==root);child=children[0]
    if len(children)>1:
        rows=[tree[root,s] for s in children];rec=records[rows[0]['ids'][1]];aa=rows[0]['candidates'][1];assert aa==[r['targets'][1] for r in rows];child=children[pick(values(m,rec['x'],rec['g'],aa,1,dev))]
    row=tree[root,child];return dict(peak=row['peak'],final=row['final'],choice=[root,child])

@torch.no_grad()
def fine_diag(m,fine,chains,bridges,seed,dev):
    ids=[i for i,r in enumerate(fine) if r['seed']==seed];out=defaultdict(list)
    def add(k,z):out[k].extend(z.detach().cpu().reshape(-1).tolist())
    def errors(o,b,tag):
        add(tag+'_position_mm',torch.linalg.vector_norm(o['y'][:,:,:3]-b['y'][:,:,:3],dim=-1).mean(1)*100)
        add(tag+'_persistence_mm',torch.linalg.vector_norm(b['x'][:,:,:3]-b['y'][:,:,:3],dim=-1).mean(1)*100)
        d=torch.cdist(o['physical'],b['physical']);add(tag+'_physical_set_mm',(d.min(2).values.mean(1)+d.min(1).values.mean(1))*50)
        good=b['good'].bool();off=~torch.eye(4,device=dev,dtype=torch.bool)
        if good.any():add(tag+'_support_brier',((o['edge'][good][:,off].sigmoid()-b['edge'][good][:,off])**2).mean(1))
    for i in range(0,len(ids),256):
        b=batch(fine,ids[i:i+256],dev,'fine');errors(m.fine(b['x'],b['g'],b['motor']),b,'fine1')
    for span in SPAN:
        ids=[i for i,r in enumerate(bridges) if r['seed']==seed and len(r['ids'])==span]
        for i in range(0,len(ids),64):
            ix=ids[i:i+64];b=batch(bridges,ix,dev,'bridge');o=m.bridge(b);f,_=unroll(m,fine,[bridges[j]['ids'] for j in ix],dev);errors(f,b,'fine'+str(span));errors(o,b,'bridge'+str(span));add('cross'+str(span)+'_mm',torch.linalg.vector_norm(f['y'][:,:,:3]-o['y'][:,:,:3],dim=-1).mean(1)*100)
    return {k:float(np.mean(z)) for k,z in out.items() if z}

def atomic(path,obj):
    tmp=path.with_suffix('.tmp.json');v.dump(tmp,obj);tmp.replace(path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--device',default='cuda');ap.add_argument('--epochs',type=int,default=40);ap.add_argument('--steps',type=int,default=32);args=ap.parse_args();dev=torch.device(args.device);torch.set_num_threads(2)
    assert args.out.resolve().is_relative_to(v.ROOT.resolve()) and args.out.name=='hrwm_cross_scale_train_v1'
    records,trees,seq,pairs,seeds,fine,chains,bridges=load();old=v.read(v.ROOT/'hrwm_branch_compositional_v1/protocol.json');folds=old['folds'];assert sorted(sum(folds,[]))==sorted(seeds)
    args.out.mkdir(parents=True,exist_ok=True);prot=dict(script_sha256=v.sha(__file__),source_index_sha256=BRIDGE_SHA,base_sha256=v.sha(v.__file__),folds=folds,epochs=args.epochs,steps=args.steps,modes=MODES,spans=list(SPAN),cross_weight=.5,development_only=True,recorded_commands_training_only=True,bridge_scope='camera-aligned 8/16 block subintervals, not full macro endpoint equivalence')
    pp=args.out/'protocol.json';prot=json.loads(json.dumps(prot))
    if pp.exists():assert v.read(pp)==prot
    else:assert not any(args.out.iterdir());atomic(pp,prot)
    rows={s:dict(seed=s,nominal={k:trees[s][0,0][k] for k in ('peak','final')}) for s in seeds}
    prev=v.read(v.ROOT/'hrwm_probabilistic_v1/rows.json');assert {r['seed'] for r in prev}==set(seeds)
    for r in prev:assert rows[r['seed']]['nominal']==r['nominal'];rows[r['seed']]['compact1_d2']=r['compact1_d2']
    for fold,held in enumerate(folds):
        held=set(held);train=set(seeds)-held
        for mode in MODES:
            cp=args.out/f'fold{fold}_{mode}.pt';rp=args.out/f'fold{fold}_{mode}.json'
            if rp.exists():
                rr=v.read(rp);assert rr['checkpoint_sha256']==v.sha(cp) and {r['seed'] for r in rr['rows']}==held;rs=rr['rows']
            else:
                if cp.exists():m=Model().to(dev);m.load_state_dict(torch.load(cp,map_location=dev,weights_only=True));m.eval()
                else:
                    m=fit(records,seq,pairs,fine,chains,bridges,train,mode,fold,args.epochs,args.steps,dev);tmp=cp.with_suffix('.tmp.pt');torch.save(m.state_dict(),tmp);tmp.replace(cp)
                rs=[]
                for s in sorted(held):
                    r=dict(seed=s);r.update({f'{mode}_d{d}':choose(m,records,trees[s],dev,d) for d in (1,2)});r[mode+'_macro']=v.dynamics_diagnostic(m,records,seq,pairs,s,dev)
                    if mode!='macro_only':r[mode+'_fine']=fine_diag(m,fine,chains,bridges,s,dev)
                    rs.append(r)
                atomic(rp,dict(checkpoint_sha256=v.sha(cp),rows=rs))
            for r in rs:rows[r['seed']].update(r)
            print('[PASS FOLD]',fold,mode,len(train),len(held),flush=True)
    rows=list(rows.values());report={f'{m}_d{d}':v.metrics(rows,f'{m}_d{d}','nominal') for m in MODES for d in (1,2)}
    for name,left,right in [('joint_vs_macro','joint_d2','macro_only_d2'),('cross_vs_joint','consistent_d2','joint_d2'),('cross_vs_previous','consistent_d2','compact1_d2'),('cross_depth','consistent_d2','consistent_d1')]:report[name]=v.metrics(rows,left,right)
    for mode in MODES:
        for typ in ('macro','fine'):
            ds=[r[mode+'_'+typ] for r in rows if mode+'_'+typ in r]
            if ds:report[mode+'_'+typ]={k:float(np.mean([d[k] for d in ds if d.get(k) is not None])) for k in sorted(set().union(*(d.keys() for d in ds))) if any(d.get(k) is not None for d in ds)}
    report['paired_cross_vs_joint_dynamics']={}
    for typ in ('fine','macro'):
        names=set.intersection(*(set(r['joint_'+typ])&set(r['consistent_'+typ]) for r in rows))
        for k in sorted(names):
            if k.endswith(('mm','mae','brier','rank','f1')):
                d=np.array([r['consistent_'+typ][k]-r['joint_'+typ][k] for r in rows if r['consistent_'+typ][k] is not None and r['joint_'+typ][k] is not None]);
                if len(d):
                    rng=np.random.default_rng(v.SEED);ix=rng.integers(len(d),size=(10000,len(d)));report['paired_cross_vs_joint_dynamics'][typ+'_'+k]=dict(delta=float(d.mean()),ci95=np.percentile(d[ix].mean(1),[2.5,97.5]).tolist(),scenes=len(d))
    report.update(scenes=len(rows),unique_fine=len(fine),unique_macro=len(records),bridges=len(bridges),closed_loop_tested=False,reserved_opened=0,original_validation_opened=0)
    atomic(args.out/'rows.json',rows);atomic(args.out/'summary.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
