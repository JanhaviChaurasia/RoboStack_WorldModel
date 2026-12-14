"""Offline compositional macro dynamics on verified intermediate trees; no simulator imports.
All model inputs are observation-derived. Scene-cross-fitted development evaluation.
"""
import argparse, hashlib, json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path('experiments/contactwm_mpc/runs')
DATA=ROOT/'hrwm_intermediate_branch_expanded_v1'
CFG=ROOT/'hrwm_multiscale_v2/configuration.json'
PROTO=ROOT/'hierarchical_transitions96_v1/protocol.json'
SEED=2026121046
H=1795.
D=20; G=28
# node: xyz[0:3], size[3:6], mode[6:9], velocity[9:12], stable[12],
# visible[13], age[14], retry[15], suffix[16], queue position[17], rank[18], eligible[19]
# global: commanded q[0:25], remaining[25], retries[26], done[27]
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v): Path(p).write_text(json.dumps(v,indent=2,allow_nan=False))
def arr(v):
    a=np.asarray(v,np.float32); assert np.isfinite(a).all(); return a

def choices(b, minimum=250):
    o=list(map(int,b['order'])); c=int(b['cursor']); s=set(b['stable'])
    if b['done'] or b['phase']!='select' or b['remaining']<minimum or not 0<=c<len(o) or len(set(o))!=len(o): return []
    a=[i for i in o[c:] if i not in s and b['object_retries'][i]<=2]
    return a if a and a[0]==o[c] else []

def encode(b):
    x=np.zeros((4,D),np.float32); g=np.zeros(G,np.float32)
    x[:,:3]=arr(b['xyz'])/.1
    bounds=arr(b['bounds']).reshape(4,2,3)
    x[:,3:6]=(bounds[:,1]-bounds[:,0])/.1
    assert (x[:,3:6]>=0).all(), 'Unexpected bounds orientation'
    x[:,6:9]=arr(b['filter']['p']); x[:,9:12]=arr(b['filter']['v'])
    x[list(b['stable']),12]=1; x[:,13]=arr(b['visible']); x[:,14]=np.minimum(arr(b['ages']),40)/40
    x[:,15]=np.minimum(arr(b['object_retries']),4)/4
    o=list(map(int,b['order'])); c=int(b['cursor']); x[:,17:19]=1.25
    for j,i in enumerate(o[max(0,c):]): x[i,16]=1; x[i,17]=j/4
    for j,i in enumerate(b['rank']): x[int(i),18]=j/4
    if 1<=len(b['stable'])<=2: x[choices(b),19]=1
    g[:25]=arr(b['q']); g[25]=max(0,float(b['remaining']))/H; g[26]=min(10,float(b['retries']))/10
    g[27]=float(b['done'] or b['phase']!='select')
    return x,g

def make_record(t):
    x,g=encode(t['initial']); suc=t['successor']; ok=suc is not None
    y,z=encode(suc) if ok else (np.zeros_like(x),np.zeros_like(g))
    terminal=not ok or t['endpoint_reason']!='selection' or bool(z[27])
    z[27]=float(terminal)
    if terminal: y[:,19]=0
    phys=t['physical_successor']; fields=phys['fields']; pose=arr(phys['xyz']).reshape(4,3)/.1
    # Physical order is not assumed to match visual identity. Set-valued positions,
    # aggregate contact counts, and official scores are used as labels only.
    edge=arr(fields['object_support']).sum()/12
    table=arr(fields['object_table_support']).sum()/4
    hand=(arr(fields['object_hand_contacts'])>0).sum()/4
    labels=arr([edge,table,hand]); assert (labels>=0).all() and (labels<=1).all()
    a=int(t['goal']['object']); assert 0<=a<4
    p=int(t['local_peak']); c=int(t['endpoint_count']); assert 0<=p<=4 and 0<=c<=4
    return dict(x=x,g=g,a=a,y=y,z=z,valid=float(ok),duration=float(t['duration_ticks'])/H,
                peak=p,count=c,terminal=float(terminal),physical=pose,assembly=labels)

def load():
    manifest=read(DATA/'protocol.json'); index=read(DATA/'branch_index.json'); cfg=read(CFG); proto=read(PROTO)
    train=set(cfg['macro_train']); val=set(cfg['macro_validation']); reserved=set(proto['reserved_seeds']); seeds=manifest['seeds']
    assert len(seeds)==46 and set(seeds)<=train and not set(seeds)&(val|reserved)
    assert sha(CFG)==manifest['configuration_sha256'] and sha(PROTO)==manifest['source_macro_protocol_sha256']
    assert len(index)==286 and len({(e['seed'],e['root_priority'],e['child_priority']) for e in index})==286
    records=[]; keymap={}; trees=defaultdict(dict); sequences=set(); pairs=defaultdict(list)
    for e in index:
        seed=int(e['seed']); assert seed in seeds and seed not in val|reserved
        path=Path(e['file']); assert path.parent in (DATA,ROOT/'hrwm_intermediate_branch_pilot12_v1')
        assert path.name==f"{seed}_r{e['root_priority']}_s{e['child_priority']}.json" and sha(path)==e['sha256']
        row=read(path); assert (row['seed'],row['root_priority'],row['child_priority'])==(seed,e['root_priority'],e['child_priority'])
        events={v['step']:v for v in row['events']}; ids=[]
        for t in row['macro_transitions']:
            event=events[t['start_step']]; assert event['belief']==t['initial']
            group=(seed,event['generated_prefix']); k=group+(int(t['goal']['object']),)
            rec=make_record(t)
            if k in keymap:
                j=keymap[k]; old=records[j]
                for name in rec:
                    assert np.array_equal(old[name],rec[name]), ('Inconsistent repeated edge',seed,k,name)
            else:
                j=len(records); keymap[k]=j; records.append(dict(rec,seed=seed)); pairs[group].append(j)
            ids.append(j)
        for a,b in zip(ids,ids[1:]):
            if records[a]['valid'] and not records[a]['terminal']:
                assert np.array_equal(records[a]['y'],records[b]['x']) and np.array_equal(records[a]['z'],records[b]['g'])
                sequences.add((a,b))
        tree=dict(ids=ids,peak=int(row['result']['max_placed']),final=int(row['result']['final_count']),
                  targets=[int(t['goal']['object']) for t in row['macro_transitions'][:2]],
                  candidates=[v['candidates'] for v in row['events'][:2]],
                  prefix=int(row['macro_transitions'][0]['prefix_peak']))
        trees[seed][(e['root_priority'],e['child_priority'])]=tree
    assert set(trees)==set(seeds)
    print('[DATA]',len(seeds),'scenes',len(records),'unique edges',len(sequences),'adjacent edge pairs',sum(len(v)>1 for v in pairs.values()),'matched action groups',flush=True)
    return records,trees,sorted(sequences),[v for v in pairs.values() if len(v)>1],seeds

def mlp(a,b,c): return nn.Sequential(nn.Linear(a,b),nn.LayerNorm(b),nn.SiLU(),nn.Linear(b,c))
class Model(nn.Module):
    def __init__(self,mode,w=64):
        super().__init__(); self.mode=mode
        self.enc=mlp(D+1,w,w); self.edge=mlp(2*w+7,w,w); self.rel=mlp(2*w,w,w)
        self.assembly=mlp(2*w,w,w); self.scene=mlp(3*w+G,w,w); self.flat=mlp(4*w+G,w,w)
        self.node=mlp(2*w,w,D); self.glob=mlp(w,w,28); self.head=mlp(w,w,14)
        self.phys=mlp(2*w,w,3)
    def forward(self,x,g,a):
        action=F.one_hot(a,4).float(); action=action*0 if self.mode=='masked' else action
        h=self.enc(torch.cat((x,action[:,:,None]),-1))
        if self.mode=='flat':
            scene=self.flat(torch.cat((h.flatten(1),g),-1))
        else:
            i=h[:,:,None,:].expand(-1,-1,4,-1); j=h[:,None,:,:].expand(-1,4,-1,-1)
            delta=x[:,None,:,:3]-x[:,:,None,:3]; overlap=(x[:,:,None,3:6]+x[:,None,:,3:6])/2-delta.abs()
            geo=torch.cat((delta,overlap,x[:,:,None,12:13]*x[:,None,:,12:13]),-1)
            msg=self.edge(torch.cat((i,j,geo),-1)); mask=(1-torch.eye(4,device=x.device))[None,:,:,None]
            h=self.rel(torch.cat((h,(msg*mask).sum(2)/3),-1))
            s=x[:,:,12:13].clamp(0,1)
            pooled=(h*s).sum(1)/s.sum(1).clamp_min(1); free=(h*(1-s)).sum(1)/(1-s).sum(1).clamp_min(1)
            assembly=self.assembly(torch.cat((pooled,free),-1))
            scene=self.scene(torch.cat((h.mean(1),h.amax(1),assembly,g),-1))
        joint=torch.cat((h,scene[:,None,:].expand(-1,4,-1)),-1); d=self.node(joint); dg=self.glob(scene); r=self.head(scene)
        duration=torch.sigmoid(dg[:,25]); terminal=torch.sigmoid(dg[:,27]);
        # Geometry, contact belief, assembly membership and opportunities all recur.
        y=torch.cat((x[:,:,:3]+d[:,:,:3],x[:,:,3:6],d[:,:,6:9].softmax(-1),d[:,:,9:12],d[:,:,12:17].sigmoid(),d[:,:,17:18].sigmoid()*1.25,x[:,:,18:19],d[:,:,19:20].sigmoid()),-1)
        z=torch.cat((g[:,:25]+dg[:,:25],(g[:,25]-duration).clamp_min(0)[:,None],dg[:,26:27].sigmoid(),terminal[:,None]),-1)
        return dict(y=y,z=z,duration=duration,terminal=terminal,peak=r[:,:5],count=r[:,5:10],assembly=r[:,10:13].sigmoid(),physical=y[:,:,:3]+self.phys(joint))

def expected(logits): return (logits.softmax(-1)*torch.arange(5,device=logits.device)).sum(-1)
def state_loss(o,b):
    y,z=o['y'],o['z']; valid=b['valid']; denom=valid.sum().clamp_min(1)
    def masked(v): return (v.reshape(len(valid),-1).mean(-1)*valid).sum()/denom
    state=masked(F.smooth_l1_loss(y[:,:,:3],b['y'][:,:,:3],reduction='none'))*3
    state+=masked(F.smooth_l1_loss(y[:,:,6:12],b['y'][:,:,6:12],reduction='none'))
    state+=masked(F.binary_cross_entropy(y[:,:,12:17].clamp(1e-6,1-1e-6),b['y'][:,:,12:17].clamp(0,1),reduction='none'))
    state+=masked(F.smooth_l1_loss(y[:,:,17:18],b['y'][:,:,17:18],reduction='none'))
    state+=masked(F.binary_cross_entropy(y[:,:,19].clamp(1e-6,1-1e-6),b['y'][:,:,19],reduction='none'))
    state+=masked(F.smooth_l1_loss(z[:,:27],b['z'][:,:27],reduction='none'))
    # Symmetric set loss: no unverified visual/physical identity correspondence.
    dist=torch.cdist(o['physical'],b['physical']); physical=(dist.min(1).values.mean()+dist.min(2).values.mean())/2
    return state+physical+.5*F.mse_loss(o['assembly'],b['assembly'])+2*F.smooth_l1_loss(o['duration'],b['duration'])+F.binary_cross_entropy(o['terminal'].clamp(1e-6,1-1e-6),b['terminal'])+F.cross_entropy(o['peak'],b['peak'])+F.cross_entropy(o['count'],b['count'])

def batch(records,ids,dev):
    keys=[k for k in records[0] if k!='seed']; return {k:torch.as_tensor(np.stack([records[i][k] for i in ids]),device=dev,dtype=torch.long if k in ('a','peak','count') else torch.float32) for k in keys}
def forward(m,b): return m(b['x'],b['g'],b['a'])

def fit(records,seq,pairs,train,mode,fold,epochs,dev):
    torch.manual_seed(SEED+fold); rng=np.random.default_rng(SEED+fold)
    model=Model(mode).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-3)
    ids=np.array([i for i,r in enumerate(records) if r['seed'] in train]); seq=[(i,j) for i,j in seq if records[i]['seed'] in train]
    groups=[g for g in pairs if records[g[0]]['seed'] in train]; assert seq and groups
    for ep in range(epochs):
        losses=[]
        for ii in np.array_split(rng.permutation(ids),max(1,math.ceil(len(ids)/64))):
            b=batch(records,ii,dev); o=forward(model,b); loss=state_loss(o,b)
            ss=[seq[k] for k in rng.integers(len(seq),size=len(ii))]; a=batch(records,[i for i,j in ss],dev); c=batch(records,[j for i,j in ss],dev)
            q=forward(model,a); rollout=model(q['y'],q['z'],c['a']); loss=loss+.5*state_loss(rollout,c)
            pp=[rng.choice(groups[k],2,replace=False) for k in rng.integers(len(groups),size=len(ii))]
            l=batch(records,[v[0] for v in pp],dev); r=batch(records,[v[1] for v in pp],dev); lo=forward(model,l); ro=forward(model,r)
            cf=F.smooth_l1_loss(expected(lo['peak'])-expected(ro['peak']),(l['peak']-r['peak']).float())+F.smooth_l1_loss(expected(lo['count'])-expected(ro['count']),(l['count']-r['count']).float())
            cf+=F.smooth_l1_loss(lo['duration']-ro['duration'],l['duration']-r['duration'])
            vm=l['valid']*r['valid']; cf+=((lo['y'][:,:,:3]-ro['y'][:,:,:3]-l['y'][:,:,:3]+r['y'][:,:,:3]).abs().mean((1,2))*vm).sum()/vm.sum().clamp_min(1)
            loss+=.5*cf; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); losses.append(float(loss.detach()))
        if ep==0 or (ep+1)%10==0 or ep+1==epochs: print('[EPOCH]',fold,mode,ep+1,round(float(np.mean(losses)),5),flush=True)
    return model.eval()

# Imagined actions derive only from the model's own predicted next state.
def next_targets(y,z):
    if z[27]>=.5 or z[25]*H<1: return []
    suffix=[i for i in range(4) if y[i,16]>=.5]; suffix.sort(key=lambda i:(y[i,17],i))
    if not suffix: return []
    nominal=suffix[0]
    eligible=[i for i in suffix if y[i,19]>=.5 and y[i,12]<.5 and y[i,15]<=.625]
    if z[25]*H>=250 and 1<=int((y[:,12]>=.5).sum())<=2 and nominal in eligible: return eligible
    return [nominal]

def predict(m,x,g,targets,dev):
    with torch.no_grad():
        a=torch.as_tensor(targets,device=dev); xx=torch.as_tensor(x,device=dev,dtype=torch.float32)[None].expand(len(a),-1,-1); gg=torch.as_tensor(g,device=dev,dtype=torch.float32)[None].expand(len(a),-1)
        o=m(xx,gg,a); out={k:v.cpu().numpy() for k,v in o.items()}; out['peak']=expected(o['peak']).cpu().numpy(); out['count']=expected(o['count']).cpu().numpy()
    return [{k:v[i] for k,v in out.items()} for i in range(len(a))]
def score(p,c,d): return float(p+.10*c-.02*d)
def choose(m,records,tree,dev,depth):
    roots=sorted(r for r,s in tree if s==0); first=[tree[r,0] for r in roots]; initial=records[first[0]['ids'][0]]; x,g=initial['x'],initial['g']
    targets=first[0]['candidates'][0]; assert targets==[v['targets'][0] for v in first]
    predictions=predict(m,x,g,targets,dev)
    # No official prefix score input. Root estimated stable count is the lower-bound proxy.
    prefix=float(x[:,12].sum()); values=[]; planned=[]
    for v in predictions:
        best=score(max(prefix,v['peak']),v['count'],v['duration']); target=None
        if depth==2:
            actions=next_targets(v['y'],v['z'])
            if actions:
                candidates=predict(m,v['y'],v['z'],actions,dev)
                vals=[score(max(prefix,v['peak'],u['peak']),u['count'],v['duration']+u['duration']) for u in candidates]
                k=int(np.argmax(vals)); best=vals[k]; target=actions[k]
        values.append(best); planned.append(target)
    k=next(i for i,v in enumerate(values) if v>=max(values)-1e-6); r=roots[k]; children=sorted(s for rr,s in tree if rr==r)
    # Offline receding-horizon replay: after root choice, use only the actual *observed*
    # child state and candidate set, exactly as replanning would after executing it.
    s=0; open_s=0; unavailable=False
    if len(children)>1:
        cs=[tree[r,j] for j in children]; start=records[cs[0]['ids'][1]]; ca=cs[0]['candidates'][1]; assert ca==[v['targets'][1] for v in cs]
        cp=predict(m,start['x'],start['g'],ca,dev); prefix2=float(start['x'][:,12].sum())
        cv=[score(max(prefix2,u['peak']),u['count'],u['duration']) for u in cp]; s=children[next(i for i,v in enumerate(cv) if v>=max(cv)-1e-6)]
    if planned[k] is not None:
        matches=[j for j in children if len(tree[r,j]['targets'])>1 and tree[r,j]['targets'][1]==planned[k]]
        if matches: open_s=matches[0]
        else: unavailable=True
    v=tree[r,s]; op=tree[r,open_s]
    return dict(peak=v['peak'],final=v['final'],choice=[r,s],open_peak=op['peak'],open_final=op['final'],open_choice=[r,open_s],predicted_child=planned[k],unavailable=unavailable,root_values=values)

@torch.no_grad()
def dynamics_diagnostic(m,records,seq,pairs,seed,dev):
    ids=[i for i,r in enumerate(records) if r['seed']==seed]; b=batch(records,ids,dev); o=forward(m,b)
    valid=b['valid'].bool(); result={}
    def num(v): return float(v.detach().cpu())
    def err(p,t): return num((p-t).abs().mean())
    result['local_peak_mae']=err(expected(o['peak']),b['peak']); result['count_mae']=err(expected(o['count']),b['count'])
    result['duration_mae_ticks']=err(o['duration'],b['duration'])*H
    result['assembly_contact_mae']=err(o['assembly'],b['assembly'])
    result['successor_belief_position_mm']=num(torch.linalg.vector_norm(o['y'][valid,:,:3]-b['y'][valid,:,:3],dim=-1).mean())*100 if valid.any() else None
    result['successor_persistence_mm']=num(torch.linalg.vector_norm(b['x'][valid,:,:3]-b['y'][valid,:,:3],dim=-1).mean())*100 if valid.any() else None
    sel=(o['y'][valid,:,19]>=.5); truth=b['y'][valid,:,19].bool(); tp=(sel&truth).sum(); den=sel.sum()+truth.sum()
    result['candidate_mask_f1']=num(2*tp/den) if den>0 else None
    ss=[(i,j) for i,j in seq if records[i]['seed']==seed]
    if ss:
        a=batch(records,[i for i,j in ss],dev); c=batch(records,[j for i,j in ss],dev); q=forward(m,a); v=m(q['y'],q['z'],c['a']); ok=c['valid'].bool()
        result['two_step_local_peak_mae']=err(expected(v['peak']),c['peak']); result['two_step_count_mae']=err(expected(v['count']),c['count'])
        result['two_step_belief_position_mm']=num(torch.linalg.vector_norm(v['y'][ok,:,:3]-c['y'][ok,:,:3],dim=-1).mean())*100 if ok.any() else None
    pp=[(i,j) for group in pairs if records[group[0]]['seed']==seed for k,i in enumerate(group) for j in group[k+1:]]
    if pp:
        l=batch(records,[i for i,j in pp],dev); r=batch(records,[j for i,j in pp],dev); lo=forward(m,l); ro=forward(m,r)
        for field in ('peak','count'):
            actual=l[field]-r[field]; pred=expected(lo[field])-expected(ro[field]); informative=actual!=0
            result[field+'_cf_mae']=err(pred,actual); result[field+'_zero_effect_mae']=num(actual.float().abs().mean())
            result[field+'_informative_pairs']=int(informative.sum())
            result[field+'_rank']=num(((pred[informative]*actual[informative]>1e-6).float()+.5*(pred[informative].abs()<=1e-6).float()).mean()) if informative.any() else None
    return result

def metrics(rows,name,against):
    x=np.asarray([r[name]['peak']-r[against]['peak'] for r in rows]); y=np.asarray([r[name]['final']-r[against]['final'] for r in rows]); rng=np.random.default_rng(SEED); ids=rng.integers(len(rows),size=(10000,len(rows)))
    return dict(mean_peak=float(np.mean([r[name]['peak'] for r in rows])),mean_final=float(np.mean([r[name]['final'] for r in rows])),gain=float(x.mean()),ci95=np.percentile(x[ids].mean(1),[2.5,97.5]).tolist(),final_gain=float(y.mean()),final_ci95=np.percentile(y[ids].mean(1),[2.5,97.5]).tolist(),wins=int((x>0).sum()),losses=int((x<0).sum()),ties=int((x==0).sum()))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--epochs',type=int,default=60); ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); args=ap.parse_args()
    records,trees,seq,pairs,seeds=load(); dev=torch.device(args.device); torch.set_num_threads(2); args.out.mkdir(parents=True,exist_ok=False)
    folds=np.array_split(np.random.default_rng(SEED).permutation(sorted(seeds)),4); allrows={s:dict(seed=s,nominal={k:trees[s][0,0][k] for k in ('peak','final')}) for s in seeds}
    dump(args.out/'protocol.json',dict(folds=[v.tolist() for v in folds],epochs=args.epochs,modes=['flat','hierarchical','masked'],source_index_sha256=sha(DATA/'branch_index.json'),script_sha256=sha(__file__),development_only=True,reserved_opened=0,original_validation_opened=0,simulation=False))
    for fold,held in enumerate(folds):
        held=set(map(int,held)); train=set(seeds)-held; assert not train&held
        for mode in ['flat','hierarchical','masked']:
            m=fit(records,seq,pairs,train,mode,fold,args.epochs,dev)
            torch.save(m.state_dict(),args.out/f'fold{fold}_{mode}.pt')
            for s in sorted(held):
                for depth in [1,2]: allrows[s][f'{mode}_d{depth}']=choose(m,records,trees[s],dev,depth)
                allrows[s][mode+'_dynamics']=dynamics_diagnostic(m,records,seq,pairs,s,dev)
                if mode=='masked':
                    vals=allrows[s]['masked_d1']['root_values']; assert max(vals)-min(vals)<1e-5,('mask leakage',s,vals)
            print('[PASS FOLD]',fold,mode,'train',len(train),'held',len(held),flush=True)
        dump(args.out/'partial_rows.json',list(allrows.values()))
    rows=list(allrows.values()); names=[f'{m}_d{d}' for m in ('flat','hierarchical','masked') for d in (1,2)]
    result={n:metrics(rows,n,'nominal') for n in names}
    result['hierarchical_depth_gain']=metrics(rows,'hierarchical_d2','hierarchical_d1'); result['hierarchical_vs_masked']=metrics(rows,'hierarchical_d2','masked_d2'); result['hierarchical_vs_flat']=metrics(rows,'hierarchical_d2','flat_d2')
    result['open_loop']={m:dict(mean_peak=float(np.mean([r[m]['open_peak'] for r in rows])),mean_final=float(np.mean([r[m]['open_final'] for r in rows])),unavailable=sum(r[m]['unavailable'] for r in rows)) for m in ('flat_d2','hierarchical_d2','masked_d2')}
    result['dynamics_scene_mean']={}
    for mode in ('flat','hierarchical','masked'):
        ds=[r[mode+'_dynamics'] for r in rows]; result['dynamics_scene_mean'][mode]={k:float(np.mean([d[k] for d in ds if d.get(k) is not None])) for k in sorted(set().union(*(d.keys() for d in ds))) if any(d.get(k) is not None for d in ds)}
    result.update(scenes=len(rows),unique_edges=len(records),closed_loop_tested=False,original_validation_opened=0,reserved_opened=0)
    dump(args.out/'rows.json',rows); dump(args.out/'summary.json',result); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
