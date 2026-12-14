"""Controlled local transition-outcome information audit. NOT a deployable planner.
Same architecture/folds/optimization for compact, richer observed, and physical oracle.
True physical features only at the current boundary, only in the diagnostic oracle.
"""
import argparse, itertools, json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from . import hrwm_branch_compositional_v1 as v

MODES=('compact','rich_observed','physical_oracle')
PERMS=np.array(list(itertools.permutations(range(4))))

def extras(t):
    b=t['initial']; p=t['physical_initial']['fields']
    hist=v.arr(b['history']).transpose(1,0,2)
    assert hist.shape==(4,8,164)
    obs=np.concatenate([v.arr(b['bounds']).reshape(4,6)/.1,
                        v.arr(b['filter']['x']),v.arr(b['filter']['size'])],-1)
    glob=np.concatenate([v.arr(b['core_state']).reshape(-1),v.arr(b['core_q']).reshape(-1),v.arr(b['rotation']).reshape(-1)])
    pose=v.arr(p['object_pose']); assert pose.shape==(4,7)
    costs=np.linalg.norm(v.arr(b['xyz'])[None,:,:]-pose[PERMS,:3],axis=-1)
    ranks=np.argsort(costs.sum(1)); perm=PERMS[ranks[0]]
    good=bool(costs[ranks[0]].max()<=.06 and costs[ranks[1]].sum()-costs[ranks[0]].sum()>=.02)
    quat=pose[perm,3:]; quat=quat/np.maximum(np.linalg.norm(quat,axis=1,keepdims=True),1e-8)
    # Quaternion outer products avoid q versus -q ambiguity; no convention assumed.
    qi,qj=np.triu_indices(4); q=(quat[:,:,None]*quat[:,None,:])[:,qi,qj]
    edge=v.arr(p['object_support'])[perm][:,perm]
    def get(k): return v.arr(p[k]).reshape(4,-1)[perm]
    phys=np.concatenate([pose[perm,:3]/.1,q,get('object_velocity'),get('object_bounds')/.1,
                         edge,edge.T,get('object_table_support'),get('object_ground_contacts'),
                         get('object_hand_contacts'),get('object_hand_normal_force')],axis=-1)
    return dict(hist=hist,obs=obs,glob=glob,phys=phys,good=np.float32(good))

def load():
    records,trees,seq,pairs,seeds=v.load(); extra={}
    for e in v.read(v.DATA/'branch_index.json'):
        seed=int(e['seed']); path=Path(e['file']); assert v.sha(path)==e['sha256']
        raw=v.read(path); tree=trees[seed][e['root_priority'],e['child_priority']]
        assert len(tree['ids'])==len(raw['macro_transitions'])
        for idx,t in zip(tree['ids'],raw['macro_transitions']):
            r=v.make_record(t)
            assert all(np.array_equal(records[idx][k],value) for k,value in r.items())
            ex=extras(t)
            if idx in extra: assert all(np.array_equal(extra[idx][k],value) for k,value in ex.items())
            else: extra[idx]=ex
    assert len(extra)==len(records)
    arrays={k:np.stack([extra[i][k] for i in range(len(records))]) for k in extra[0]}
    children=defaultdict(list)
    for seed,tree in trees.items():
        for root in sorted({r for r,s in tree}):
            ids=sorted(s for r,s in tree if r==root)
            if len(ids)>1:
                group=[tree[root,s]['ids'][1] for s in ids]
                assert len(set(group))==len(group)
                assert all(np.array_equal(records[group[0]]['x'],records[i]['x']) and np.array_equal(records[group[0]]['g'],records[i]['g']) for i in group)
                assert all(np.array_equal(arrays[k][group[0]],arrays[k][i]) for k in arrays for i in group)
                children[seed].append((root,ids,group))
    print('[IDENTITY]',int(arrays['good'].sum()),'/',len(records),'confident state alignments; oracle-only channels masked otherwise',flush=True)
    print('[CHILD GROUPS]',sum(map(len,children.values())),flush=True)
    return records,trees,pairs,seeds,arrays,children

class Audit(nn.Module):
    def __init__(self,arrays,w=64):
        super().__init__()
        self.base=nn.Linear(v.D+1,w)
        self.hist=nn.GRU(arrays['hist'].shape[-1],32,batch_first=True)
        self.extra=v.mlp(32+arrays['obs'].shape[-1],w,w)
        self.phys=v.mlp(arrays['phys'].shape[-1]+1,w,w)
        self.node_norm=nn.LayerNorm(w)
        self.global_extra=v.mlp(arrays['glob'].shape[-1],w,w)
        self.edge=v.mlp(2*w+7,w,w)
        self.rel=v.mlp(2*w,w,w)
        self.assembly=v.mlp(2*w,w,w)
        self.scene=v.mlp(4*w+v.G,w,w)
        self.head=v.mlp(w,w,11)
    def forward(self,b,e,mode):
        x,g,a=b['x'],b['g'],b['a']; n=len(x)
        h=self.base(torch.cat([x,F.one_hot(a,4).float()[:,:,None]],-1))
        _,hist=self.hist(e['hist'].reshape(n*4,8,164)); hist=hist[-1].reshape(n,4,32)
        rich=self.extra(torch.cat([hist,e['obs']],-1))
        good=e['good'][:,None,None].expand(-1,4,1)
        phys=self.phys(torch.cat([e['phys']*good,good],-1))*good
        use_rich=float(mode!='compact'); use_phys=float(mode=='physical_oracle')
        h=F.silu(self.node_norm(h+use_rich*rich+use_phys*phys))
        i=h[:,:,None,:].expand(-1,-1,4,-1); j=h[:,None,:,:].expand(-1,4,-1,-1)
        delta=x[:,None,:,:3]-x[:,:,None,:3]
        overlap=(x[:,:,None,3:6]+x[:,None,:,3:6])/2-delta.abs()
        geo=torch.cat([delta,overlap,x[:,:,None,12:13]*x[:,None,:,12:13]],-1)
        mask=(1-torch.eye(4,device=x.device))[None,:,:,None]
        msg=(self.edge(torch.cat([i,j,geo],-1))*mask).sum(2)/3
        h=self.rel(torch.cat([h,msg],-1)); s=x[:,:,12:13].clamp(0,1)
        asm=self.assembly(torch.cat([(h*s).sum(1)/s.sum(1).clamp_min(1),(h*(1-s)).sum(1)/(1-s).sum(1).clamp_min(1)],-1))
        q=self.scene(torch.cat([h.mean(1),h.amax(1),asm,use_rich*self.global_extra(e['glob']),g],-1))
        o=self.head(q); return o[:,:5],o[:,5:10],o[:,10].sigmoid()

def normalize(arrays,ids,dev):
    result={}
    for k,x in arrays.items():
        if k=='good': result[k]=torch.as_tensor(x,device=dev); continue
        # Standardize feature channels only using the training scenes.
        z=x[ids]
        if k=='phys': z=z[arrays['good'][ids].astype(bool)]; assert len(z)>0
        axes=tuple(range(z.ndim-1)); mu=z.mean(axes); sd=z.std(axes).clip(.01)
        result[k]=torch.as_tensor(np.clip((x-mu)/sd,-10,10),device=dev)
    return result

def get(records,extra,ids,dev):
    return v.batch(records,ids,dev),{k:x[ids] for k,x in extra.items()}

def train(records,extra,ids,groups,arrays,mode,fold,epochs,dev):
    torch.manual_seed(v.SEED+fold); rng=np.random.default_rng(v.SEED+fold)
    model=Audit(arrays).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-3)
    for epoch in range(epochs):
        model.train(); losses=[]
        for ix in np.array_split(rng.permutation(ids),math.ceil(len(ids)/64)):
            b,e=get(records,extra,ix,dev); p,c,d=model(b,e,mode)
            loss=F.cross_entropy(p,b['peak'])+F.cross_entropy(c,b['count'])+2*F.smooth_l1_loss(d,b['duration'])
            selected=[rng.choice(groups[k],2,replace=False) for k in rng.integers(len(groups),size=len(ix))]
            l,le=get(records,extra,[i for i,j in selected],dev); r,re=get(records,extra,[j for i,j in selected],dev)
            lp,lc,ld=model(l,le,mode); rp,rc,rd=model(r,re,mode)
            cf=F.smooth_l1_loss(v.expected(lp)-v.expected(rp),(l['peak']-r['peak']).float())+F.smooth_l1_loss(v.expected(lc)-v.expected(rc),(l['count']-r['count']).float())+F.smooth_l1_loss(ld-rd,l['duration']-r['duration'])
            loss=loss+.5*cf; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); losses.append(float(loss.detach()))
        if epoch==0 or (epoch+1)%15==0: print('[EPOCH]',fold,mode,epoch+1,round(float(np.mean(losses)),4),flush=True)
    return model.eval()

@torch.no_grad()
def eval_scene(model,records,extra,tree,groups,mode,dev):
    result=[]
    for root,children,ids in groups:
        b,e=get(records,extra,ids,dev); p,c,d=model(b,e,mode)
        prefix=b['x'][:,:,12].sum(1)
        pred=torch.maximum(prefix,v.expected(p))+.1*v.expected(c)-.02*d
        actual=torch.maximum(prefix,b['peak'].float())+.1*b['count'].float()-.02*b['duration']
        pi,ci=v.expected(p),v.expected(c)
        pred=pred.cpu().numpy(); actual=actual.cpu().numpy(); k=int(np.argmax(pred))
        i,j=np.triu_indices(len(ids),1); pd=pred[i]-pred[j]; td=actual[i]-actual[j]; info=(np.abs(td)>.03)
        ok=float(((pd[info]*td[info]>1e-8)+.5*(np.abs(pd[info])<=1e-6)).mean()) if info.any() else None
        row=dict(root=root,identity_confident=bool(e['good'].all()),rank=ok,informative_pairs=int(info.sum()),regret=float(actual.max()-actual[k]),
                 peak_mae=float((pi-b['peak']).abs().mean()),count_mae=float((ci-b['count']).abs().mean()),
                 choice=children[k],episode_peak=tree[root,children[k]]['peak'],episode_final=tree[root,children[k]]['final'])
        result.append(row)
    return result

def summarize(rows,mode,confident=False):
    vals=[]
    for r in rows:
        groups=[g for g in r[mode] if not confident or g['identity_confident']]
        if not groups: continue
        vals.append({k:float(np.mean([g[k] for g in groups if g[k] is not None])) for k in ('rank','regret','peak_mae','count_mae','episode_peak','episode_final') if any(g[k] is not None for g in groups)})
    return dict(scenes=len(vals),**{k:float(np.mean([r[k] for r in vals if k in r])) for k in sorted(set().union(*(r.keys() for r in vals)))})

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda'); ap.add_argument('--epochs',type=int,default=60); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args()
    torch.set_num_threads(2); dev=torch.device(a.device)
    records,trees,pairs,seeds,arrays,children=load()
    old=v.read(v.ROOT/'hrwm_branch_compositional_v1'/'protocol.json'); folds=old['folds']; assert sorted(sum(folds,[]))==sorted(seeds)
    a.out.mkdir(parents=True,exist_ok=False); rows={s:{'seed':s} for s in seeds}
    v.dump(a.out/'protocol.json',dict(folds=folds,epochs=a.epochs,modes=MODES,script_sha256=v.sha(__file__),source_index_sha256=v.sha(v.DATA/'branch_index.json'),physical_oracle_diagnostic_only=True))
    for f,held in enumerate(folds):
        train_seeds=set(seeds)-set(held); ids=np.array([i for i,r in enumerate(records) if r['seed'] in train_seeds]); groups=[g for g in pairs if records[g[0]]['seed'] in train_seeds]; assert groups
        ex=normalize(arrays,ids,dev)
        for mode in MODES:
            m=train(records,ex,ids,groups,arrays,mode,f,a.epochs,dev)
            torch.save(m.state_dict(),a.out/f'fold{f}_{mode}.pt')
            for s in held: rows[s][mode]=eval_scene(m,records,ex,trees[s],children[s],mode,dev)
            print('[PASS FOLD]',f,mode,flush=True)
    rows=list(rows.values()); result={mode:{'all_child_groups':summarize(rows,mode),'confident_identity_child_groups':summarize(rows,mode,True)} for mode in MODES}
    result['limitations']='One-step observed-state diagnostic only; physical oracle not deployable; not a full episode policy.'
    v.dump(a.out/'rows.json',rows); v.dump(a.out/'summary.json',result); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
