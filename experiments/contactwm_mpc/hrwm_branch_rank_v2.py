"""One pre-specified ranking-aware correction to compositional ContactWM.
Same architecture, folds, base loss, scoring and offline planner as v1.
No simulator or new data. Recorded child actions used only as training labels/diagnostics.
"""
import argparse, json, math
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
try:
    from . import hrwm_branch_compositional_v1 as v
except ImportError:
    import hrwm_branch_compositional_v1 as v

OLD=v.ROOT/'hrwm_branch_compositional_v1'
MARGIN=.15
RANK_WEIGHT=2.

def local(o,b):
    prefix=b['x'][:,:,12].sum(1)
    p=torch.maximum(prefix,v.expected(o['peak']))
    yp=torch.maximum(prefix,b['peak'].float())
    c=v.expected(o['count']); yc=b['count'].float()
    return p+.1*c-.02*o['duration'], yp+.1*yc-.02*b['duration'], yp,yc

def path_score(o,q,b,c):
    prefix=b['x'][:,:,12].sum(1)
    p=torch.maximum(torch.maximum(prefix,v.expected(o['peak'])),v.expected(q['peak']))
    yp=torch.maximum(torch.maximum(prefix,b['peak'].float()),c['peak'].float())
    yc=c['count'].float()
    return p+.1*v.expected(q['count'])-.02*(o['duration']+q['duration']), yp+.1*yc-.02*(b['duration']+c['duration']),yp,yc

def rank_loss(l,r):
    # Use the existing planner's objective; ignore duration-only differences.
    p,t,peak,count=l; q,u,other_peak,other_count=r
    info=(peak!=other_peak)|(count!=other_count)
    sign=(t-u).sign(); info=info&(sign!=0)
    # Bounded margin avoids forcing arbitrarily confident differences.
    loss=F.relu(MARGIN-sign*(p-q))
    return (loss*info.float()).sum()/info.sum().clamp_min(1)

def paths_for_tree(records,tree):
    paths=set()
    for row in tree.values():
        if len(row['ids'])<2: continue
        a,b=row['ids'][:2]
        r,s=records[a],records[b]
        if not r['valid'] or r['terminal']: continue
        assert np.array_equal(r['y'],s['x']) and np.array_equal(r['z'],s['g'])
        paths.add((a,b))
    paths=sorted(paths)
    if paths:
        r=records[paths[0][0]]
        for a,b in paths:
            assert np.array_equal(r['x'],records[a]['x']) and np.array_equal(r['g'],records[a]['g'])
    return paths

def fit(records,seq,pairs,paths,train,fold,epochs,dev):
    torch.manual_seed(v.SEED+fold)
    rng=np.random.default_rng(v.SEED+fold)
    rank_rng=np.random.default_rng(v.SEED+fold+1000)
    model=v.Model('hierarchical').to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-3)
    ids=np.array([i for i,r in enumerate(records) if r['seed'] in train])
    seq=[(i,j) for i,j in seq if records[i]['seed'] in train]
    groups=[g for g in pairs if records[g[0]]['seed'] in train]
    pathgroups=[paths[s] for s in sorted(train) if len(paths[s])>=2]
    assert seq and groups and pathgroups
    for ep in range(epochs):
        logs=[]
        for ii in np.array_split(rng.permutation(ids),max(1,math.ceil(len(ids)/64))):
            b=v.batch(records,ii,dev); o=v.forward(model,b)
            base=v.state_loss(o,b)
            ss=[seq[k] for k in rng.integers(len(seq),size=len(ii))]
            a=v.batch(records,[i for i,j in ss],dev); c=v.batch(records,[j for i,j in ss],dev)
            q=v.forward(model,a); rollout=model(q['y'],q['z'],c['a'])
            base=base+.5*v.state_loss(rollout,c)
            pp=[rng.choice(groups[k],2,replace=False) for k in rng.integers(len(groups),size=len(ii))]
            l=v.batch(records,[z[0] for z in pp],dev); r=v.batch(records,[z[1] for z in pp],dev)
            lo=v.forward(model,l); ro=v.forward(model,r)
            cf=F.smooth_l1_loss(v.expected(lo['peak'])-v.expected(ro['peak']),(l['peak']-r['peak']).float())+F.smooth_l1_loss(v.expected(lo['count'])-v.expected(ro['count']),(l['count']-r['count']).float())
            cf+=F.smooth_l1_loss(lo['duration']-ro['duration'],l['duration']-r['duration'])
            vm=l['valid']*r['valid']; cf+=((lo['y'][:,:,:3]-ro['y'][:,:,:3]-l['y'][:,:,:3]+r['y'][:,:,:3]).abs().mean((1,2))*vm).sum()/vm.sum().clamp_min(1)
            base=base+.5*cf
            localrank=rank_loss(local(lo,l),local(ro,r))
            # Sample independent scenes, then two complete recorded paths.
            # The second action is a proposed action, not a future observation.
            pp2=[]
            for k in rank_rng.integers(len(pathgroups),size=len(ii)):
                group=pathgroups[k]; i,j=rank_rng.choice(len(group),2,replace=False)
                pp2.append((group[i],group[j]))
            def side(k):
                aa=v.batch(records,[p[k][0] for p in pp2],dev)
                cc=v.batch(records,[p[k][1] for p in pp2],dev)
                oo=v.forward(model,aa); qq=model(oo['y'],oo['z'],cc['a'])
                return path_score(oo,qq,aa,cc)
            pathrank=rank_loss(side(0),side(1))
            loss=base+RANK_WEIGHT*(localrank+pathrank)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
            logs.append([float(base.detach()),float(localrank.detach()),float(pathrank.detach())])
        if ep==0 or (ep+1)%10==0 or ep+1==epochs:
            print('[EPOCH]',fold,ep+1,dict(zip(('base','local_rank','path_rank'),np.mean(logs,axis=0).tolist())),flush=True)
    return model.eval()

@torch.no_grad()
def child_eval(m,records,tree,dev):
    # Offline observed child state: same information available after a real first action.
    # Rank true local score, not final episode outcome.
    pairs=[]; best=[]
    for root in sorted({r for r,s in tree}):
        children=sorted(s for r,s in tree if r==root)
        if len(children)<2: continue
        ids=[tree[root,s]['ids'][1] for s in children]
        b=v.batch(records,ids,dev); o=v.forward(m,b)
        pred,truth,peak,count=[z.cpu().numpy() for z in local(o,b)]
        for i,j in combinations(range(len(ids)),2):
            if peak[i]==peak[j] and count[i]==count[j]: continue
            delta=pred[i]-pred[j]; target=truth[i]-truth[j]
            pairs.append(.5 if abs(delta)<1e-6 else float(delta*target>0))
        k=int(np.argmax(pred)); best.append(float(np.max(truth)-truth[k]))
    return dict(informative_pairs=len(pairs),rank=float(np.mean(pairs)) if pairs else None,regret=float(np.mean(best)) if best else None)

@torch.no_grad()
def path_eval(m,records,paths,dev):
    if len(paths)<2: return None
    a=v.batch(records,[i for i,j in paths],dev); c=v.batch(records,[j for i,j in paths],dev)
    o=v.forward(m,a); q=m(o['y'],o['z'],c['a'])
    pred,truth,peak,count=[z.cpu().numpy() for z in path_score(o,q,a,c)]
    rank=[]
    for i,j in combinations(range(len(paths)),2):
        if peak[i]==peak[j] and count[i]==count[j]: continue
        d=pred[i]-pred[j]; t=truth[i]-truth[j]
        rank.append(.5 if abs(d)<1e-6 else float(d*t>0))
    return dict(informative_pairs=len(rank),rank=float(np.mean(rank)) if rank else None,regret=float(np.max(truth)-truth[int(np.argmax(pred))]))

def aggregate(ds):
    return {k:float(np.mean([d[k] for d in ds if d is not None and d.get(k) is not None])) for k in sorted(set().union(*(d.keys() for d in ds if d is not None))) if any(d is not None and d.get(k) is not None for d in ds)}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--device',default='cuda'); p.add_argument('--epochs',type=int,default=60); args=p.parse_args()
    torch.set_num_threads(2); dev=torch.device(args.device)
    cfg=v.read(OLD/'protocol.json'); assert v.sha(v.__file__)==cfg['script_sha256']; assert v.sha(v.DATA/'branch_index.json')==cfg['source_index_sha256']; assert args.epochs==cfg['epochs']
    records,trees,seq,pairs,seeds=v.load(); assert len(seeds)==46 and len(records)==1026
    paths={s:paths_for_tree(records,trees[s]) for s in seeds}
    oldrows={r['seed']:r for r in v.read(OLD/'rows.json')}; assert set(oldrows)==set(seeds)
    folds=cfg['folds']; assert len(folds)==4 and sorted(sum(folds,[]))==sorted(seeds)
    args.out.mkdir(parents=True,exist_ok=False)
    v.dump(args.out/'protocol.json',dict(folds=folds,epochs=args.epochs,rank_weight=RANK_WEIGHT,margin=MARGIN,script_sha256=v.sha(__file__),source_index_sha256=cfg['source_index_sha256'],base_script_sha256=cfg['script_sha256'],old_rows_sha256=v.sha(OLD/'rows.json'),development_only=True,simulation=False))
    rows=[]
    for fold,held in enumerate(folds):
        train=set(seeds)-set(held); assert not train&set(held)
        model=fit(records,seq,pairs,paths,train,fold,args.epochs,dev)
        torch.save(model.state_dict(),args.out/f'fold{fold}_hierarchical.pt')
        old=v.Model('hierarchical').to(dev)
        old.load_state_dict(torch.load(OLD/f'fold{fold}_hierarchical.pt',map_location=dev,weights_only=True)); old.eval()
        for s in held:
            tree=trees[s]; r=dict(seed=s,nominal=oldrows[s]['nominal'])
            for d in (1,2):
                r[f'old_d{d}']=v.choose(old,records,tree,dev,d)
                assert r[f'old_d{d}']['choice']==oldrows[s][f'hierarchical_d{d}']['choice'],('old regression',s,d)
                r[f'new_d{d}']=v.choose(model,records,tree,dev,d)
            for name,m in (('old',old),('new',model)):
                r[name+'_child']=child_eval(m,records,tree,dev)
                r[name+'_path']=path_eval(m,records,paths[s],dev)
                r[name+'_dynamics']=v.dynamics_diagnostic(m,records,seq,pairs,s,dev)
            rows.append(r)
        print('[PASS FOLD]',fold,len(train),len(held),flush=True); v.dump(args.out/'partial_rows.json',rows)
    assert len(rows)==46
    summary={n:v.metrics(rows,n,'nominal') for n in ('old_d1','old_d2','new_d1','new_d2')}
    summary['new_vs_old_d2']=v.metrics(rows,'new_d2','old_d2'); summary['new_depth_gain']=v.metrics(rows,'new_d2','new_d1')
    for name in ('old','new'):
        for field in ('child','path','dynamics'): summary[name+'_'+field]=aggregate([r[name+'_'+field] for r in rows])
        summary[name+'_open_loop']=dict(mean_peak=float(np.mean([r[name+'_d2']['open_peak'] for r in rows])),mean_final=float(np.mean([r[name+'_d2']['open_final'] for r in rows])),unavailable=sum(r[name+'_d2']['unavailable'] for r in rows))
    summary.update(scenes=46,closed_loop_tested=False,original_validation_opened=0,reserved_opened=0)
    v.dump(args.out/'rows.json',rows); v.dump(args.out/'summary.json',summary); print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
