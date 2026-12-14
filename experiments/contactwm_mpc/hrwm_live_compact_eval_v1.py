"""Live paired development evaluation of fixed compact1 fold ensemble.
No training, simulator-derived inputs, or reserved scenes in policy decisions.
Uses original macro validation partition (not pristine to prior research).
"""
import argparse
import contextlib
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from experiments.contactwm_mpc import hrwm_intermediate_branch_pilot_v1 as h
from experiments.contactwm_mpc import hrwm_branch_compositional_v1 as v
from experiments.contactwm_mpc import hrwm_probabilistic_v1 as p

MODES=('nominal','compact_d1','compact_d2')
SOURCE=v.ROOT/'hrwm_probabilistic_v1'

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def ensemble_scores(models,b,actions,depth,dev):
    x,g=v.encode(b)
    # compact1 does not use the rich context; do not access unavailable data.
    r=np.zeros((4,p.R),np.float32); u=np.zeros(p.U,np.float32)
    vals=np.asarray([p.scores(m,x,g,r,u,actions,dev,depth) for m in models])
    assert vals.shape==(len(models),len(actions)) and np.isfinite(vals).all()
    return vals.mean(0), vals

def run(seed,mode,models,dev):
    base,wm=h.base,h.wm
    make,step,select,action=base.make_env,wm.StructuredOfficialAgent.step,wm.DeploymentPolicy.select,wm.DeploymentPolicy.action
    agent=None; decisions=[]; generated=hashlib.sha256(); executed=hashlib.sha256(); planning_s=0.; ticks=0
    def make_hook(*a,**kw):
        env=make(*a,**kw); env_step=env.step
        def track(a):
            nonlocal ticks
            result=env_step(a); h.feed(executed,a); ticks+=1
            return result
        env.step=track
        return env
    def agent_hook(a,frame,*args,**kwargs):
        nonlocal agent
        agent=a
        return step(a,frame,*args,**kwargs)
    def action_hook(policy,detached,t):
        a,label=action(policy,detached,t)
        generated.update(str(label).encode()+b'\0')
        if a is None: generated.update(b'NONE')
        else: h.feed(generated,a)
        return a,label
    def select_hook(policy,detached):
        nonlocal planning_s
        assert isinstance(detached,wm.ImaginedEnv)
        if len(decisions)>=2: return select(policy,detached)
        b=h.f.capture_belief(agent,policy,detached)
        if not decisions and not h.root_ok(b): return select(policy,detached)
        if decisions and b['step']<=decisions[-1]['step']:
            # No second choice inside the same controller tick.
            return select(policy,detached)
        k=len(decisions)
        candidates=h.choices(b,h.ROOT_MIN if k==0 else h.CHILD_MIN)
        if k==1 and not 1<=len(b['stable'])<=2: candidates=[]
        record=dict(step=b['step'],observation_step=b['observation_step'],remaining=b['remaining'],stable=b['stable'],candidates=candidates,
                    belief_sha256=digest(b),generated_prefix=generated.hexdigest(),executed_prefix=executed.hexdigest(),priority=0)
        priority=0
        if mode!='nominal' and len(candidates)>1:
            start=time.perf_counter()
            depth=2 if k==0 and mode=='compact_d2' else 1
            values,per_model=ensemble_scores(models,b,candidates,depth,dev)
            priority=p.pick(values)
            planning_s+=time.perf_counter()-start
            record.update(depth=depth,values=values.tolist(),per_model_values=per_model.tolist(),priority=int(priority))
        if priority:
            target=candidates[priority]; order,cursor=list(b['order']),int(b['cursor']); old=policy.order
            new=order[:cursor]+[target]+[i for i in order[cursor:] if i!=target]
            policy.order=(np.asarray(new,dtype=old.dtype) if isinstance(old,np.ndarray) else tuple(new) if isinstance(old,tuple) else new)
        decisions.append(record)
        result=select(policy,detached)
        record['controller_stop']=bool(policy.done)
        if not policy.done:
            record['target']=int(h.f.goal_descriptor(policy,detached)['object'])
            if candidates: assert record['target']==candidates[priority],(mode,k,record)
        else: assert not priority, (mode,k,record)
        return result
    base.make_env=make_hook; wm.StructuredOfficialAgent.step=agent_hook
    wm.DeploymentPolicy.select=select_hook; wm.DeploymentPolicy.action=action_hook
    try: result=base.run_episode(seed,'nominal')
    finally:
        base.make_env=make; wm.StructuredOfficialAgent.step=step
        wm.DeploymentPolicy.select=select; wm.DeploymentPolicy.action=action
    assert ticks==result['steps']
    return dict(seed=seed,mode=mode,peak=result['max_placed'],final=result['final_count'],result=result,decisions=decisions,
                interventions=sum(d['priority']!=0 for d in decisions),planning_s=planning_s,action_sha256=executed.hexdigest())

def compare(rows):
    nom=rows['nominal']; keys=('step','observation_step','remaining','stable','candidates','belief_sha256','generated_prefix','executed_prefix')
    for mode in MODES[1:]:
        other=rows[mode]
        assert bool(nom['decisions'])==bool(other['decisions']),('root eligibility changed',nom['seed'],mode)
        if nom['decisions']:
            for key in keys: assert nom['decisions'][0][key]==other['decisions'][0][key],('root mismatch',nom['seed'],mode,key)
        if not other['interventions']:
            assert other['action_sha256']==nom['action_sha256'],('zero intervention changed actions',nom['seed'],mode)
            assert all(nom['result'][k]==other['result'][k] for k in h.base.REGRESSION_KEYS)

def summary(rows):
    res={m:v.metrics(rows,m,'nominal') for m in MODES}
    res['depth_gain']=v.metrics(rows,'compact_d2','compact_d1')
    for m in MODES:
        res[m].update(eligible_scenes=sum(bool(r[m]['decisions']) for r in rows),intervention_scenes=sum(r[m]['interventions']>0 for r in rows),interventions=sum(r[m]['interventions'] for r in rows),mean_agent_s=float(np.mean([r[m]['result']['agent_s'] for r in rows])),mean_planning_s=float(np.mean([r[m]['planning_s'] for r in rows])),four_box_final_rate=float(np.mean([r[m]['final']==4 for r in rows])))
    return dict(scenes=len(rows),strategies=res,live_simulator=True,learned_planner=True,reserved_opened=0,original_macro_validation_used=True,policy_inputs='observation-derived belief only',ensemble='four compact1 checkpoints, mean candidate utility; root depth 1 or 2, child depth 1')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--device',default='cpu'); args=ap.parse_args(); dev=torch.device(args.device); torch.set_num_threads(2)
    cfg=v.read(v.CFG); macro=v.read(v.PROTO); pr=v.read(SOURCE/'protocol.json'); branch=v.read(v.DATA/'protocol.json'); seeds=sorted(map(int,cfg['macro_validation'])); train=set(cfg['macro_train']); reserved=set(macro['reserved_seeds']); fitted=set(sum(pr['folds'],[]))
    assert len(seeds)==18 and len(fitted)==46 and fitted==set(branch['seeds']) and fitted<=train
    assert not set(seeds)&(train|reserved|fitted) and not fitted&reserved
    assert set(seeds)<=set(macro['training_seeds'])
    assert pr['script_sha256']==v.sha(p.__file__) and pr['base_sha256']==v.sha(v.__file__)
    assert pr['source_index_sha256']==v.sha(v.DATA/'branch_index.json') and len(pr['folds'])==4
    assert all(h.f.scene_split(s)=='train' for s in seeds)
    for k,path in [('script_sha256',h.rich.__file__),('foundation_sha256',h.f.__file__),('harness_sha256',h.base.__file__)]: assert v.sha(path)==macro[k]
    models=[]; hashes={}
    for f in range(4):
        path=SOURCE/f'fold{f}_compact1.pt'; hashes[path.name]=v.sha(path)
        ck=torch.load(path,map_location=dev,weights_only=True); m=p.Model('compact1').to(dev); m.load_state_dict(ck['state_dict'],strict=True); models.append(m.eval())
    manifest=dict(seeds=seeds,source_model_sha256=hashes,script_sha256=v.sha(__file__),source_protocol_sha256=v.sha(SOURCE/'protocol.json'),modes=list(MODES),device=str(dev),no_training=True,reserved_opened=0,gate='first eligible intermediate root; next distinct selection; same gate as training',validation_previously_used_in_multiscale_v2=True)
    args.out.mkdir(parents=True,exist_ok=True); protocol=args.out/'protocol.json'
    if protocol.exists(): assert v.read(protocol)==manifest
    else: assert not any(args.out.iterdir()); h.write(protocol,manifest)
    h.wm.load_components(); rows=[]
    print('[PROTOCOL]',seeds,'four compact1 models, no retraining',flush=True)
    for i,seed in enumerate(seeds):
        row={'seed':seed}
        for mode in MODES:
            path=args.out/f'{seed}_{mode}.json'
            if path.exists():
                result=v.read(path); assert result['seed']==seed and result['mode']==mode
            else:
                with path.with_suffix('.log').open('w') as log, contextlib.redirect_stdout(log): result=run(seed,mode,models,dev)
                h.write(path,result)
            row[mode]=result
            print('[EPISODE]',seed,mode,result['peak'],result['final'],'interventions',result['interventions'],'agent_s',round(result['result']['agent_s'],3),flush=True)
        compare(row)
        if i==0:
            with (args.out/'nominal_regression.log').open('w') as log, contextlib.redirect_stdout(log): ref,hash_=h.baseline(seed)
            assert hash_==row['nominal']['action_sha256'] and all(ref[k]==row['nominal']['result'][k] for k in h.base.REGRESSION_KEYS)
            print('[PASS] Uninstrumented nominal exact action regression',flush=True)
        rows.append(row); h.write(args.out/'rows.json',rows); h.write(args.out/'partial_summary.json',summary(rows))
        print('[PASS SCENE]',i+1,'/',len(seeds),flush=True)
    assert len(rows)==18
    assert all(v.sha(SOURCE/name)==sha for name,sha in hashes.items())
    report=summary(rows); h.write(args.out/'summary.json',report); print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
