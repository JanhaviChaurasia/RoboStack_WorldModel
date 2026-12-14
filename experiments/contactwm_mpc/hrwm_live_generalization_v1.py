"""Fixed-model fresh-development live evaluation with ensemble-agreement ablation.
No training, no frozen-file edits, no reserved trajectory reads.
"""
import argparse
import contextlib
import json
import re
from pathlib import Path
import numpy as np
import torch
from experiments.contactwm_mpc import hrwm_live_compact_eval_v1 as live

v,p,h = live.v,live.p,live.h
SOURCE=live.SOURCE
OLD=v.ROOT/'hrwm_live_compact_eval_v1'
MODES=('nominal','compact_d1','compact_d2','agreement_d2')
RNG_SEED=2026121037
N=32


def ints(obj):
    if isinstance(obj,bool): return
    if isinstance(obj,int):
        if 1<=obj<100000: yield obj
    elif isinstance(obj,dict):
        for k,val in obj.items():
            if isinstance(k,str) and k.isdecimal(): yield from ints(int(k))
            yield from ints(val)
    elif isinstance(obj,list):
        for val in obj: yield from ints(val)


def exclusion(out):
    cfg=v.read(v.CFG); macro=v.read(v.PROTO)
    reserved=set(map(int,macro['reserved_seeds']))
    known=set(map(int,macro['training_seeds']))|reserved
    known.update(map(int,cfg['macro_train'])); known.update(map(int,cfg['macro_validation']))
    known.update(map(int,v.read(OLD/'protocol.json')['seeds']))
    # Conservative: exclude every plausible small integer in prior protocol and
    # configuration metadata, plus seed-like filename/directory components.
    # Do not inspect trajectory contents or load reserved data.
    files=[]
    for path in sorted(Path('experiments').rglob('*')):
        if out.resolve() in (path.resolve(),*path.resolve().parents): continue
        for n in re.findall(r'(?<!\d)\d{1,5}(?!\d)',path.name):
            if 1<=int(n)<100000: known.add(int(n))
        if path.is_file() and path.name in ('protocol.json','configuration.json'):
            try: obj=v.read(path)
            except (ValueError,OSError) as e: raise RuntimeError(f'Cannot audit metadata {path}') from e
            known.update(ints(obj)); files.append(str(path))
    return known,reserved,files


def agreement(values):
    values=np.asarray(values,dtype=float)
    assert values.ndim==2 and values.shape[0]==4 and np.isfinite(values).all()
    mean=values.mean(0); best=p.pick(mean)
    # Strict preference over EVERY other candidate by each model; nominal
    # otherwise. No margin threshold fitted on development outcomes.
    ok=bool(best and all(row[best]>np.max(np.delete(row,best))+1e-6 for row in values))
    chosen=best if ok else 0
    return chosen,ok


def run(seed,mode,models,dev):
    if mode!='agreement_d2': return live.run(seed,mode,models,dev)
    old=live.ensemble_scores
    def gated(models,b,actions,depth,dev):
        mean,per=old(models,b,actions,depth,dev)
        k,ok=agreement(per)
        # Original live.run selects argmax. Return a gate-adjusted vector;
        # preserve the unmodified per-model utilities for the audit below.
        effective=mean.copy()
        if not ok: effective[0]=max(effective)+1.
        assert p.pick(effective)==k
        return effective,per
    live.ensemble_scores=gated
    try: row=live.run(seed,'compact_d2',models,dev)
    finally: live.ensemble_scores=old
    row['mode']=mode
    for d in row['decisions']:
        if 'per_model_values' not in d: continue
        raw=np.asarray(d['per_model_values']); k,ok=agreement(raw)
        assert k==d['priority']
        d['raw_mean_values']=raw.mean(0).tolist()
        d['unanimous_non_nominal']=ok
        d['gate_blocked']=bool(p.pick(raw.mean(0))!=0 and not ok)
        d['gate_adjusted_values']=d.pop('values')
    return row


def compare(row):
    for mode in MODES[1:]:
        # Reuse original exact prefix and zero-intervention assertions for each arm.
        other=row[mode]
        live.compare({'nominal':row['nominal'],'compact_d1':other,'compact_d2':other})


def report(rows):
    r={m:v.metrics(rows,m,'nominal') for m in MODES}
    for m in MODES:
        rs=[s[m] for s in rows]
        r[m].update(eligible_scenes=sum(bool(x['decisions']) for x in rs),
                    intervention_scenes=sum(x['interventions']>0 for x in rs),
                    interventions=sum(x['interventions'] for x in rs),
                    mean_agent_s=float(np.mean([x['result']['agent_s'] for x in rs])),
                    mean_planning_s=float(np.mean([x['planning_s'] for x in rs])),
                    four_box_final_rate=float(np.mean([x['final']==4 for x in rs])),
                    blocked_decisions=sum(d.get('gate_blocked',False) for x in rs for d in x['decisions']))
    return dict(scenes=len(rows),strategies=r,depth_gain=v.metrics(rows,'compact_d2','compact_d1'),
                agreement_vs_ordinary=v.metrics(rows,'agreement_d2','compact_d2'),
                reserved_trajectories_opened=0,training=False,
                freshness='new scene IDs after conservative existing metadata/path exclusion; cannot certify unlogged runs',
                root_decision_model='fixed compact1 four-fold ensemble',
                agreement_rule='strict unanimous preference for same nonnominal target at each of at most two decision points')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--device',default='cpu'); args=ap.parse_args()
    out=args.out; assert out.resolve().is_relative_to(v.ROOT.resolve()); assert out.name=='hrwm_live_generalization32_v1'
    dev=torch.device(args.device); torch.set_num_threads(2)
    cfg=v.read(v.CFG); macro=v.read(v.PROTO); pr=v.read(SOURCE/'protocol.json'); branch=v.read(v.DATA/'protocol.json'); prior=v.read(OLD/'protocol.json')
    fitted=set(sum(pr['folds'],[])); reserved=set(macro['reserved_seeds']); train=set(cfg['macro_train']); val=set(cfg['macro_validation'])
    assert len(fitted)==46 and fitted==set(branch['seeds']) and fitted<=train and not fitted&(reserved|val)
    assert set(prior['seeds'])==val and len(val)==18
    assert pr['script_sha256']==v.sha(p.__file__) and pr['base_sha256']==v.sha(v.__file__)
    assert pr['source_index_sha256']==v.sha(v.DATA/'branch_index.json')
    assert prior['script_sha256']==v.sha(live.__file__)
    assert prior['source_protocol_sha256']==v.sha(SOURCE/'protocol.json')
    for key,path in [('script_sha256',h.rich.__file__),('foundation_sha256',h.f.__file__),('harness_sha256',h.base.__file__)]: assert v.sha(path)==macro[key]
    models=[]; hashes={}
    for f in range(4):
        path=SOURCE/f'fold{f}_compact1.pt'; hashes[path.name]=v.sha(path)
        ck=torch.load(path,map_location=dev,weights_only=True); m=p.Model('compact1').to(dev); m.load_state_dict(ck['state_dict'],strict=True); models.append(m.eval())
    assert hashes==prior['source_model_sha256']
    metadata=dict(script_sha256=v.sha(__file__),live_source_sha256=v.sha(live.__file__),source_model_sha256=hashes,source_protocol_sha256=v.sha(SOURCE/'protocol.json'),prior_protocol_sha256=v.sha(OLD/'protocol.json'),modes=list(MODES),device=str(dev),rng_seed=RNG_SEED,number=N)
    out.mkdir(parents=True,exist_ok=True); protocol=out/'protocol.json'
    if protocol.exists():
        manifest=v.read(protocol); assert all(manifest[k]==val for k,val in metadata.items()); seeds=manifest['seeds']
    else:
        assert not any(out.iterdir()); excluded,reserved2,files=exclusion(out); assert reserved2==reserved
        pool=[s for s in range(1,100000) if s not in excluded and h.f.scene_split(s)=='train']
        assert len(pool)>=N
        seeds=np.random.default_rng(RNG_SEED).choice(pool,N,replace=False).astype(int).tolist()
        manifest=dict(metadata,seeds=seeds,excluded_count=len(excluded),audited_metadata=files,pool_count=len(pool))
        h.write(protocol,manifest)
    assert len(seeds)==len(set(seeds))==N and not set(seeds)&(fitted|train|val|reserved|set(macro['training_seeds']))
    assert all(h.f.scene_split(s)=='train' for s in seeds)
    print('[PROTOCOL]',seeds,'excluded IDs',manifest['excluded_count'],flush=True)
    h.wm.load_components(); rows=[]
    for i,seed in enumerate(seeds):
        row={'seed':seed}
        for mode in MODES:
            path=out/f'{seed}_{mode}.json'
            if path.exists():
                result=v.read(path); assert result['seed']==seed and result['mode']==mode
            else:
                with path.with_suffix('.log').open('w') as log,contextlib.redirect_stdout(log): result=run(seed,mode,models,dev)
                h.write(path,result)
            row[mode]=result
            print('[EPISODE]',seed,mode,result['peak'],result['final'],'interventions',result['interventions'],flush=True)
        compare(row)
        if i==0:
            with (out/'nominal_regression.log').open('w') as log,contextlib.redirect_stdout(log): ref,hash_=h.baseline(seed)
            assert hash_==row['nominal']['action_sha256'] and all(ref[k]==row['nominal']['result'][k] for k in h.base.REGRESSION_KEYS)
            print('[PASS] Uninstrumented nominal exact action regression',flush=True)
        rows.append(row); h.write(out/'rows.json',rows); h.write(out/'partial_summary.json',report(rows)); print('[PASS SCENE]',i+1,'/',N,flush=True)
    assert all(v.sha(SOURCE/name)==sha for name,sha in hashes.items())
    result=report(rows); h.write(out/'summary.json',result); print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
