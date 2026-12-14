"""Expand exact synchronized bridge to all 286 training-only branch leaves.
Reuse all 24 verified pilot archives in place. No controller or model edits.
"""
import argparse
import contextlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.contactwm_mpc import hrwm_cross_scale_bridge_v3 as b

h,v=b.h,b.v
PILOT=v.ROOT/'hrwm_cross_scale_bridge8_v3'
EXPECTED='d07eb88bd0c0200897288944df3aae89bc1cef07aae10cf09ca1405e74ff61b4'

def key(e):
    return tuple(int(e[k]) for k in ('seed','root_priority','child_priority'))

def stem(e):
    seed,r,s=key(e)
    return f'{seed}_r{r}_s{s}'

def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)

def totals(records):
    return {k:sum(int(r[k]) for r in records) for k in ('observed_frames','full_motor_blocks','observed_transition_blocks')}

def audit_record(rec,e,path,reference):
    assert rec['entry']==e and path.is_file() and v.sha(path)==rec['npz_sha256'],path
    assert rec['action_sha256']==reference['executed_action_sha256'],path
    assert rec['steps']==reference['result']['steps'],path
    assert len(rec['macro_intervals'])==len(reference['macro_transitions']),path
    for a,t in zip(rec['macro_intervals'],reference['macro_transitions']):
        assert (a['start'],a['end'],a['target'])==(t['start_step'],t['end_step'],t['goal']['object']),path
    assert rec['full_motor_blocks']==sum(len(t['full_motor_blocks']) for t in rec['macro_intervals'])
    assert rec['observed_transition_blocks']==sum(len(t['observed_transition_blocks']) for t in rec['macro_intervals'])
    return dict(rec,archive=str(path),metadata=str(path.with_suffix('.json')),metadata_sha256=v.sha(path.with_suffix('.json')))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    out=args.out
    assert out.resolve().is_relative_to(v.ROOT.resolve()) and out.name=='hrwm_cross_scale_bridge46_v1'
    cfg=v.read(v.CFG);proto=v.read(v.PROTO);manifest=v.read(v.DATA/'protocol.json');index=v.read(v.DATA/'branch_index.json')
    assert v.sha(b.__file__)==EXPECTED
    assert v.sha(v.CFG)==manifest['configuration_sha256'] and v.sha(v.PROTO)==manifest['source_macro_protocol_sha256']
    assert v.sha(h.__file__)==manifest['collector_sha256']
    for k,p in [('script_sha256',h.rich.__file__),('foundation_sha256',h.f.__file__),('harness_sha256',h.base.__file__)]:assert v.sha(p)==proto[k]
    train=set(cfg['macro_train']);forbidden=set(cfg['macro_validation'])|set(proto['reserved_seeds'])
    assert len(train)==54 and len(index)==286 and len(manifest['seeds'])==46
    assert set(manifest['seeds'])<=train and not set(manifest['seeds'])&forbidden
    assert all(h.f.scene_split(s)=='train' for s in manifest['seeds'])
    groups=defaultdict(dict)
    for e in index:
        s,r,c=key(e);assert s in train and s not in forbidden and (r,c) not in groups[s]
        groups[s][r,c]=e
    assert set(groups)==set(manifest['seeds'])
    pp=v.read(PILOT/'protocol.json');ps=v.read(PILOT/'summary.json')
    assert pp['script_sha256']==EXPECTED and pp['source_index_sha256']==v.sha(v.DATA/'branch_index.json')
    assert pp['collector_sha256']==v.sha(h.__file__)
    assert ps['exact_replay'] and ps['scenes']==8 and ps['episodes']==24
    assert ps['frames']==7594 and ps['macro_intervals']==88 and ps['full_motor_blocks']==5402 and ps['observed_transition_blocks']==5389
    assert ps['reserved_trajectories_opened']==ps['validation_trajectories_opened']==0
    reuse={key(e):e for e in pp['entries']};assert len(reuse)==24
    for (s,r,c),e in reuse.items():assert groups[s][r,c]==e
    # Complete one scene at a time, never select using outcome or score.
    entries=[groups[s][k] for s in manifest['seeds'] for k in sorted(groups[s])]
    protocol=dict(script_sha256=v.sha(__file__),bridge_sha256=EXPECTED,collector_sha256=v.sha(h.__file__),
        source_index_sha256=v.sha(v.DATA/'branch_index.json'),pilot_protocol_sha256=v.sha(PILOT/'protocol.json'),
        pilot_summary_sha256=v.sha(PILOT/'summary.json'),configuration_sha256=v.sha(v.CFG),
        source_macro_protocol_sha256=v.sha(v.PROTO),seeds=manifest['seeds'],entries=entries,
        reused_episodes=24,new_episodes=262,selection='all training-only branch leaves, original manifest order',
        policy='exact unchanged replay; physical labels offline only',reserved_trajectories_opened=0,validation_trajectories_opened=0)
    out.mkdir(parents=True,exist_ok=True); prot=out/'protocol.json'
    if prot.exists():assert v.read(prot)==protocol,'Resume protocol differs'
    else:assert not any(out.iterdir());atomic_json(prot,protocol)
    # Verify all pilot records before invoking the simulator.
    reused_records={}
    for k,e in reuse.items():
        src=Path(e['file']);assert src.parent in (v.DATA,v.ROOT/'hrwm_intermediate_branch_pilot12_v1') and src.name==stem(e)+'.json'
        assert v.sha(src)==e['sha256'];ref=v.read(src);assert key(ref)==k
        p=PILOT/(stem(e)+'.npz');reused_records[k]=audit_record(v.read(p.with_suffix('.json')),e,p,ref)
    assert totals(list(reused_records.values()))==dict(observed_frames=7594,full_motor_blocks=5402,observed_transition_blocks=5389)
    assert sum(len(r['macro_intervals']) for r in reused_records.values())==88
    # Size estimate based on actual compressed pilot data, with free-space margin.
    estimate=sum(Path(r['archive']).stat().st_size for r in reused_records.values())/24
    missing=sum(key(e) not in reuse and not (out/(stem(e)+'.json')).exists() for e in entries)
    need=int(estimate*missing*1.5)+256*1024**2
    free=shutil.disk_usage(out).free
    print('[STORAGE] estimated remaining bytes',int(estimate*missing),'free bytes',free,flush=True)
    assert free>=need,('Insufficient estimated free disk space',free,need)
    print('[PROTOCOL] 46 scenes, 286 leaves, 24 reuse, 262 new total',flush=True)
    h.wm.load_components();records=[];new_this_run=0
    for i,e in enumerate(entries):
        k=key(e);src=Path(e['file'])
        assert src.parent in (v.DATA,v.ROOT/'hrwm_intermediate_branch_pilot12_v1') and src.name==stem(e)+'.json'
        assert v.sha(src)==e['sha256'];ref=v.read(src);assert key(ref)==k
        if k in reused_records:
            rec=reused_records[k];label='REUSE PILOT'
        else:
            p=out/(stem(e)+'.npz');meta=p.with_suffix('.json')
            if meta.exists():
                rec=audit_record(v.read(meta),e,p,ref);label='RESUME'
            else:
                assert shutil.disk_usage(out).free>=int(estimate*3)+64*1024**2,'Disk space low'
                with p.with_suffix('.log').open('w') as log,contextlib.redirect_stdout(log):arrays,intervals=b.replay(e,ref)
                tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);tmp.replace(p)
                raw=dict(entry=e,npz_sha256=v.sha(p),action_sha256=ref['executed_action_sha256'],steps=len(arrays['executed_actions']),
                    observed_frames=len(arrays['obs_tick']),physical_samples=len(arrays['physical_tick']),macro_intervals=intervals,
                    full_motor_blocks=sum(len(t['full_motor_blocks']) for t in intervals),observed_transition_blocks=sum(len(t['observed_transition_blocks']) for t in intervals))
                atomic_json(meta,raw);rec=audit_record(raw,e,p,ref);label='PASS REPLAY';new_this_run+=1
        records.append(rec)
        print(f'[{label}]',i+1,'/',len(entries),*k,'frames',rec['observed_frames'],'macro',len(rec['macro_intervals']),'aligned',rec['observed_transition_blocks'],flush=True)
        atomic_json(out/'bridge_index.json',records)
        atomic_json(out/'partial_summary.json',dict(completed=len(records),new_replays_this_run=new_this_run,**totals(records)))
    assert len(records)==286 and len({key(r['entry']) for r in records})==286
    assert len({r['entry']['seed'] for r in records})==46
    assert v.sha(PILOT/'protocol.json')==protocol['pilot_protocol_sha256'] and v.sha(PILOT/'summary.json')==protocol['pilot_summary_sha256']
    for r in records:
        assert v.sha(r['archive'])==r['npz_sha256'] and v.sha(r['metadata'])==r['metadata_sha256']
    summary=dict(scenes=46,episodes=286,reused_pilot_episodes=24,new_bridge_episodes=262,new_replays_this_run=new_this_run,
        macro_intervals=sum(len(r['macro_intervals']) for r in records),**totals(records),exact_replay=True,training=False,
        reserved_trajectories_opened=0,validation_trajectories_opened=0,bridge_index_sha256=v.sha(out/'bridge_index.json'),
        limitation='Raw trajectory records include shared prefixes; training must deduplicate and split by scene. Physical identity not certified across frames.')
    atomic_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
