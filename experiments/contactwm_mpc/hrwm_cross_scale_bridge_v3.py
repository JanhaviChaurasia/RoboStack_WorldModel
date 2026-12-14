"""Training-only, exact-replay pilot collecting synchronized motor and macro data.
No policy changes, training, validation trajectories, or reserved trajectories.
"""
import argparse
import contextlib
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.contactwm_mpc import hrwm_intermediate_branch_pilot_v1 as h
from experiments.contactwm_mpc import hrwm_branch_compositional_v1 as v

RNG=2026121049
N=8
FIELDS=('object_pose','object_velocity','object_bounds','object_support',
        'object_table_support','object_hand_contacts','object_ground_contacts',
        'object_hand_normal_force')


def stack_dict(rows):
    assert rows and all(set(r)==set(rows[0]) for r in rows)
    return {k:np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}


def assert_exact(actual, expected, path):
    """Report the first unequal JSON value; never tolerate numerical drift."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        assert actual.keys() == expected.keys(), (path, 'keys', sorted(actual.keys() ^ expected.keys()))
        for k in expected:
            assert_exact(actual[k], expected[k], f'{path}.{k}')
    elif isinstance(actual, list) and isinstance(expected, list):
        assert len(actual) == len(expected), (path, 'length', len(actual), len(expected))
        for i, (a, b) in enumerate(zip(actual, expected)):
            assert_exact(a, b, f'{path}[{i}]')
    else:
        assert actual == expected, (path, repr(actual)[:240], repr(expected)[:240])


def json_normalize(value):
    # The original branch writer uses JSON. In particular, the live
    # score_trace is list[tuple[int, int]], stored as list[list[int]].
    # Convert using exactly the same serialization semantics, not rounding.
    return json.loads(json.dumps(value, allow_nan=False))


def replay(entry, reference):
    base,wm=h.base,h.wm
    make,step=base.make_env,wm.StructuredOfficialAgent.step
    tick=0; env=None; physical={}; obs=[]; actions=[]; generated={}
    # Include original exact (possibly non-block-aligned) selection boundaries.
    boundary={int(t[k]) for t in reference['macro_transitions'] for k in ('start_step','end_step')}
    def sample():
        if tick not in physical:
            p=h.rich.physical_snapshot(env)['fields']
            physical[tick]={k:np.array(p[k],copy=True) for k in FIELDS}
    def make_hook(*a,**kw):
        nonlocal env
        env=make(*a,**kw); original=env.step
        sample()
        def track(action):
            nonlocal tick
            actions.append(np.array(action,copy=True))
            result=original(action); tick+=1
            if tick%5==0 or tick in boundary or result[2] or result[3] or tick==base.HORIZON:
                sample()
            return result
        env.step=track
        return env
    def step_hook(agent,frame,*a,**kw):
        # At a camera boundary. The observation has not been followed by any
        # real simulator step until this function returns.
        assert tick%5==0
        # FrozenAgent initializes its clock lazily on its first step.
        before=getattr(agent.core,'t',None)
        before=None if before is None else int(before)
        block=step(agent,frame,*a,**kw)
        core=agent.core; generated[tick]=np.array(block,copy=True)
        if tick>=160 and getattr(core,'ready',False):
            front=core.stream.filter; hist=np.asarray(list(front.history),dtype=np.float32)
            if hist.shape==(8,4,164):
                assert before is not None and before==tick,(tick,before,'missing or misaligned pre-step clock')
                assert int(core.t)==tick+5,(tick,core.t,'misaligned post-step clock')
                snap=front.snapshot()
                row={'obs_tick':tick,'core_tick_before':before,'core_tick_after':int(core.t),
                     'history':hist.copy(),'visible':np.array(front.visible,copy=True),
                     'ages':np.array(front.ages,copy=True)}
                for k in ('x','p','v','size','q'): row['filter_'+k]=np.array(snap[k],copy=True)
                # No detached end-of-block state or future frame is saved as a current observation.
                obs.append(row)
        return block
    base.make_env=make_hook; wm.StructuredOfficialAgent.step=step_hook
    try: actual=h.run(entry['seed'],entry['root_priority'],entry['child_priority'])
    finally: base.make_env=make; wm.StructuredOfficialAgent.step=step
    actual = json_normalize(actual)
    assert tick==len(actions)==actual['result']['steps']==reference['result']['steps']
    assert actual['executed_action_sha256']==reference['executed_action_sha256'], 'Executed action replay differs'
    for key in h.base.REGRESSION_KEYS: assert_exact(actual['result'][key],reference['result'][key],f'result.{key}')
    for key in ('score_trace','executed_labels','macro_transitions'): assert_exact(actual[key],reference[key],key)
    assert len(actual['events'])==len(reference['events'])
    for i,(a,b) in enumerate(zip(actual['events'],reference['events'])):
        for k in ('step','belief','candidates','reason','goal','generated_prefix','physics_frame_prefix','actual'):
            assert_exact(a[k],b[k],f'events[{i}].{k}')
    a=np.stack(actions); assert a.shape==(tick,25)
    hh=hashlib.sha256()
    for x in actions:h.feed(hh,x)
    assert hh.hexdigest()==reference['executed_action_sha256']
    for t,block in generated.items(): assert np.array_equal(a[t:min(t+5,tick)],block[:min(5,tick-t)])
    assert obs,'No complete temporal observations'
    od=stack_dict(obs); ot=od['obs_tick']; assert np.all(np.diff(ot)>0) and np.all(ot%5==0)
    assert np.array_equal(od['core_tick_before'],ot) and np.array_equal(od['core_tick_after'],ot+5)
    # Current-frame temporal belief is sampled after agent.step computation,
    # but BEFORE any of its five commands execute in the real simulator.
    obs_by_tick={int(row['obs_tick']):row for row in obs}
    for e in reference['events']:
        t=int(e['step']); b=e['belief']
        if t in obs_by_tick:
            row=obs_by_tick[t]
            assert np.array_equal(row['history'],np.asarray(b['history'],dtype=np.float32)),(t,'history timing mismatch')
            for k in ('x','p','v','size','q'):
                assert np.array_equal(row['filter_'+k],np.asarray(b['filter'][k],dtype=row['filter_'+k].dtype)),(t,k,'filter timing mismatch')
    pt=np.array(sorted(physical),dtype=np.int64); pd=stack_dict([physical[t] for t in pt])
    assert set(ot)<=set(pt) and boundary<=set(pt) and pt[0]==0 and pt[-1]==tick
    for t in reference['macro_transitions']:
        for b,key in ((t['start_step'],'physical_initial'),(t['end_step'],'physical_successor')):
            for k in FIELDS: assert np.array_equal(physical[b][k],np.asarray(t[key]['fields'][k])),(b,k)
    intervals=[]; pts=set(pt); ots=set(ot)
    for t in reference['macro_transitions']:
        start,end=t['start_step'],t['end_step']
        full=[int(o) for o in ot if start<=o and o+5<=end and o+5 in pts]
        observed_pairs=[o for o in full if o+5 in ots]
        lead=min(end-start,(-start)%5)
        trail=min(end-start-lead,end%5)
        intervals.append(dict(start=start,end=end,target=t['goal']['object'],
            duration=end-start,initial_count=t['initial_count'],endpoint_count=t['endpoint_count'],
            local_peak=t['local_peak'],full_motor_blocks=full,observed_transition_blocks=observed_pairs,
            leading_partial_ticks=lead,trailing_partial_ticks=trail))
    assert all(np.isfinite(z).all() for z in list(od.values())+list(pd.values())+[a])
    arrays=dict(od,**{'physical_'+k:z for k,z in pd.items()},physical_tick=pt,
                executed_actions=a,score_trace=np.asarray(reference['score_trace'],dtype=np.int64))
    return arrays,intervals


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True); args=ap.parse_args()
    out=args.out; assert out.resolve().is_relative_to(v.ROOT.resolve()) and out.name=='hrwm_cross_scale_bridge8_v3'
    cfg=v.read(v.CFG); proto=v.read(v.PROTO); manifest=v.read(v.DATA/'protocol.json'); index=v.read(v.DATA/'branch_index.json')
    assert v.sha(v.CFG)==manifest['configuration_sha256'] and v.sha(v.PROTO)==manifest['source_macro_protocol_sha256']
    assert v.sha(h.__file__)==manifest['collector_sha256']
    for k,p in [('script_sha256',h.rich.__file__),('foundation_sha256',h.f.__file__),('harness_sha256',h.base.__file__)]: assert v.sha(p)==proto[k]
    train=set(cfg['macro_train']); forbidden=set(cfg['macro_validation'])|set(proto['reserved_seeds'])
    assert len(index)==286 and len(manifest['seeds'])==46 and set(manifest['seeds'])<=train and not set(manifest['seeds'])&forbidden
    groups=defaultdict(dict)
    for e in index:
        assert e['seed'] in train and e['seed'] not in forbidden
        k=(e['root_priority'],e['child_priority']); assert k not in groups[e['seed']];groups[e['seed']][k]=e
    assert set(groups)==set(manifest['seeds'])
    # Selection depends only on seed and presence of branches, never outcomes.
    pool=sorted(s for s,g in groups.items() if (0,0) in g and (1,0) in g and any(c>0 for r,c in g))
    seeds=np.random.default_rng(RNG).choice(pool,N,replace=False).astype(int).tolist()
    assert all(h.f.scene_split(s)=='train' for s in seeds)
    entries=[]
    for s in seeds:
        g=groups[s]; third=min((r,c) for r,c in g if c>0)
        for k in ((0,0),(1,0),third):entries.append(g[k])
    metadata=dict(script_sha256=v.sha(__file__),source_index_sha256=v.sha(v.DATA/'branch_index.json'),
        collector_sha256=v.sha(h.__file__),rng=RNG,seeds=seeds,entries=entries,
        selection='8 train scenes with child branch; nominal, alternative root, first available nonnominal child',
        policy='unchanged original replay; physical fields offline labels only',reserved_trajectories_opened=0,validation_trajectories_opened=0)
    out.mkdir(parents=True,exist_ok=True); protocol=out/'protocol.json'
    if protocol.exists():assert v.read(protocol)==metadata
    else: assert not any(out.iterdir());h.write(protocol,metadata)
    print('[PROTOCOL]',seeds,'episodes',len(entries),flush=True)
    h.wm.load_components(); summaries=[]
    for i,e in enumerate(entries):
        seed,r,s=e['seed'],e['root_priority'],e['child_priority']; src=Path(e['file'])
        assert src.parent in (v.DATA,v.ROOT/'hrwm_intermediate_branch_pilot12_v1') and src.name==f'{seed}_r{r}_s{s}.json'
        assert v.sha(src)==e['sha256'];ref=v.read(src)
        assert (ref['seed'],ref['root_priority'],ref['child_priority'])==(seed,r,s)
        path=out/f'{seed}_r{r}_s{s}.npz'; meta=path.with_suffix('.json')
        if meta.exists():
            rec=v.read(meta); assert rec['entry']==e and v.sha(path)==rec['npz_sha256']
        else:
            with path.with_suffix('.log').open('w') as log,contextlib.redirect_stdout(log):arrays,intervals=replay(e,ref)
            tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);tmp.replace(path)
            rec=dict(entry=e,npz_sha256=v.sha(path),action_sha256=ref['executed_action_sha256'],
                steps=len(arrays['executed_actions']),observed_frames=len(arrays['obs_tick']),
                physical_samples=len(arrays['physical_tick']),macro_intervals=intervals,
                full_motor_blocks=sum(len(t['full_motor_blocks']) for t in intervals),
                observed_transition_blocks=sum(len(t['observed_transition_blocks']) for t in intervals))
            h.write(meta,rec)
        summaries.append(rec)
        print('[PASS REPLAY]',i+1,'/',len(entries),seed,r,s,'frames',rec['observed_frames'],
              'macro intervals',len(rec['macro_intervals']),'aligned pairs',rec['observed_transition_blocks'],flush=True)
        h.write(out/'partial_summary.json',dict(completed=len(summaries),episodes=summaries))
    summary=dict(scenes=len(seeds),episodes=len(summaries),frames=sum(r['observed_frames'] for r in summaries),
                 macro_intervals=sum(len(r['macro_intervals']) for r in summaries),
                 full_motor_blocks=sum(r['full_motor_blocks'] for r in summaries),
                 observed_transition_blocks=sum(r['observed_transition_blocks'] for r in summaries),
                 exact_replay=True,training=False,reserved_trajectories_opened=0,validation_trajectories_opened=0)
    h.write(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
