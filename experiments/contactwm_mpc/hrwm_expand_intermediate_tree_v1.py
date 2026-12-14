"""Expand the verified 12-scene tree to its complete training-only eligible pool."""
import contextlib
import json
from pathlib import Path
import numpy as np
from experiments.contactwm_mpc import hrwm_intermediate_branch_pilot_v1 as p

PILOT = p.ROOT / 'hrwm_intermediate_branch_pilot12_v1'
OUT = p.ROOT / 'hrwm_intermediate_branch_expanded_v1'
EXPECTED = 'bb73d54283199d168db3248e0013485002a9d75e976aae86a2fd599e126976b9'


def main():
    protocol = p.read(PILOT / 'protocol.json')
    old_groups = p.read(PILOT / 'groups.json')
    macro = p.read(p.DATA / 'protocol.json')
    cfg = p.read(p.CONFIG)
    train = set(map(int, cfg['macro_train']))
    all_train = set(map(int, macro['training_seeds']))
    reserved = set(map(int, macro['reserved_seeds']))
    assert len(train) == 54 and len(all_train) == 72 and train <= all_train
    assert not train & reserved
    assert p.sha(p.__file__) == protocol['script_sha256'] == EXPECTED
    assert p.sha(p.DATA / 'protocol.json') == protocol['macro_protocol_sha256']
    assert p.sha(p.CONFIG) == protocol['configuration_sha256']
    for k, path in [('script_sha256', p.rich.__file__), ('foundation_sha256', p.f.__file__), ('harness_sha256', p.base.__file__)]:
        assert p.sha(path) == macro[k]
    assert protocol['training_partition'] == sorted(train)
    assert protocol['root_min_remaining'] == p.ROOT_MIN and protocol['child_min_remaining'] == p.CHILD_MIN
    assert protocol['reserved_files_opened'] == protocol['validation_files_opened'] == 0
    seeds = list(map(int, np.random.default_rng(p.RNG_SEED).permutation(sorted(protocol['eligible_pool']))))
    assert len(seeds) == 46 and len(set(seeds)) == 46 and set(seeds) <= train
    assert seeds[:12] == protocol['seeds'] == [g['seed'] for g in old_groups]
    assert sum(g['episodes'] for g in old_groups) == 70
    assert p.report(old_groups) == p.read(PILOT / 'summary.json')
    manifest = {'source_pilot': str(PILOT), 'pilot_protocol_sha256': p.sha(PILOT / 'protocol.json'),
                'pilot_groups_sha256': p.sha(PILOT / 'groups.json'), 'pilot_summary_sha256': p.sha(PILOT / 'summary.json'),
                'collector_sha256': EXPECTED, 'script_sha256': p.sha(__file__), 'seeds': seeds,
                'reused_seeds': seeds[:12], 'new_seeds': seeds[12:], 'training_partition': sorted(train),
                'reserved_files_opened': 0, 'validation_files_opened': 0,
                'source_macro_protocol_sha256': protocol['macro_protocol_sha256'],
                'configuration_sha256': protocol['configuration_sha256']}
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'protocol.json').exists():
        assert p.read(OUT/'protocol.json') == manifest, 'Resume protocol mismatch'
    else:
        assert not any(OUT.iterdir())
        p.write(OUT/'protocol.json', manifest)
    print('[PROTOCOL] reuse 12 scenes; expand 34 scenes', flush=True)
    p.wm.load_components()
    groups = []
    sources = []
    for i, seed in enumerate(seeds):
        assert seed in train and seed not in reserved and p.f.scene_split(seed) == 'train'
        reused = i < 12
        folder = PILOT if reused else OUT
        def logged(r,s):
            path = folder / f'{seed}_r{r}_s{s}.json'
            if path.exists():
                row = p.read(path)
                assert (row['seed'], row['root_priority'], row['child_priority']) == (seed,r,s)
                print('[REUSE]' if reused else '[RESUME]', seed,r,s, flush=True)
            else:
                assert not reused, f'Missing pilot episode {path}'
                with path.with_suffix('.log').open('w') as log, contextlib.redirect_stdout(log):
                    row = p.run(seed,r,s)
                p.write(path,row)
                print('[BRANCH]',seed,r,s,p.episode_score(row),flush=True)
            sources.append({'seed':seed,'root_priority':r,'child_priority':s,'file':str(path),'sha256':p.sha(path)})
            return row
        nom = logged(0,0)
        if reused:
            mismatch = old_groups[i]['historical_regression_differences']
        else:
            old = p.read(p.DATA / f'{seed}_priority0.json')
            assert old['seed'] == seed and old['variant'] == 'priority0'
            mismatch = [k for k in p.base.REGRESSION_KEYS if old[k] != nom['result'][k]]
            with (OUT/f'{seed}_baseline.log').open('w') as log, contextlib.redirect_stdout(log):
                raw, digest = p.baseline(seed)
            assert all(raw[k] == nom['result'][k] for k in p.base.REGRESSION_KEYS)
            assert digest == nom['executed_action_sha256']
            print('[PASS LOCAL NOMINAL ACTION REGRESSION]',seed,'historical differences',mismatch,flush=True)
        branches=[]
        for r in range(len(nom['events'][0]['candidates'])):
            first=nom if r==0 else logged(r,0)
            p.compare(nom,first,0)
            children=[first]
            if len(first['events'])>1 and first['events'][1]['goal'] is not None and first['events'][1]['step']<first['result']['steps']:
                for s in range(1,len(first['events'][1]['candidates'])):
                    child=logged(r,s)
                    p.compare(nom,child,0); p.compare(first,child,1)
                    children.append(child)
            branches.append(children)
        roots=[b[0] for b in branches]; leaves=[c for b in branches for c in b]
        greedy_root=max(range(len(roots)),key=lambda r:p.local_score(roots[r],0))
        greedy=max(branches[greedy_root],key=lambda v:p.local_score(v,1) if len(v['macro_transitions'])>1 else p.local_score(v,0))
        selected={'nominal':nom,'greedy':greedy,'lookahead2':max(leaves,key=p.two_score),
                  'oracle1':max(roots,key=p.episode_score),'oracle2':max(leaves,key=p.episode_score)}
        row={'seed':seed,'episodes':len(leaves),'branching_child_nodes':sum(len(b)>1 for b in branches),
             'historical_regression_differences':mismatch,
             'informative_root':len({p.episode_score(v)[0] for v in roots})>1,
             'informative_child':any(len({p.episode_score(v)[0] for v in b})>1 for b in branches),
             'strategies':{k:{'peak':p.episode_score(v)[0],'final':p.episode_score(v)[1],
                              'choice':[v['root_priority'],v['child_priority']]} for k,v in selected.items()}}
        if reused: assert row == old_groups[i], ('Pilot score regression',seed)
        groups.append(row)
        p.write(OUT/'groups.json',groups); p.write(OUT/'branch_index.json',sources)
        p.write(OUT/'partial_summary.json',p.report(groups))
        print('[PASS TREE]',i+1,'/',len(seeds),json.dumps(row),flush=True)
    assert len(groups)==46 and len(sources)==sum(g['episodes'] for g in groups)
    assert sum(s['seed'] in seeds[:12] for s in sources)==70
    for key, name in [('pilot_protocol_sha256','protocol.json'),('pilot_groups_sha256','groups.json'),('pilot_summary_sha256','summary.json')]:
        assert p.sha(PILOT/name)==manifest[key]
    assert all(p.sha(s['file'])==s['sha256'] for s in sources)
    result={'all_46':p.report(groups),'new_34_only':p.report(groups[12:]),'pilot_12':p.report(groups[:12]),
            'reused_tree_episodes':70,'new_tree_episodes':len(sources)-70,'learned_planner_tested':False}
    p.write(OUT/'summary.json',result)
    print('[PASS] Pilot results reproduced without simulator replay')
    print('[PASS] All branch hashes verified; reserved and validation unopened')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
