"""Training-only, replay-verified two-decision tree. No new model training."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import numpy as np
from experiments.contactwm_mpc import collect_hierarchical_transitions as rich
from experiments.contactwm_mpc import collect_foundation_transitions as f

base, wm, audit = f.base, f.wm, f.audit
ROOT = Path('experiments/contactwm_mpc/runs')
DATA = ROOT / 'hierarchical_transitions96_v1'
CONFIG = ROOT / 'hrwm_multiscale_v2/configuration.json'
RNG_SEED = 2026121012
ROOT_MIN, CHILD_MIN = 800, 250


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, v): base.write(p, v)
def feed(h, a):
    a = np.ascontiguousarray(a)
    h.update(str(a.shape).encode() + a.dtype.str.encode() + a.tobytes())


def choices(b, min_remaining):
    order, cursor = b['order'], int(b['cursor'])
    if b['done'] or b['phase'] != 'select' or b['remaining'] < min_remaining:
        return []
    if not 0 <= cursor < len(order) or len(set(order)) != len(order):
        return []
    stable = set(b['stable'])
    suffix = order[cursor:]
    allowed = [i for i in suffix if i not in stable and b['object_retries'][i] <= 2]
    return allowed if allowed and allowed[0] == suffix[0] else []


def root_ok(b):
    return 1 <= len(b['stable']) <= 2 and len(choices(b, ROOT_MIN)) >= 2


def run(seed, r, s):
    original = (base.make_env, base.image, wm.StructuredOfficialAgent.step,
                wm.DeploymentPolicy.select, wm.DeploymentPolicy.action)
    make, image, agent_step, select, action = original
    agent = env = None
    ticks = 0
    trace = [(0, 0)]
    events, requested, actual = [], set(), {}
    live_labels, block_labels = [], ['home'] * 5
    generated, executed, physics, rgb = [hashlib.sha256() for _ in range(4)]

    def save_actual():
        if ticks not in actual:
            actual[ticks] = {'executed_prefix': executed.hexdigest(),
                             'physical_digest': audit.physical_digest(env),
                             'physical': rich.physical_snapshot(env)}

    def make_hook(*args, **kw):
        nonlocal env
        env = make(*args, **kw)
        step = env.step
        def step_hook(a):
            nonlocal ticks
            result = step(a)
            feed(executed, a)
            live_labels.append(str(block_labels[ticks % 5]))
            ticks += 1
            _, _, terminated, truncated, info = result
            trace.append((int(info['placed']), int(info['count'])))
            if ticks in requested or terminated or truncated or ticks == base.HORIZON or info.get('success', False):
                save_actual()
            return result
        env.step = step_hook
        return env

    def image_hook(e):
        frame = image(e)
        physics.update(audit.physical_digest(e).encode())
        rgb.update(audit.digest(frame, canonical=False).encode())
        return frame

    def agent_hook(a, frame, *args, **kw):
        nonlocal agent, block_labels
        agent = a
        block = agent_step(a, frame, *args, **kw)
        core = a.core
        block_labels = list(core.records[-1]['labels']) if getattr(core, 'ready', False) and core.records else ['home'] * 5
        assert len(block_labels) == 5
        return block

    def event(b, candidates, reason):
        t = int(b['step'])
        assert ticks <= t <= ticks + 4, (ticks, t)
        requested.add(t)
        if t == ticks: save_actual()
        return {'step': t, 'belief': b, 'candidates': candidates,
                'reason': reason, 'goal': None,
                'generated_prefix': generated.hexdigest(),
                'physics_frame_prefix': physics.hexdigest(),
                'rgb_frame_prefix': rgb.hexdigest()}

    def select_hook(p, d):
        assert isinstance(d, wm.ImaginedEnv)
        b = f.capture_belief(agent, p, d)
        if not events and not root_ok(b):
            return select(p, d)
        depth = len(events)
        # Refuse ambiguous first/second decisions at the same controller tick.
        if events and b['step'] <= events[-1]['step']:
            assert depth > 2 and b['step'] == events[-1]['step'], (seed, r, s, 'same-tick decision')
            events.pop()
            depth = len(events)
        candidates = choices(b, ROOT_MIN if depth == 0 else CHILD_MIN)
        if depth == 1 and not (1 <= len(b['stable']) <= 2): candidates = []
        e = event(b, candidates, 'selection')
        events.append(e)
        priority = r if depth == 0 else s if depth == 1 else 0
        if priority:
            assert priority < len(candidates), (seed, depth, candidates, priority)
            target = candidates[priority]
            order, cursor = list(b['order']), int(b['cursor'])
            new_order = order[:cursor] + [target] + [i for i in order[cursor:] if i != target]
            old = p.order
            p.order = (np.asarray(new_order, dtype=old.dtype) if isinstance(old, np.ndarray)
                       else tuple(new_order) if isinstance(old, tuple) else new_order)
        result = select(p, d)
        if not p.done:
            e['goal'] = f.goal_descriptor(p, d)
            if depth < 2 and candidates:
                assert e['goal']['object'] == candidates[priority]
        else:
            e['reason'] = 'controller_stop'
            assert not priority
        return result

    def action_hook(p, d, t):
        a, label = action(p, d, t)
        if a is None and events and d.elapsed_steps > events[-1]['step'] and events[-1]['goal'] is not None:
            events.append(event(f.capture_belief(agent, p, d), [], 'controller_stop'))
        generated.update(str(label).encode() + b'\0')
        if a is None: generated.update(b'NONE')
        else: feed(generated, a)
        return a, label

    base.make_env, base.image = make_hook, image_hook
    wm.StructuredOfficialAgent.step = agent_hook
    wm.DeploymentPolicy.select, wm.DeploymentPolicy.action = select_hook, action_hook
    try:
        result = base.run_episode(seed, 'nominal')
    finally:
        (base.make_env, base.image, wm.StructuredOfficialAgent.step,
         wm.DeploymentPolicy.select, wm.DeploymentPolicy.action) = original
    assert ticks == result['steps'] and trace[-1][1] == result['final_count']
    assert max(x[0] for x in trace) == result['max_placed']
    assert ticks in actual, 'Missing terminal physical labels'
    events = [e for e in events if e['step'] <= ticks]
    assert events and events[0]['goal'] is not None and events[0]['step'] < ticks
    transitions = []
    for i, e in enumerate(events):
        t = e['step']
        assert t in actual
        e['actual'] = actual[t]
        if e['goal'] is None or t == ticks: continue
        end = events[i+1]['step'] if i+1 < len(events) else ticks
        assert t < end and end in actual
        nxt = events[i+1] if i+1 < len(events) else None
        transitions.append({'initial': e['belief'], 'goal': e['goal'],
                            'successor': nxt['belief'] if nxt else None,
                            'physical_initial': actual[t]['physical'], 'physical_successor': actual[end]['physical'],
                            'start_step': t, 'end_step': end, 'duration_ticks': end-t,
                            'initial_count': trace[t][1], 'endpoint_count': trace[end][1],
                            'local_peak': max(p for p, _ in trace[t:end+1]),
                            'prefix_peak': max(p for p, _ in trace[:t+1]),
                            'continuation_peak': max(p for p, _ in trace[end:]),
                            'episode_peak': result['max_placed'], 'episode_final': result['final_count'],
                            'remaining_before': base.HORIZON-t, 'remaining_after': base.HORIZON-end,
                            'endpoint_reason': nxt['reason'] if nxt else 'episode_end'})
    assert transitions
    for j, tr in enumerate(transitions[:2]):
        target = tr['goal']['object']
        labels = live_labels[tr['start_step']:tr['end_step']]
        assert any(label.startswith(f'object_{target}/') for label in labels), (seed, r, s, j, 'selected target never executed', target, labels[:10])
    if s: assert len(transitions) >= 2 and events[1]['goal'] is not None
    return {'seed': seed, 'root_priority': r, 'child_priority': s, 'result': result,
            'events': events, 'macro_transitions': transitions, 'score_trace': trace, 'executed_labels': live_labels,
            'executed_action_sha256': executed.hexdigest()}


def compare(a, b, depth):
    x, y = a['events'][depth], b['events'][depth]
    for k in ('step', 'belief', 'candidates', 'generated_prefix', 'physics_frame_prefix', 'actual'):
        assert x[k] == y[k], ('Unmatched prefix', a['seed'], depth, k)
    t = x['step']
    assert a['score_trace'][:t+1] == b['score_trace'][:t+1]
    assert a['executed_labels'][:t] == b['executed_labels'][:t]
    if depth:
        # Continuation and episode outcomes may differ AFTER this matched prefix.
        future = {'continuation_peak', 'episode_peak', 'episode_final'}
        def prefix_rows(row):
            return [{k:v for k,v in tr.items() if k not in future} for tr in row['macro_transitions'][:depth]]
        assert prefix_rows(a) == prefix_rows(b), ('Unmatched transition', a['seed'], depth)
    if x['rgb_frame_prefix'] != y['rgb_frame_prefix']:
        print('[RGB PREFIX DIFFERENCE; belief and physics match]', a['seed'], depth, flush=True)


def baseline(seed):
    make = base.make_env
    h = hashlib.sha256()
    def wrapper(*args, **kw):
        env = make(*args, **kw)
        step = env.step
        def track(a):
            result = step(a)
            feed(h, a)
            return result
        env.step = track
        return env
    base.make_env = wrapper
    try: result = base.run_episode(seed, 'nominal')
    finally: base.make_env = make
    return result, h.hexdigest()


def local_score(row, depth):
    t = row['macro_transitions'][depth]
    return (max(t['prefix_peak'], t['local_peak']), t['endpoint_count'], -t['duration_ticks'])


def two_score(row):
    ts = row['macro_transitions'][:2]
    return (max(ts[0]['prefix_peak'], *(t['local_peak'] for t in ts)),
            ts[-1]['endpoint_count'], -sum(t['duration_ticks'] for t in ts))


def episode_score(row):
    v = row['result']
    return (v['max_placed'], v['final_count'])


def report(groups):
    names = ('nominal', 'greedy', 'lookahead2', 'oracle1', 'oracle2')
    def vector(name): return np.array([g['strategies'][name]['peak'] for g in groups])
    ref = vector('nominal')
    rng = np.random.default_rng(RNG_SEED)
    ids = rng.integers(len(groups), size=(10000, len(groups)))
    def stats(name, against='nominal'):
        p = vector(name); d = p-vector(against)
        final = np.array([g['strategies'][name]['final'] for g in groups])
        final_diff = final - np.array([g['strategies'][against]['final'] for g in groups])
        return {'mean_peak': float(p.mean()), 'mean_final': float(final.mean()),
                'gain': float(d.mean()), 'ci95': np.percentile(d[ids].mean(1), [2.5,97.5]).tolist(),
                'final_gain': float(final_diff.mean()), 'final_ci95': np.percentile(final_diff[ids].mean(1), [2.5,97.5]).tolist(),
                'four_box_peak_rate': float((p==4).mean()), 'four_box_final_rate': float((final==4).mean()),
                'wins': int((d>0).sum()), 'losses': int((d<0).sum()), 'ties': int((d==0).sum())}
    return {'scenes':len(groups), 'executed_tree_episodes':sum(g['episodes'] for g in groups),
            'branching_child_nodes':sum(g['branching_child_nodes'] for g in groups),
            'scenes_with_child_branching':sum(g['branching_child_nodes']>0 for g in groups),
            'scenes_with_informative_root':sum(g['informative_root'] for g in groups),
            'scenes_with_informative_child':sum(g['informative_child'] for g in groups),
            'strategies':{n:stats(n) for n in names},
            'lookahead2_vs_greedy':stats('lookahead2','greedy'), 'oracle2_vs_oracle1':stats('oracle2','oracle1'),
            'closed_loop_learned_planner_tested':False, 'reserved_files_opened':0, 'validation_files_opened':0}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); ap.add_argument('--scenes',type=int,default=12)
    args = ap.parse_args(); out = args.out
    proto, config = read(DATA/'protocol.json'), read(CONFIG)
    train, reserved = set(map(int,config['macro_train'])), set(map(int,proto['reserved_seeds']))
    all_train = set(map(int,proto['training_seeds']))
    assert len(train)==54 and len(all_train)==72 and train <= all_train and not train & reserved
    for k, p in [('script_sha256',rich.__file__),('foundation_sha256',f.__file__),('harness_sha256',base.__file__)]:
        assert sha(p)==proto[k], (k,p)
    eligible = {}
    for seed in sorted(train):
        assert f.scene_split(seed)=='train'
        p = DATA/f'{seed}_priority0.json'; old = read(p)
        assert old['seed']==seed and old['variant']=='priority0'
        roots = [t for t in old['macro_transitions'] if root_ok(t['initial'])]
        if roots: eligible[seed] = {'archive':str(p),'anchor_step':roots[0]['start_step']}
    seeds = list(map(int,np.random.default_rng(RNG_SEED).permutation(sorted(eligible))[:args.scenes]))
    assert len(seeds)==args.scenes
    out.mkdir(parents=True,exist_ok=False)
    write(out/'protocol.json', {'seeds':seeds,'eligible_pool':sorted(eligible),'seed':RNG_SEED,
          'root_min_remaining':ROOT_MIN,'child_min_remaining':CHILD_MIN,'selection':'move candidate to front of suffix',
          'training_partition':sorted(train),'reserved_files_opened':0,'validation_files_opened':0,
          'script_sha256':sha(__file__),'macro_protocol_sha256':sha(DATA/'protocol.json'),'configuration_sha256':sha(CONFIG)})
    print('[PROTOCOL]',seeds,'eligible_pool',len(eligible),flush=True)
    wm.load_components(); groups=[]
    def logged(seed,r,s):
        with (out/f'{seed}_r{r}_s{s}.log').open('w') as log, contextlib.redirect_stdout(log):
            row=run(seed,r,s)
        write(out/f'{seed}_r{r}_s{s}.json',row)
        print('[BRANCH]',seed,r,s,'peak/final',episode_score(row),'root',row['events'][0]['step'],flush=True)
        return row
    for i,seed in enumerate(seeds):
        nom=logged(seed,0,0)
        old=read(eligible[seed]['archive'])
        mismatch=[k for k in base.REGRESSION_KEYS if old[k]!=nom['result'][k]]
        if i==0 or mismatch:
            with (out/f'{seed}_baseline.log').open('w') as log, contextlib.redirect_stdout(log):
                raw, digest=baseline(seed)
            assert all(raw[k]==nom['result'][k] for k in base.REGRESSION_KEYS)
            assert digest==nom['executed_action_sha256'], 'Nominal instrumentation changed executed actions'
            print('[PASS LOCAL NOMINAL ACTION REGRESSION]',seed,'historical_differences',mismatch,flush=True)
        if nom['events'][0]['step']!=eligible[seed]['anchor_step']:
            print('[ARCHIVE ANCHOR SHIFT]',seed,eligible[seed]['anchor_step'],nom['events'][0]['step'],flush=True)
        branches=[]
        for r in range(len(nom['events'][0]['candidates'])):
            first=nom if r==0 else logged(seed,r,0)
            compare(nom,first,0)
            children=[first]
            if len(first['events'])>1 and first['events'][1]['goal'] is not None and first['events'][1]['step']<first['result']['steps']:
                for s in range(1,len(first['events'][1]['candidates'])):
                    child=logged(seed,r,s); compare(nom,child,0); compare(first,child,1); children.append(child)
            branches.append(children)
        roots=[b[0] for b in branches]; leaves=[c for b in branches for c in b]
        greedy_root=max(range(len(roots)),key=lambda r:local_score(roots[r],0))
        greedy=max(branches[greedy_root],key=lambda v:local_score(v,1) if len(v['macro_transitions'])>1 else local_score(v,0))
        selected={'nominal':nom,'greedy':greedy,'lookahead2':max(leaves,key=two_score),
                  'oracle1':max(roots,key=episode_score),'oracle2':max(leaves,key=episode_score)}
        row={'seed':seed,'episodes':len(leaves),'branching_child_nodes':sum(len(b)>1 for b in branches),
             'historical_regression_differences':mismatch,
             'informative_root':len({episode_score(v)[0] for v in roots})>1,
             'informative_child':any(len({episode_score(v)[0] for v in b})>1 for b in branches),
             'strategies':{k:{'peak':episode_score(v)[0],'final':episode_score(v)[1],
                              'choice':[v['root_priority'],v['child_priority']]} for k,v in selected.items()}}
        groups.append(row); write(out/'groups.json',groups); write(out/'partial_summary.json',report(groups))
        print('[PASS TREE]',json.dumps(row),flush=True)
    write(out/'summary.json',report(groups)); print('\n========== TREE RESULTS ==========\n'+json.dumps(report(groups),indent=2),flush=True)

if __name__=='__main__': main()
