# Independent Contact-TD-MPC recorder.
# Generated from the verified inherited recorder.
# Original source is not modified.

import hashlib
import numpy as np

from experiments.contactwm_mpc import (
    hrwm_expanded_global_live_v1 as gl
)

h = gl.live.h

base = h.base
wm = h.wm
f = h.f
audit = h.audit
rich = h.rich
feed = h.feed
root_ok = h.root_ok
choices = h.choices
ROOT_MIN = h.ROOT_MIN
CHILD_MIN = h.CHILD_MIN
pick = gl.live.p.pick

def run(seed, mode, score_fn, rng, limit=None):
    r = s = 0
    cancelled = []
    assert mode in ('nominal', 'greedy', 'exploratory')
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
        nonlocal r, s
        assert isinstance(d, wm.ImaginedEnv)
        b = f.capture_belief(agent, p, d)
        if not events and not root_ok(b):
            return select(p, d)
        depth = len(events)
        same_tick = False

        if events and b['step'] <= events[-1]['step']:
            assert b['step'] == events[-1]['step']

            if limit is not None:
                assert depth > 2

            same_tick = True
            previous = events.pop()

            cancelled.append({
                'step': previous['step'],
                'goal': previous['goal'],
                'behavior': previous.get('behavior'),
            })

            depth = len(events)
        candidates = choices(b, ROOT_MIN if depth == 0 else CHILD_MIN)
        if depth == 1 and not (1 <= len(b['stable']) <= 2): candidates = []
        e = event(b, candidates, 'selection')
        events.append(e)
        priority = 0
        scores = None
        greedy = None
        propensity = None

        eligible = (
            len(candidates) > 1
            and 1 <= len(b['stable']) <= 2
            and not same_tick
            and (limit is None or depth < limit)
        )

        if eligible:
            scores = score_fn(b, candidates)
            greedy = int(pick(scores))

            if mode == 'nominal':
                priority = 0
                propensity = 1.0

            elif mode == 'greedy':
                priority = greedy
                propensity = 1.0

            elif mode == 'exploratory':
                epsilon = 0.35

                if rng.random() < epsilon:
                    priority = int(
                        rng.integers(len(candidates))
                    )
                else:
                    priority = greedy

                propensity = (
                    epsilon / len(candidates)
                    + (1.0 - epsilon)
                    * int(priority == greedy)
                )

        if depth == 0:
            r = priority

        elif depth == 1:
            s = priority

        e['behavior'] = dict(
            mode=mode,
            eligible=bool(eligible),
            priority=int(priority),
            greedy_priority=greedy,
            candidate_scores=(
                scores.tolist()
                if scores is not None
                else None
            ),
            propensity=propensity,
            same_tick_reselection=same_tick,
        )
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
            if (depth < 2 or priority) and candidates:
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
    if not events or events[0]['goal'] is None or events[0]['step'] >= ticks:
        return dict(
            seed=seed,
            mode=mode,
            root_priority=r,
            child_priority=s,
            result=result,
            events=events,
            cancelled_events=cancelled,
            macro_transitions=[],
            score_trace=trace,
            executed_labels=live_labels,
            executed_action_sha256=executed.hexdigest(),
            no_eligible_root=True,
        )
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
    return {'seed': seed, 'mode': mode,
            'cancelled_events': cancelled,
            'no_eligible_root': False,
            'root_priority': r, 'child_priority': s, 'result': result,
            'events': events, 'macro_transitions': transitions, 'score_trace': trace, 'executed_labels': live_labels,
            'executed_action_sha256': executed.hexdigest()}

