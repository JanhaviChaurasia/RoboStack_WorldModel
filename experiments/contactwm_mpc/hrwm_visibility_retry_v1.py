import ast
import contextlib
import inspect
import json
import textwrap
from pathlib import Path

import numpy as np

from assignment.training.planning import structured_agent as wm
from assignment.training.data.signals import scene_split

from . import lowering_counterfactual as runner
from . import hrwm_branch_compositional_v1 as v

ROOT = Path("experiments/contactwm_mpc/runs")
OUT = ROOT / "hrwm_visibility_retry_v1"

SEED = 20261211
ARMS = ("nominal", "visibility_retry")


def save(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def compile_hook(source, name):
    ast.parse(source)
    ns = {}
    exec(compile(source, "<retry_hook>", "exec"), vars(wm), ns)
    return ns[name]


def observation_hook():

    source = textwrap.dedent(
        inspect.getsource(wm.protected_observe)
    )

    anchor = "acquired, released = update_protection("

    assert source.count(anchor) == 1

    lines = source.splitlines()
    i = next(
        i for i, line in enumerate(lines)
        if anchor in line
    )

    indent = lines[i][:len(lines[i])-len(lines[i].lstrip())]

    lines.insert(
        i,
        indent +
        "self._retry_visible = np.asarray(visible, dtype=bool).copy()"
    )

    return compile_hook(
        "\n".join(lines) + "\n",
        "protected_observe"
    )


def recovery_hook():

    source = textwrap.dedent(
        inspect.getsource(wm.protected_recover)
    )

    anchor = '    state["deferred"].update(blocked)'

    assert source.count(anchor) == 1

    insertion = '''
    retry_before = candidates.copy()

    visible = getattr(env, "_retry_visible", None)

    if visible is not None:

        visible = np.asarray(visible, dtype=bool)
        assert visible.shape == (4,)

        if (
            candidates
            and candidates[0] == failed_object
            and not visible[failed_object]
        ):

            alternatives = [
                i for i in candidates
                if i != failed_object and visible[i]
            ]

            if alternatives:

                promoted = alternatives[0]

                candidates = [promoted] + [
                    i for i in candidates
                    if i != promoted
                ]

    assert sorted(candidates) == sorted(retry_before)

    event = {
        "step": int(env.elapsed_steps),
        "failed_object": int(failed_object),
        "stable": list(map(int, stable)),
        "protected": np.flatnonzero(
            state["protected"]
        ).tolist(),
        "before": list(map(int, retry_before)),
        "proposed": list(map(int, candidates)),
        "visible": (
            visible.tolist()
            if visible is not None else None
        ),
        "retry_count": int(
            self.object_retries[failed_object]
        ),
        "would_change": candidates != retry_before
    }

    if not _retry_experiment_runtime["enabled"]:
        candidates = retry_before

    event["after"] = list(map(int, candidates))
    event["intervened"] = candidates != retry_before

    _retry_experiment_runtime["events"].append(event)

'''

    return compile_hook(
        source.replace(
            anchor,
            insertion + "\n" + anchor,
            1
        ),
        "protected_recover"
    )


@contextlib.contextmanager
def intervention(arm):

    original_observe = wm.protected_observe
    original_make = wm.FrozenAgent.make_environment
    original_recover = wm.DeploymentPolicy.recover
    original_step = wm.FrozenAgent.step

    observe = observation_hook()
    recover = recovery_hook()

    events = []
    blocks = []

    def make_environment(self):

        env = original_make(self)

        assert isinstance(env, wm.ImaginedEnv)

        visible = getattr(
            self, "_retry_visible", None
        )

        if visible is not None:
            env._retry_visible = visible.copy()

        return env

    def step(self, frame):

        tick = int(self.t)

        action = original_step(self, frame)

        if action is not None:
            blocks.append((
                tick,
                np.asarray(action).copy()
            ))

        return action

    assert not hasattr(
        wm, "_retry_experiment_runtime"
    )

    wm._retry_experiment_runtime = dict(
        enabled=arm == "visibility_retry",
        events=events
    )

    wm.protected_observe = observe
    wm.FrozenAgent.make_environment = make_environment
    wm.DeploymentPolicy.recover = recover
    wm.FrozenAgent.step = step

    try:
        yield events, blocks

    finally:

        wm.protected_observe = original_observe
        wm.FrozenAgent.make_environment = original_make
        wm.DeploymentPolicy.recover = original_recover
        wm.FrozenAgent.step = original_step

        del wm._retry_experiment_runtime


def run(seed, arm):

    directory = OUT / str(seed) / arm

    directory.mkdir(
        parents=True, exist_ok=False
    )

    with intervention(arm) as (events, blocks):

        result = runner.logged_run(
            seed, "nominal", directory
        )

    changed = [
        e for e in events if e["intervened"]
    ]

    row = dict(
        seed=int(seed),
        arm=arm,
        peak=int(result["max_placed"]),
        final=int(result["final_count"]),
        steps=int(result["steps"]),
        recovery_calls=len(events),
        visibility_available=sum(
            e["visible"] is not None
            for e in events
        ),
        opportunities=sum(
            e["would_change"] for e in events
        ),
        interventions=len(changed),
        first_intervention_tick=(
            changed[0]["step"] if changed else None
        ),
        events=events
    )

    assert blocks

    save(directory / "result.json", row)

    np.savez_compressed(
        directory / "commands.npz",
        ticks=np.asarray([
            t for t, _ in blocks
        ]),
        actions=np.stack([
            a for _, a in blocks
        ])
    )

    print(
        "[RESULT]",
        json.dumps({
            k: val for k, val in row.items()
            if k != "events"
        }),
        flush=True
    )

    for e in changed:
        print(
            "[INTERVENTION]",
            json.dumps(e),
            flush=True
        )

    return row, blocks


def verify_prefix(left, right, tick):

    def flatten(blocks):

        return [
            (t+j, action)
            for t, block in blocks
            for j, action in enumerate(block)
            if tick is None or t+j < tick
        ]

    a = flatten(left)
    b = flatten(right)

    assert len(a) == len(b), (
        len(a), len(b), tick
    )

    assert len(a) > 0

    for (ta, aa), (tb, ab) in zip(a, b):

        assert ta == tb

        np.testing.assert_array_equal(aa, ab)

    return dict(
        checked_commands=len(a),
        full_trajectory=tick is None
    )


def summarize(rows):

    report = {}

    for arm in ARMS:

        rr = [r[arm] for r in rows]

        report[arm] = dict(
            scenes=len(rr),
            mean_peak=float(np.mean([
                r["peak"] for r in rr
            ])),
            mean_final=float(np.mean([
                r["final"] for r in rr
            ])),
            four_peak=sum(
                r["peak"] == 4 for r in rr
            ),
            four_final=sum(
                r["final"] == 4 for r in rr
            ),
            recovery_calls=sum(
                r["recovery_calls"] for r in rr
            ),
            opportunities=sum(
                r["opportunities"] for r in rr
            ),
            interventions=sum(
                r["interventions"] for r in rr
            ),
            changed_scenes=sum(
                r["interventions"] > 0 for r in rr
            )
        )

    report["paired"] = {}

    for key in ("peak", "final"):

        delta = np.asarray([
            r["visibility_retry"][key]
            - r["nominal"][key]
            for r in rows
        ], dtype=float)

        rng = np.random.default_rng(SEED)

        boot = delta[
            rng.integers(
                len(delta),
                size=(10000, len(delta))
            )
        ].mean(1)

        report["paired"][key] = dict(
            gain=float(delta.mean()),
            ci95=np.quantile(
                boot, [.025, .975]
            ).tolist(),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            ties=int((delta == 0).sum())
        )

    return report


def main():

    assert not OUT.exists()

    # Fail immediately if either hook cannot be
    # compiled against the exact installed source.
    observation_hook()
    recovery_hook()

    print("[PASS] Runtime hooks compiled")

    records, trees, seq, pairs, seeds = v.load()

    source = (
        ROOT / "hrwm_retry_opportunity_v1"
        / "scenes.json"
    )

    actionable = sorted({
        int(r["seed"])
        for r in v.read(source)
    })

    assert len(actionable) == 12

    cfg = v.read(v.CFG)
    proto = v.read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        | set(proto["reserved_seeds"])
    )

    pool = sorted(
        int(s) for s in seeds
        if trees[s][0, 0]["final"] == 4
        and int(s) not in actionable
    )

    rng = np.random.default_rng(SEED)

    controls = sorted(map(
        int,
        rng.choice(pool, 4, replace=False)
    ))

    selected = actionable + controls

    assert len(set(selected)) == 16
    assert set(selected) <= set(seeds)
    assert not set(selected) & forbidden

    assert all(
        scene_split(s) == "train"
        for s in selected
    )

    protected = {}

    for module in (wm, runner, v):

        p = Path(module.__file__)
        protected[str(p)] = v.sha(p)

    for name in (
        "hrwm_retry_opportunity_v1",
        "hrwm_nominal_failure_audit_v1",
        "hrwm_simple_final_placement_v1",
        "hrwm_augmented_structured_v1",
        "hrwm_boundary_belief_correction_v1",
        "hrwm_assembly_readout_v1",
        "hrwm_assembly_decision_v1"
    ):

        for p in (ROOT / name).rglob("*"):

            if p.is_file():
                protected[str(p)] = v.sha(p)

    OUT.mkdir(parents=True, exist_ok=False)

    save(OUT / "protocol.json", dict(
        actionable=actionable,
        controls=controls,
        arms=list(ARMS),
        random_seed=SEED,
        source_hashes=protected,
        script_sha256=v.sha(__file__),
        development_only=True,
        training_runs=0
    ))

    print("[ACTIONABLE SCENES]", actionable)
    print("[REGRESSION CONTROLS]", controls)
    print("[PASS] Protected scene overlap: 0")

    wm.load_components()

    rows = []

    try:

        for seed in selected:

            nominal, a = run(seed, "nominal")

            expected = trees[seed][0, 0]

            assert (
                nominal["peak"] == expected["peak"]
                and nominal["final"] == expected["final"]
            ), (
                seed,
                "Nominal regression failed",
                nominal,
                expected
            )

            assert nominal["interventions"] == 0

            print(
                "[PASS NOMINAL REGRESSION]",
                seed,
                flush=True
            )

            if nominal["recovery_calls"]:

                assert nominal["visibility_available"] > 0, (
                    seed,
                    "Visibility instrumentation failed"
                )

            alternative, b = run(
                seed, "visibility_retry"
            )

            prefix = verify_prefix(
                a, b,
                alternative["first_intervention_tick"]
            )

            print(
                "[PASS MATCHED PREFIX]",
                seed, prefix,
                flush=True
            )

            row = dict(
                seed=seed,
                cohort=(
                    "actionable"
                    if seed in actionable
                    else "control"
                ),
                nominal=nominal,
                visibility_retry=alternative,
                matched_prefix=prefix
            )

            rows.append(row)

            save(
                OUT / f"completed_{seed}.json",
                row
            )

        summary = {}

        print("\n========== TASK RESULTS ==========")

        for cohort in (
            "all", "actionable", "control"
        ):

            rr = [
                r for r in rows
                if cohort == "all"
                or r["cohort"] == cohort
            ]

            summary[cohort] = summarize(rr)

            print(
                cohort,
                json.dumps(
                    summary[cohort],
                    indent=2
                )
            )

        print("\n========== SCENE EFFECTS ==========")

        for r in rows:

            a = r["nominal"]
            b = r["visibility_retry"]

            print(json.dumps(dict(
                seed=r["seed"],
                cohort=r["cohort"],
                nominal=[a["peak"], a["final"]],
                modified=[b["peak"], b["final"]],
                opportunities=a["opportunities"],
                interventions=b["interventions"]
            )))

        summary.update(
            simulator_runs=len(rows)*2,
            training_runs=0,
            protected_scene_overlap=0,
            limitations=[
                "Retrospectively selected development cohort.",
                "Only four successful regression controls.",
                "Visibility is sampled, not continuous.",
                "Visible alternatives need not be graspable.",
                "Repeated recovery interventions permitted.",
                "Controller heuristic, not learned predictive planning.",
                "No independent generalization claim."
            ]
        )

        save(OUT / "rows.json", rows)
        save(OUT / "summary.json", summary)

        print("\n========== COMPLETE ==========")
        print("[SAVED]", OUT / "summary.json")

    finally:

        for path, expected in protected.items():

            assert v.sha(path) == expected, path

        print("[PASS] Existing artifacts unchanged")


if __name__ == "__main__":
    main()
