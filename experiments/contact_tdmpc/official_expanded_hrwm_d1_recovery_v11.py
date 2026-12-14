"""Official evaluation of the frozen expanded HRWM D1 candidate.

Original official evaluator, task, rendering, scoring, and
low-level execution remain unchanged. Only object selection
is augmented by the validated macro world model.
"""

import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import time

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from assignment.training.planning import evaluate as official

ROOT = Path("experiments/contact_tdmpc")

OUT = ROOT / "runs/official_expanded_hrwm_d1_recovery_v11"

OLD = Path(
    "experiments/official_structured_frozen/"
    "20261129T030408Z/official_method"
)

POLICY = "checkpoints/policy/df-smwm-c1-sigma04/policy.pt"
WORLD_MODEL = "checkpoints/jepa/smwm-c3/model.pt"

SAMPLE_SEEDS = (0, 2, 3)
N = 300
WORKERS = 2

TASK = dict(
    target_count=4,
    horizon=1795,
    terminate_on_ground=False,
)

CONFIG = {
    "planner": "expanded_hrwm_d1_recovery_v11"
}

FROZEN_CONFIG = {
    "planner": "structured_frozen"
}

_models = None


def read(path):

    return json.loads(Path(path).read_text())


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def save(path, obj):

    path = Path(path)

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    tmp.write_text(
        json.dumps(obj, indent=1, allow_nan=False)
    )

    os.replace(tmp, path)


def verify(hashes):

    for path, expected in hashes.items():

        assert sha(path) == expected, (
            "Protected artifact changed",
            path,
        )


def init_worker(counter, gpus):

    official.init_worker(counter, gpus)


def original_job(seed, sample_seed):

    return (
        "df",
        POLICY,
        WORLD_MODEL,
        FROZEN_CONFIG,
        seed,
        TASK,
        128,
        None,
        None,
        sample_seed,
    )



def run_research_egl(seed):

    import torch

    from . import expanded_hrwm_live_v9 as research
    from . import repair_expanded_d1_v11 as repair

    assert os.environ.get("MUJOCO_GL") == "egl"

    torch.set_num_threads(1)

    with open(os.devnull, "w") as sink:
        with contextlib.redirect_stdout(sink):

            research.live.h.wm.load_components()

            _, expanded = research.load_models()

            row = repair.run_live(
                seed,
                "d1_recovery",
                expanded,
            )

    return row


def run_worker(spec):

    global _models

    seed, sample_seed, arm = spec

    job = original_job(seed, sample_seed)

    if arm == "nominal":

        with open(os.devnull, "w") as sink:
            with contextlib.redirect_stdout(sink):

                row = official.run_episode(job)

        row["evaluation_arm"] = arm
        row["sample_seed"] = sample_seed

        return row

    assert arm == "expanded_220_d1_recovery"

    import torch

    from assignment.training.data.task import StackTaskEnv

    from . import expanded_hrwm_live_v9 as research

    live = research.live
    h = live.h
    wm = h.wm

    if _models is None:

        wm.load_components()

        _, _models = research.load_models()

        assert len(_models) == 4

        for model in _models:

            model.eval()
            model.requires_grad_(False)

    original_step = wm.StructuredOfficialAgent.step
    original_select = wm.DeploymentPolicy.select
    original_action = wm.DeploymentPolicy.action

    original_env_step = StackTaskEnv.step

    agent = None
    decisions = []

    generated = hashlib.sha256()
    executed = hashlib.sha256()

    planning_s = 0.0
    ticks = 0

    def env_step(env, a, *args, **kwargs):

        nonlocal ticks

        result = original_env_step(
            env, a, *args, **kwargs
        )

        h.feed(executed, a)
        ticks += 1

        return result

    def agent_step(a, frame, *args, **kwargs):

        nonlocal agent

        agent = a

        return original_step(
            a, frame, *args, **kwargs
        )

    def action_hook(policy, detached, t):

        a, label = original_action(
            policy, detached, t
        )

        generated.update(
            str(label).encode() + b"\0"
        )

        if a is None:

            generated.update(b"NONE")

        else:

            h.feed(generated, a)

        return a, label

    def select_hook(policy, detached):

        nonlocal planning_s

        assert isinstance(
            detached, wm.ImaginedEnv
        )

        # Identical decision budget to the
        # validated live macro planner.

        if len(decisions) >= 2:

            return original_select(
                policy, detached
            )

        assert agent is not None

        b = h.f.capture_belief(
            agent, policy, detached
        )

        if not decisions and not h.root_ok(b):

            return original_select(
                policy, detached
            )

        if (
            decisions
            and b["step"] <= decisions[-1]["step"]
        ):

            return original_select(
                policy, detached
            )

        k = len(decisions)

        candidates = h.choices(
            b,
            h.ROOT_MIN if k == 0 else h.CHILD_MIN,
        )

        if k == 1 and not 1 <= len(b["stable"]) <= 2:

            candidates = []

        record = dict(
            step=b["step"],
            observation_step=b["observation_step"],
            remaining=b["remaining"],
            stable=b["stable"],
            candidates=candidates,
            belief_sha256=live.digest(b),
            generated_prefix=generated.hexdigest(),
            executed_prefix=executed.hexdigest(),
            priority=0,
        )

        priority = 0

        if len(candidates) > 1:

            start = time.perf_counter()

            # Fixed D1: score candidate manipulation
            # outcomes using the expanded ensemble.

            depth = 1

            values, per_model = live.ensemble_scores(
                _models,
                b,
                candidates,
                depth,
                research.DEVICE,
            )

            raw_priority = int(live.p.pick(values))

            priority = raw_priority

            recovery_blocked = False

            if k == 1:

                previous_stable = set(
                    decisions[0]["stable"]
                )

                current_stable = set(
                    b["stable"]
                )

                if not previous_stable < current_stable:

                    priority = 0

                    recovery_blocked = (
                        raw_priority != 0
                    )

            record.update(
                raw_priority=raw_priority,
                recovery_blocked=recovery_blocked,
            )

            planning_s += (
                time.perf_counter() - start
            )

            record.update(
                depth=depth,
                values=values.tolist(),
                per_model_values=per_model.tolist(),
                priority=priority,
            )

        if priority:

            target = candidates[priority]

            order = list(b["order"])
            cursor = int(b["cursor"])

            old = policy.order

            new = (
                order[:cursor]
                + [target]
                + [
                    i for i in order[cursor:]
                    if i != target
                ]
            )

            policy.order = (
                np.asarray(new, dtype=old.dtype)
                if isinstance(old, np.ndarray)
                else tuple(new)
                if isinstance(old, tuple)
                else new
            )

        decisions.append(record)

        result = original_select(
            policy, detached
        )

        record["controller_stop"] = bool(
            policy.done
        )

        if not policy.done:

            record["target"] = int(
                h.f.goal_descriptor(
                    policy, detached
                )["object"]
            )

            if candidates:

                assert (
                    record["target"]
                    == candidates[priority]
                ), record

        else:

            assert not priority, record

        return result

    # Worker-local instrumentation, restored after
    # every episode. No original source is modified.

    wm.StructuredOfficialAgent.step = agent_step
    wm.DeploymentPolicy.select = select_hook
    wm.DeploymentPolicy.action = action_hook

    StackTaskEnv.step = env_step

    try:

        with open(os.devnull, "w") as sink:

            with contextlib.redirect_stdout(sink):

                with torch.inference_mode():

                    row = official.run_episode(job)

    finally:

        wm.StructuredOfficialAgent.step = original_step
        wm.DeploymentPolicy.select = original_select
        wm.DeploymentPolicy.action = original_action

        StackTaskEnv.step = original_env_step

    assert ticks == row["steps"], (
        ticks, row["steps"]
    )

    assert len(decisions) <= 2

    row.update(
        evaluation_arm=arm,
        sample_seed=sample_seed,
        decisions=decisions,
        interventions=sum(
            d["priority"] != 0
            for d in decisions
        ),
        planning_s=planning_s,
        action_sha256=executed.hexdigest(),
    )

    return row


def summarize(rows):

    result = official.summarize(rows, 4)

    result.update(
        mean_max_placed=float(np.mean([
            r["max_placed"] for r in rows
        ])),
        mean_final_count=float(np.mean([
            r["final_count"] for r in rows
        ])),
        mean_agent_s=float(np.mean([
            r["agent_s"] for r in rows
        ])),
        four_final_rate=float(np.mean([
            r["final_count"] == 4 for r in rows
        ])),
    )

    if "interventions" in rows[0]:

        result.update(
            intervention_rate=float(np.mean([
                r["interventions"] > 0
                for r in rows
            ])),
            mean_interventions=float(np.mean([
                r["interventions"]
                for r in rows
            ])),
            mean_planning_s=float(np.mean([
                r["planning_s"]
                for r in rows
            ])),
        )

    return result


def paired(candidate, baseline):

    # Resample physical scenes, not the 900
    # sampler-seed repetitions independently.

    keys = ("max_placed", "final_count", "success")

    result = {}

    for key in keys:

        differences = []

        for seed in sorted(candidate[0]):

            d = np.mean([
                float(candidate[s][seed][key])
                - float(baseline[s][seed][key])
                for s in SAMPLE_SEEDS
            ])

            differences.append(d)

        d = np.asarray(differences)

        rng = np.random.default_rng(20261213)

        boot = rng.choice(
            d,
            size=(10000, len(d)),
            replace=True,
        ).mean(axis=1)

        result[key] = dict(
            gain=float(d.mean()),
            ci95=np.quantile(
                boot, [.025, .975]
            ).tolist(),
            higher=int((d > 0).sum()),
            lower=int((d < 0).sum()),
            equal=int((d == 0).sum()),
            independent_scenes=len(d),
        )

    return result


def main():

    from assignment.training.data.signals import scene_split

    from . import expanded_hrwm_live_v9 as research

    seeds = []
    seed = 100000

    while len(seeds) < N:

        if scene_split(seed) == "val":

            seeds.append(seed)

        seed += 1

    assert len(seeds) == len(set(seeds)) == N

    old_reports = {}
    baseline = {}

    for sample in SAMPLE_SEEDS:

        suffix = (
            "" if sample == 0
            else f".sample{sample}"
        )

        matches = list(
            OLD.glob(
                "*seed100000-n300-h1795"
                + suffix + ".json"
            )
        )

        assert len(matches) == 1, matches

        path = matches[0]
        report = read(path)

        assert report["task"] == TASK
        assert report["sample_seed"] == sample
        assert report["config"] == FROZEN_CONFIG
        assert report["split"] == "val"

        assert [
            r["scene_seed"]
            for r in report["episodes"]
        ] == seeds

        old_reports[sample] = path

        baseline[sample] = {
            r["scene_seed"]: r
            for r in report["episodes"]
        }

    original_rows = [
        baseline[s][seed]
        for s in SAMPLE_SEEDS
        for seed in seeds
    ]

    original_summary = summarize(original_rows)

    assert np.isclose(
        original_summary["mean_max_placed"], 2.82
    )

    assert np.isclose(
        original_summary["mean_final_count"], 2.17
    )

    print(
        "[PASS] Exact official scene ordering",
        flush=True,
    )

    print(
        "[ORIGINAL 900]",
        json.dumps(original_summary),
        flush=True,
    )

    lp = read(
        research.OUT / "protocol.json"
    )

    ls = read(
        research.OUT / "summary.json"
    )

    assert ls["complete"]
    assert ls["independent_live"]
    assert lp["primary_candidate"] == "expanded_220_d1"

    assert np.isclose(
        ls["summaries"]["expanded_220_d1"]["peak"],
        3.125,
    )

    tp = read(
        research.v9.RESULT / "protocol.json"
    )

    for arm, train in tp["arms"].items():

        assert not set(seeds) & set(train), arm

    assert not set(seeds) & set(
        tp["validation_scenes"]
    )

    assert not set(seeds) & set(
        lp["seeds"]
    )

    hashes = dict(lp["source_hashes"])

    for path in [
        Path("experiments/contact_tdmpc/official_expanded_hrwm_d1_v9.py"),
        Path(__file__),
        Path(official.__file__),
        Path(POLICY),
        Path(WORLD_MODEL),
        research.OUT / "protocol.json",
        research.OUT / "summary.json",
        research.OUT / "smoke_expanded_220_d1.json",
        *old_reports.values(),
        *research.v9.RESULT.glob("fold*.pt"),
    ]:

        hashes[str(path)] = sha(path)

    repair_dir = Path(
        "experiments/contact_tdmpc/runs/"
        "repair_expanded_d1_v11"
    )

    d1_dir = Path(
        "experiments/contact_tdmpc/runs/"
        "official_expanded_hrwm_d1_v9_final"
    )

    repair_selection = read(
        repair_dir / "selection.json"
    )

    repair_summary = read(
        repair_dir / "live_summary.json"
    )

    assert repair_selection["accepted"]
    assert repair_selection["candidate"] == "d1_recovery"

    assert repair_summary["complete"]
    assert repair_summary["scenes"] == 24
    assert repair_summary["candidate"] == "d1_recovery"

    assert np.isclose(
        repair_summary["summaries"]["d1_recovery"]["peak"],
        3.0,
    )

    assert np.isclose(
        repair_summary["summaries"]["d1_recovery"]["final"],
        2.75,
    )

    assert not set(seeds) & set(
        repair_selection["fresh_seeds"]
    )

    repair_protocol = read(
        repair_dir / "protocol.json"
    )

    verify(repair_protocol["source_hashes"])

    old_d1_summary = read(
        d1_dir / "summary.json"
    )

    assert old_d1_summary["complete"]

    assert np.isclose(
        old_d1_summary["candidate"]["mean_max_placed"],
        2.76,
    )

    for path in (
        Path(
            "experiments/contact_tdmpc/"
            "official_expanded_hrwm_d1_v9_final.py"
        ),
        Path(
            "experiments/contact_tdmpc/"
            "repair_expanded_d1_v11.py"
        ),
        repair_dir / "protocol.json",
        repair_dir / "archive_results.json",
        repair_dir / "selection.json",
        repair_dir / "live_summary.json",
        repair_dir / "live/79310_expanded_d1.json",
        repair_dir / "live/79310_d1_recovery.json",
        repair_dir / "live/63240_d1_recovery.json",
        d1_dir / "protocol.json",
        d1_dir / "summary.json",
    ):

        hashes[str(path)] = sha(path)

    d1_reference = {}

    for sample in SAMPLE_SEEDS:

        d1_reference[sample] = {}

        for seed in seeds:

            path = (
                d1_dir / "episodes"
                / f"{sample}_{seed}.json"
            )

            row = read(path)

            assert row["scene_seed"] == seed
            assert row["sample_seed"] == sample

            assert (
                row["evaluation_arm"]
                == "expanded_220_d1"
            )

            hashes[str(path)] = sha(path)

            d1_reference[sample][seed] = row

    verify(hashes)

    print(
        "[PASS] All 900 original D1 episodes protected",
        flush=True,
    )

    protocol = dict(
        seeds=seeds,
        sample_seeds=list(SAMPLE_SEEDS),
        candidate="expanded_220_d1_recovery",
        repair="strict_stable_set_growth_at_child",
        adaptive_benchmark=True,
        config=CONFIG,
        task=TASK,
        split="val",
        resolution=128,
        workers=WORKERS,
        gpus=[0],
        official_evaluator=str(official.__file__),
        policy=POLICY,
        world_model=WORLD_MODEL,
        training=False,
        official_evaluation=True,
        source_hashes=hashes,
    )

    OUT.mkdir(parents=True, exist_ok=True)

    pp = OUT / "protocol.json"

    if pp.exists():

        assert read(pp) == protocol

        print("[PASS] Resume protocol verified")

    else:

        assert not any(OUT.iterdir())

        save(pp, protocol)

    episodes = OUT / "episodes"
    episodes.mkdir(exist_ok=True)

    ctx = mp.get_context("spawn")

    try:

        with ProcessPoolExecutor(
            WORKERS,
            mp_context=ctx,
            initializer=init_worker,
            initargs=(ctx.Value("i", 0), [0]),
        ) as pool:

            smoke_path = OUT / "smoke_passed.json"

            if not smoke_path.exists():

                print(
                    "\n========== OFFICIAL PREFLIGHT ==========",
                    flush=True,
                )

                # The research renderer and EGL have
                # different trajectories. Compare the
                # independent implementations under EGL.

                excluded = set(seeds) | set(lp["seeds"])

                # 7760: established EGL regression.
                # 79310: independently observed recovery gain.
                # 63240: useful intervention retained.

                candidates = [7760, 79310, 63240]

                assert not set(candidates) & excluded

                assert {79310, 63240} <= set(
                    repair_selection["fresh_seeds"]
                )

                print(
                    "[PREFLIGHT DEVELOPMENT SCENES]",
                    candidates,
                    flush=True,
                )

                positive_intervention = False
                checked = []

                for dev_seed in candidates:

                    assert dev_seed not in seeds
                    assert dev_seed not in lp["seeds"]

                    reference = pool.submit(
                        run_research_egl,
                        dev_seed,
                    ).result()

                    row = pool.submit(
                        run_worker,
                        (
                            dev_seed,
                            0,
                            "expanded_220_d1_recovery",
                        ),
                    ).result()

                    save(
                        OUT / f"smoke_reference_egl_{dev_seed}.json",
                        reference,
                    )

                    save(
                        OUT / f"smoke_candidate_egl_{dev_seed}.json",
                        row,
                    )

                    assert (
                        row["max_placed"]
                        == reference["peak"]
                    ), ("Peak mismatch", dev_seed)

                    assert (
                        row["final_count"]
                        == reference["final"]
                    ), ("Final mismatch", dev_seed)

                    assert (
                        row["action_sha256"]
                        == reference["action_sha256"]
                    ), ("Action replay mismatch", dev_seed)

                    assert (
                        row["interventions"]
                        == reference["interventions"]
                    ), ("Intervention mismatch", dev_seed)

                    # Previously independently verified
                    # EGL trajectory from the diagnostic.
                    if dev_seed == 7760:

                        assert row["max_placed"] == 1
                        assert row["final_count"] == 1

                        assert row["action_sha256"] == (
                            "c125d7132a7562665b855d4776eafcc239"
                            "587f309f9e979af698fdf5f9c213bb"
                        )

                    # Compare the actual repair decisions,
                    # not only aggregate episode scores.

                    official_calls = [
                        d for d in row["decisions"]
                        if "raw_priority" in d
                    ]

                    reference_calls = reference[
                        "repair_calls"
                    ]

                    assert len(official_calls) == len(
                        reference_calls
                    )

                    for a, b in zip(
                        official_calls, reference_calls
                    ):

                        assert a["step"] == b["step"]
                        assert a["stable"] == b["stable"]

                        assert (
                            a["raw_priority"]
                            == b["raw_priority"]
                        )

                        assert (
                            a["priority"]
                            == b["repaired_priority"]
                        )

                        np.testing.assert_allclose(
                            a["values"],
                            b["values"],
                            atol=1e-6,
                            rtol=1e-6,
                        )

                    if dev_seed in (79310, 63240):

                        saved = read(
                            repair_dir / "live"
                            / f"{dev_seed}_d1_recovery.json"
                        )

                        for key in (
                            "peak",
                            "final",
                            "interventions",
                            "action_sha256",
                        ):

                            assert (
                                reference[key] == saved[key]
                            ), (dev_seed, key)

                    if dev_seed == 79310:

                        old_scene = read(
                            repair_dir / "live"
                            / "79310_expanded_d1.json"
                        )

                        assert old_scene["peak"] == 2
                        assert old_scene["final"] == 2
                        assert old_scene["interventions"] == 2

                        assert row["max_placed"] == 3
                        assert row["final_count"] == 3
                        assert row["interventions"] == 1

                        assert sum(
                            d.get("recovery_blocked", False)
                            for d in row["decisions"]
                        ) == 1

                        print(
                            "[PASS] Recovery-specific regression:",
                            "79310 improved from 2/2 to 3/3",
                            flush=True,
                        )

                    checked.append(dev_seed)

                    print(
                        "[PASS EXACT EGL REPLAY]",
                        dev_seed,
                        "peak", row["max_placed"],
                        "final", row["final_count"],
                        "interventions", row["interventions"],
                        flush=True,
                    )

                    if row["interventions"] > 0:

                        positive_intervention = True

                    # Check all three preflight scenes.
                    # Do not stop before testing recovery.

                    pass

                assert positive_intervention, (
                    "No intervening development trajectory "
                    "verified under EGL"
                )

                print(
                    "[PASS] Active planning verified under EGL",
                    checked,
                    flush=True,
                )

                regression_keys = (
                    "max_placed",
                    "final_count",
                    "success",
                    "steps",
                    "stage_steps",
                    "first_placement_step",
                    "ground_falls",
                    "grasp_steps",
                    "lifted_steps",
                )

                futures = {
                    pool.submit(
                        run_worker,
                        (seed, 0, "nominal"),
                    ): seed
                    for seed in seeds[:2]
                }

                for future in as_completed(futures):

                    seed = futures[future]
                    row = future.result()

                    save(
                        OUT / f"smoke_nominal_{seed}.json",
                        row,
                    )

                    reference = baseline[0][seed]

                    for key in regression_keys:

                        assert (
                            row[key] == reference[key]
                        ), (
                            "Official baseline regression",
                            seed,
                            key,
                            row[key],
                            reference[key],
                        )

                    print(
                        "[PASS] Official baseline regression",
                        seed,
                        row["max_placed"],
                        row["final_count"],
                        flush=True,
                    )

                save(
                    smoke_path,
                    {"passed": True},
                )

            else:

                assert read(smoke_path)["passed"]

                print("[PASS] Existing exact replay checks")

            print(
                "\n========== OFFICIAL 900 EPISODES ==========",
                flush=True,
            )

            candidate = {}

            for sample in SAMPLE_SEEDS:

                batch_start = time.time()

                rows = {}

                for seed in seeds:

                    path = (
                        episodes / f"{sample}_{seed}.json"
                    )

                    if path.exists():

                        row = read(path)

                        assert row["scene_seed"] == seed
                        assert row["sample_seed"] == sample

                        assert (
                            row["evaluation_arm"]
                            == "expanded_220_d1_recovery"
                        )

                        rows[seed] = row

                resumed = len(rows)

                print(
                    "[SAMPLE SEED]", sample,
                    "[RESUMED]", resumed,
                    flush=True,
                )

                jobs = {
                    pool.submit(
                        run_worker,
                        (seed, sample, "expanded_220_d1_recovery"),
                    ): seed
                    for seed in seeds
                    if seed not in rows
                }

                for future in as_completed(jobs):

                    seed = jobs[future]
                    row = future.result()

                    assert row["scene_seed"] == seed

                    save(
                        episodes / f"{sample}_{seed}.json",
                        row,
                    )

                    rows[seed] = row

                    if len(rows) % 10 == 0:

                        active = [
                            r for batch in candidate.values()
                            for r in batch.values()
                        ] + list(rows.values())

                        completed = len(active)

                        s = summarize(active)

                        reference_rows = [
                            baseline[r["sample_seed"]][
                                r["scene_seed"]
                            ]
                            for r in active
                        ]

                        ref = summarize(reference_rows)

                        progress = dict(
                            completed=completed,
                            total=900,
                            sample_seed=sample,
                            sample_completed=len(rows),
                            candidate_peak=s["mean_max_placed"],
                            candidate_final=s["mean_final_count"],
                            matched_baseline_peak=ref[
                                "mean_max_placed"
                            ],
                            matched_baseline_final=ref[
                                "mean_final_count"
                            ],
                            peak_gain=(
                                s["mean_max_placed"]
                                - ref["mean_max_placed"]
                            ),
                            final_gain=(
                                s["mean_final_count"]
                                - ref["mean_final_count"]
                            ),
                            intervention_rate=s[
                                "intervention_rate"
                            ],
                        )

                        save(
                            OUT / "progress.json",
                            progress,
                        )

                        print(
                            "[PROGRESS]",
                            json.dumps(progress),
                            flush=True,
                        )

                assert len(rows) == N

                candidate[sample] = rows

                ordered = [
                    rows[seed] for seed in seeds
                ]

                summary = summarize(ordered)

                report = dict(
                    code=official.code_version(),
                    kind="df",
                    policy=POLICY,
                    world_model=WORLD_MODEL,
                    config=CONFIG,
                    split="val",
                    goals=None,
                    sample_seed=sample,
                    seeds=[seeds[0], seeds[-1]],
                    task=TASK,
                    summary=summary,
                    wall_s=round(
                        time.time() - batch_start, 1
                    ),
                    resumed_episodes=resumed,
                    episodes=ordered,
                )

                suffix = (
                    "" if sample == 0
                    else f".sample{sample}"
                )

                name = (
                    "df-smwm-c1-sigma04.policy.df."
                    "plannerexpanded_hrwm_d1_recovery_v11."
                    "val-t4.wm-smwm-c3-model."
                    "seed100000-n300-h1795"
                    + suffix + ".json"
                )

                save(OUT / name, report)

                print(
                    "[SAMPLE COMPLETE]",
                    sample,
                    json.dumps(summary),
                    flush=True,
                )

            all_rows = [
                candidate[s][seed]
                for s in SAMPLE_SEEDS
                for seed in seeds
            ]

            assert len(all_rows) == 900

            summary = summarize(all_rows)

            report = dict(
                complete=True,
                episodes=900,
                independent_scenes=300,
                sample_seeds=list(SAMPLE_SEEDS),
                candidate=summary,
                frozen_2_82=original_summary,
                paired_comparison=paired(
                    candidate, baseline
                ),
                paired_vs_expanded_d1=paired(
                    candidate, d1_reference
                ),
                recovery_blocks=sum(
                    int(d.get("recovery_blocked", False))
                    for row in all_rows
                    for d in row["decisions"]
                ),
                recovery_affected_episodes=sum(
                    any(
                        d.get("recovery_blocked", False)
                        for d in row["decisions"]
                    )
                    for row in all_rows
                ),
                adaptive_benchmark=True,
                training=False,
                official_evaluation=True,
            )

            save(
                OUT / "summary.json",
                report,
            )

            print(
                "\n========== FINAL OFFICIAL COMPARISON ==========",
                flush=True,
            )

            print(json.dumps(report, indent=2))

            print("[PASS] All 900 episodes complete")

    finally:

        verify(hashes)

        print("[PASS] Inherited artifacts unchanged")
        print("[PASS] Training checkpoints unchanged")
        print("[PASS] Archived official results unchanged")


if __name__ == "__main__":

    main()
