import ast
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]

TRANSFER = ROOT / (
    "expert_geometry_transfer_v1/"
    "20261128T151828Z"
)

AUDIT = ROOT / (
    "lift_decision_audit_v1/"
    "20261128T162544Z"
)

REGRESSION_SCENE = 980126
EARLY_TICKS = 20
RISE_THRESHOLD_M = .020
SEED = 2075


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def load(path):
    return json.loads(Path(path).read_text())


decision_summary = load(
    AUDIT / "decision_summary.json"
)

reference_guard = decision_summary[
    "early_lift"
]["baseline"]["fixed_guard"]

assert reference_guard["flagged"] == 33
assert reference_guard["successful_attempts_flagged"] == 0

print("[PASS] Archived early-lift evidence recovered")

# =====================================================
# 1. Recover frozen controller infrastructure
# =====================================================

source = TRANSFER / "run.py"

tree = ast.parse(source.read_text())

main = [
    i for i, node in enumerate(tree.body)
    if isinstance(node, ast.Try)
    and "online_episode(" in ast.unparse(node)
    and "replays.append(row)" in ast.unparse(node)
    and "artifact, report = fit(" in ast.unparse(node)
]

assert len(main) == 1, main

F = {
    "__file__": str(OUT / "run.py"),
    "__name__": "__main__",
}

exec(
    compile(
        ast.Module(
            body=tree.body[:main[0]],
            type_ignores=[],
        ),
        str(source),
        "exec",
    ),
    F,
)

L = F["L"]
E = F["E"]

Agent = F["Agent"]
FrozenAgent = F["FrozenAgent"]
Policy = F["Policy"]

N = F["N"]
S = F["S"]
P = F["P"]
EV = F["EV"]

runtime = F["runtime"]
active = F["active"]

baseline = {
    int(k): v
    for k, v in F["baseline"].items()
}

DEV = tuple(map(
    int,
    load(
        TRANSFER / "transfer_protocol.json"
    )["online_development_scenes"],
))

assert len(DEV) == 30
assert set(DEV) == set(baseline)

assert abs(
    np.mean([
        baseline[s]["height_cm"]
        for s in DEV
    ]) - 15.478710395808395
) < 1e-8

protected = F["protected"]

for filename in (
    "decision_summary.json",
    "decision_samples.json",
    "expert_decision_samples.json",
):
    path = AUDIT / filename
    protected[path] = F["sha"](path)

for scene in DEV:

    folder = Path(
        baseline[scene]["directory"]
    )

    for filename in (
        "executed_actions.npy",
        "controller_events.json",
        "evaluation_trace.json",
        "result.json",
    ):
        path = folder / filename
        protected[path] = F["sha"](path)

print("[PASS] Exact 15.48 cm baseline recovered")
print("[PROTECTED ARTIFACTS]", len(protected))

save(OUT / "protocol.json", {
    "scenes": list(DEV),
    "early_lift_check_ticks": EARLY_TICKS,
    "rise_threshold_m": RISE_THRESHOLD_M,
    "grasp_parameters_changed": False,
    "recovery_policy_changed": False,
    "world_model_frozen": True,
    "temporal_verifier_frozen": True,
    "learned_grasp_enabled": False,
    "privileged_policy_inputs": False,
    "development_only": True,
})

# =====================================================
# 2. Keep original controller methods
# =====================================================

base_step = FrozenAgent.step
base_select = Policy.select
base_action = Policy.action
base_transition = Policy.transition

guard = {
    "enabled": False,
    "attempt": None,
    "events": [],
}


def step_hook(self, frame):

    previous_replay = runtime.get(
        "replay", False
    )

    runtime.update({
        "mode": "baseline",
        "replay": True,
        "expected_step": int(self.t),
        "captured": None,
    })

    try:
        return base_step(self, frame)

    finally:
        runtime["replay"] = previous_replay


def capture_and_verify(self):

    if not runtime.get("replay", False):
        return F["make_dispatch"](self)

    # Feature capture uses the existing replay API.
    # This detached environment is NOT executed.
    F["make_dispatch"](self)

    captured = runtime.get("captured")

    # Build the environment that is actually used
    # by the controller with verification enabled.
    runtime["replay"] = False

    try:
        return F["make_dispatch"](self)

    finally:
        runtime["replay"] = True
        runtime["captured"] = captured


def select_hook(self, env):

    base_select(self, env)

    guard["attempt"] = None

    if self.done:
        return

    feat = runtime.get("captured")

    if feat is None:
        return

    i = int(self.index)

    xyz = np.asarray(
        feat["xyz"], dtype=float
    )

    assert xyz.shape == (4, 3)
    assert np.isfinite(xyz).all()

    guard["attempt"] = {
        "object": i,
        "selection_step": int(env.elapsed_steps),
        "initial_observation_step":
            int(runtime["expected_step"]),
        "initial_z": float(xyz[i, 2]),
        "lift_step": None,
        "checked": False,
    }


def transition_hook(self, env, phase, **extra):

    result = base_transition(
        self, env, phase, **extra
    )

    attempt = guard.get("attempt")

    if (
        phase == "lift"
        and self.phase == "lift"
        and attempt is not None
        and int(self.index) == attempt["object"]
    ):

        attempt["lift_step"] = int(
            env.elapsed_steps
        )

        attempt["checked"] = False

    return result


# =====================================================
# 3. Early failure detection
#
# Evaluate only at a real observation boundary.
# No detached substep extrapolation is used.
# =====================================================

def action_hook(self, env, t):

    attempt = guard.get("attempt")
    feat = runtime.get("captured")

    if (
        not self.done
        and self.phase == "lift"
        and attempt is not None
        and attempt["lift_step"] is not None
        and not attempt["checked"]
        and feat is not None
        and int(self.index) == attempt["object"]
        and int(t) == int(runtime["expected_step"])
    ):

        lift_step = attempt["lift_step"]

        # Same rounded observation checkpoint
        # used by the archived decision audit.
        decision_step = 5 * (
            (lift_step + EARLY_TICKS + 4) // 5
        )

        if int(t) >= decision_step:

            attempt["checked"] = True

            i = int(self.index)

            xyz = np.asarray(
                feat["xyz"], dtype=float
            )

            assert xyz.shape == (4, 3)

            rise = float(
                xyz[i, 2] - attempt["initial_z"]
            )

            assert np.isfinite(rise)

            flag = rise < RISE_THRESHOLD_M

            event = {
                "object": i,
                "selection_step":
                    attempt["selection_step"],
                "lift_step": lift_step,
                "decision_step": int(t),
                "estimated_rise_mm": 1000 * rise,
                "would_flag": bool(flag),
                "intervened": bool(
                    flag and guard["enabled"]
                ),
            }

            guard["events"].append(event)

            if event["intervened"]:

                print(
                    "[EARLY FAILED LIFT]",
                    json.dumps(event),
                    flush=True,
                )

                # Reuse the controller's existing
                # retreat / failed-grasp behavior.
                # No new recovery policy.
                self.transition(
                    env,
                    "failed_grasp",
                    reason="early_visual_lift_failure",
                )

    return base_action(self, env, t)


# =====================================================
# 4. Install isolated hooks
# =====================================================

install = L["install"]
saved_methods = L["saved_methods"]

saved_transition = S["transition"]
saved_agent = N["ObservationOnlyStackingAgent"]
saved_output = N["OUT"]
saved_publish = EV["_publish_membership"]

results = []

try:

    for cls, original in E["stream_classes"].items():

        install(
            cls,
            "advance",
            E["make_capture"](original),
        )

    install(
        Agent,
        "observe_geometry",
        E["protected_observe"],
    )

    install(
        Policy,
        "recover",
        E["protected_recover"],
    )

    install(
        FrozenAgent,
        "initialize_after_homing",
        L["initialize_hook"],
    )

    install(
        Agent,
        "estimated_score",
        F["score_dispatch"],
    )

    install(
        Agent,
        "make_environment",
        capture_and_verify,
    )

    install(
        FrozenAgent,
        "step",
        step_hook,
    )

    install(Policy, "select", select_hook)
    install(Policy, "transition", transition_hook)
    install(Policy, "action", action_hook)

    EV["_publish_membership"] = L["publish"]

    L["reference"] = {}

    print("[PASS] Early-lift guard installed")

    # =================================================
    # 5. Exact baseline regression with shadow guard
    # =================================================

    guard.update({
        "enabled": False,
        "attempt": None,
        "events": [],
    })

    regression = F["online_episode"](
        REGRESSION_SCENE,
        "baseline",
    )

    assert int(active.get("queries", 0)) == 328

    assert guard["events"], (
        "No shadow guard checkpoints captured"
    )

    assert not any(
        e["intervened"] for e in guard["events"]
    )

    # Compare synchronized checkpoints against
    # the previous offline decision audit.
    archived_decisions = [
        r for r in load(
            AUDIT / "decision_samples.json"
        )
        if r["method"] == "baseline"
        and int(r["scene"]) == REGRESSION_SCENE
        and r["decision"] == "early_lift"
    ]

    archived_by_key = {
        (
            int(r["object"]),
            int(r["attempt_start"]),
            int(r["decision_step"]),
        ): r
        for r in archived_decisions
    }

    matched = 0

    for event in guard["events"]:

        key = (
            event["object"],
            event["selection_step"],
            event["decision_step"],
        )

        if key not in archived_by_key:
            continue

        old = archived_by_key[key]

        assert abs(
            event["estimated_rise_mm"]
            - old["estimated_rise_mm"]
        ) < .01, (
            "Online/offline feature mismatch",
            event,
            old,
        )

        assert (
            event["would_flag"]
            == old["would_flag_failed_lift"]
        )

        matched += 1

    assert matched > 0

    assert matched == len(archived_decisions), (
        "Not all archived checkpoints reproduced",
        matched,
        len(archived_decisions),
    )

    save(
        OUT / "shadow_regression_events.json",
        guard["events"],
    )

    print(
        "[PASS] Exact baseline replay",
        REGRESSION_SCENE,
    )

    print(
        "[PASS] Online/offline checkpoint agreement",
        matched,
    )

    print(
        "[PASS] Verifier active during regression",
        active["queries"],
    )

    # =================================================
    # 6. Matched physical evaluation
    # =================================================


    # ================================================
    # Frozen generalization benchmark
    # ================================================

    import os
    import re

    used = set(map(int, DEV))

    protocol = load(
        TRANSFER / "transfer_protocol.json"
    )

    for key in (
        "train_scenes",
        "validation_scenes",
        "online_development_scenes",
    ):
        used.update(map(int, protocol[key]))

    # Exclude previously recorded scene populations.
    experiment_root = ROOT.parents[2]

    for directory, dirs, files in os.walk(
        experiment_root
    ):

        dirs[:] = [
            d for d in dirs
            if d not in {
                "__pycache__", ".git", ".venv"
            }
        ]

        for d in dirs:
            if d.isdigit():
                used.add(int(d))

        for name in files:

            if not name.endswith(".json"):
                continue

            if not any(
                x in name.lower()
                for x in (
                    "protocol", "manifest",
                    "split", "scenes"
                )
            ):
                continue

            path = Path(directory) / name

            if path.stat().st_size > 10_000_000:
                continue

            txt = path.read_text(
                errors="replace"
            )

            used.update(
                int(x) for x in re.findall(
                    r"(?<!\d)9\d{5}(?!\d)",
                    txt,
                )
            )

    rng = np.random.default_rng(2081)

    pool = np.asarray([
        s for s in range(900000, 1000000)
        if s not in used
    ])

    assert len(pool) >= 30

    FRESH = tuple(map(
        int,
        rng.choice(
            pool, size=30, replace=False
        )
    ))

    assert len(set(FRESH)) == 30
    assert not set(FRESH).intersection(used)

    VARIANTS = (
        ("nominal", "nominal", False),
        ("verifier", "temporal", False),
        ("verifier_guard", "temporal", True),
    )

    save(
        OUT / "fresh_protocol.json",
        {
            "seed": 2081,
            "scenes": list(FRESH),
            "variants": [
                {
                    "name": name,
                    "mode": mode,
                    "guard": enabled,
                }
                for name, mode, enabled
                in VARIANTS
            ],
            "development_scenes_excluded":
                list(DEV),
            "world_model_frozen": True,
            "verifier_frozen": True,
            "guard_threshold_m": .020,
            "guard_delay_ticks": 20,
            "new_training_runs": 0,
            "official_score":
                "final_stable_height_m",
        },
    )

    print("[FROZEN NEW SCENES]", FRESH)
    print("[KNOWN SCENE IDS EXCLUDED]", len(used))
    print("[NEW EPISODES]", len(FRESH)*3)

    # =========================================================
    # FROZEN DYNAMICS ABLATION
    # =========================================================

    import sys
    from collections import Counter

    ARCHIVE = (
        ROOT / "frozen_generalization_benchmark_v1"
        / "20261128T165457Z"
    )

    TEST_SCENES = (
        953108, 961188, 924007, 988597, 927153,
        960594, 956421, 961830, 981191, 906655,
        933609, 956621, 956030, 901238, 907587,
        998102, 978194, 993053, 901764, 939819,
        964925, 978467, 936935, 908818, 953853,
        935376, 938116, 952653, 935139, 958255,
    )

    assert len(TEST_SCENES) == 30
    assert len(set(TEST_SCENES)) == 30

    TIE_CM = .01

    def write_json(path, obj):
        Path(path).write_text(
            json.dumps(obj, indent=2)
        )

    # Recover full-precision archived results without
    # running the successful controller again.

    archived = {}

    log_path = ARCHIVE / "run.log"

    assert log_path.is_file(), log_path

    for line in log_path.read_text().splitlines():

        if "[FRESH RESULT] " not in line:
            continue

        row = json.loads(
            line.split("[FRESH RESULT] ", 1)[1]
        )

        if row.get("variant") != "verifier_guard":
            continue

        scene = int(row["scene"])

        if scene not in TEST_SCENES:
            continue

        assert scene not in archived

        assert row["observation_only"]
        assert row["guard_enabled"]
        assert row["park_reached"]
        assert row["queries"] == 328
        assert row["control_steps"] == 1800

        assert not row.get(
            "privileged_policy_inputs", False
        )

        archived[scene] = row

    assert set(archived) == set(TEST_SCENES)

    archive_mean = np.mean([
        archived[s]["height_cm"]
        for s in TEST_SCENES
    ])

    assert abs(
        archive_mean - 16.295496769720128
    ) < 1e-6

    print("[PASS] All 30 frozen references recovered")
    print("[ARCHIVED BEST CM]", archive_mean)
    print("[ARCHIVED EPISODES REUSED]", 30)
    print("[MATCHED ABLATION SCENES]", TEST_SCENES)

    # Recover the exact counted-transition namespace
    # used by the existing evaluator.

    episode_ns = L["episode"].__globals__

    P_live = episode_ns.get(
        "P", globals().get("P")
    )

    assert isinstance(P_live, dict)
    assert "counted_transition" in P_live

    counter_fn = P_live["counted_transition"]

    counter_ns = counter_fn.__globals__

    assert "original_transition" in counter_ns

    original_dispatch = counter_ns[
        "original_transition"
    ]

    assert callable(original_dispatch)

    print("[PASS] Exact prediction dispatcher recovered")

    ablation = {
        "variant": None,
        "requests": Counter(),
        "model_calls": Counter(),
        "sensitivity": None,
    }

    # This function replaces only the transition dispatched
    # by the live filter. The normal wrapper, history,
    # measurement association and fusion remain intact.

    def ablated_dispatch(name, *args, **kwargs):

        name = str(name)

        ablation["requests"][name] += 1

        # Keep the original first-transition backbone
        # regression exactly as it was.

        if name == "frozen_v1":

            ablation["model_calls"][
                "backbone_regression"
            ] += 1

            return original_dispatch(
                name, *args, **kwargs
            )

        assert name == "temporal_action_blind_2031", (
            "Unexpected dynamics request",
            name,
        )

        assert len(args) == 8
        assert not kwargs

        x, p, v, size, q, block, delta, history = args

        assert x.shape == (1, 4, 3)
        assert p.shape[:2] == (1, 4)
        assert block.shape == (1, 5, 25)
        assert history.shape[-2:] == (4, 164)

        variant = ablation["variant"]

        if variant == "backbone_only":

            ablation["model_calls"][
                "contact_conditioned_backbone"
            ] += 1

            nx, np_ = original_dispatch(
                "frozen_v1", *args
            )

        elif variant == "measurement_persistence":

            # No learned prediction of object motion
            # or changes in contact probabilities.

            nx = x.copy()
            np_ = p.copy()

            ablation["model_calls"][
                "persistence_prior"
            ] += 1

        elif variant == "no_action":

            # Retrieve the exact original live prediction
            # function from the existing temporal wrapper.
            #
            # Access only model inputs / command targets.
            # Never access the physical simulator.

            frame = sys._getframe(1)

            while (
                frame is not None
                and frame.f_code.co_name
                    != "corrected_predict"
            ):
                frame = frame.f_back

            assert frame is not None, (
                "Live prediction context unavailable"
            )

            local = frame.f_locals

            live_predict = local["original_predict"]

            assert callable(live_predict)

            # This is the same checkpoint already present
            # in the frozen visual contact model catalog.

            args_single = (
                x[0], p[0], v[0], size[0], q[0]
            )

            zero_block = np.zeros_like(block[0])

            # Explicitly remove the current action block
            # and commanded displacement from prediction.
            # Previous belief and current command state
            # remain available to the model.

            stationary_q = q[0].copy()

            nx_single, p_single = live_predict(
                "contact_no_action",
                *args_single,
                zero_block,
                stationary_q,
            )

            ablation["model_calls"][
                "contact_no_action"
            ] += 1

            # Once per episode, measure whether the
            # checkpoint itself is invariant to actions.
            # Diagnostic output never affects the policy.

            if ablation["sensitivity"] is None:

                actual_q_next = np.asarray(
                    local["q_next"]
                ).copy()

                ax, ap = live_predict(
                    "contact_no_action",
                    *args_single,
                    block[0],
                    actual_q_next,
                )

                ablation["model_calls"][
                    "no_action_sensitivity_probe"
                ] += 1

                sensitivity = {
                    "position_max_abs_difference":
                        float(np.max(np.abs(
                            ax - nx_single
                        ))),
                    "mode_max_abs_difference":
                        float(np.max(np.abs(
                            ap - p_single
                        ))),
                }

                ablation["sensitivity"] = sensitivity

                print(
                    "[NO ACTION SENSITIVITY]",
                    json.dumps(sensitivity),
                    flush=True,
                )

            nx = nx_single[None].copy()
            np_ = p_single[None].copy()

        else:
            raise AssertionError(
                ("Invalid ablation variant", variant)
            )

        assert nx.shape == x.shape
        assert np_.shape == p.shape
        assert np.isfinite(nx).all()
        assert np.isfinite(np_).all()

        return nx, np_


    ABLATION_VARIANTS = (
        "backbone_only",
        "no_action",
        "measurement_persistence",
    )

    ablation_rows = []

    write_json(
        OUT / "dynamics_ablation_protocol.json",
        {
            "scenes": list(TEST_SCENES),
            "reference": str(ARCHIVE),
            "reference_episodes_reused": 30,
            "new_episodes": 90,
            "variants": list(ABLATION_VARIANTS),
            "guard_enabled": True,
            "verifier_enabled": True,
            "measurement_head_unchanged": True,
            "measurement_fusion_unchanged": True,
            "controller_unchanged": True,
            "new_training_runs": 0,
            "homing_steps": 160,
            "control_steps": 1800,
            "no_action_explicit_command_mask": True,
        },
    )

    # The old counted-transition function stays in place.
    # Its counters represent requested transition routes.
    # Our counters separately record actual model calls.

    counter_ns["original_transition"] = (
        ablated_dispatch
    )

    try:

        for j, scene in enumerate(TEST_SCENES, 1):

            reference = archived[scene]

            reference_folder = Path(
                reference["directory"]
            )

            reference_actions = np.load(
                reference_folder / "executed_actions.npy"
            )

            assert reference_actions.shape == (1800, 25)

            for variant in ABLATION_VARIANTS:

                ablation.update({
                    "variant": variant,
                    "requests": Counter(),
                    "model_calls": Counter(),
                    "sensitivity": None,
                })

                guard.update({
                    "enabled": True,
                    "attempt": None,
                    "events": [],
                })

                runtime.update({
                    "mode": "baseline",
                    "replay": False,
                    "captured": None,
                    "corrections": [],
                })

                row = L["episode"](
                    scene,
                    "temporal",
                    "dynamics_" + variant,
                    collect=False,
                )

                assert row["scene"] == scene
                assert row["observation_only"]
                assert row["park_reached"]
                assert row["control_steps"] == 1800
                assert row["homing_steps"] == 160
                assert row["queries"] == 328

                assert row[
                    "initialization_queries_skipped"
                ] == 1

                calls = dict(
                    ablation["model_calls"]
                )

                requests = dict(
                    ablation["requests"]
                )

                temporal_requests = requests.get(
                    "temporal_action_blind_2031", 0
                )

                assert temporal_requests > 0, (
                    "Ablation dispatcher was bypassed",
                    variant,
                    requests,
                )

                expected_key = {
                    "backbone_only":
                        "contact_conditioned_backbone",
                    "no_action":
                        "contact_no_action",
                    "measurement_persistence":
                        "persistence_prior",
                }[variant]

                assert (
                    calls.get(expected_key, 0)
                    == temporal_requests
                )

                assert calls.get(
                    "backbone_regression", 0
                ) == 1

                folder = Path(row["directory"])

                actions = np.load(
                    folder / "executed_actions.npy"
                )

                assert actions.shape == (1800, 25)

                assert np.array_equal(
                    actions[:160],
                    reference_actions[:160],
                ), "Homing mismatch"

                changed = np.flatnonzero(
                    np.any(
                        np.abs(
                            actions - reference_actions
                        ) > 1e-7,
                        axis=1,
                    )
                )

                divergence = (
                    int(changed[0])
                    if len(changed)
                    else None
                )

                if divergence is not None:
                    assert divergence >= 160

                events = list(guard["events"])

                row.update({
                    "variant": variant,
                    "reference_height_cm":
                        reference["height_cm"],
                    "reference_count":
                        reference["count"],
                    "gain_over_full_cm":
                        row["height_cm"]
                        - reference["height_cm"],
                    "prediction_requests": requests,
                    "actual_prediction_calls": calls,
                    "no_action_sensitivity":
                        ablation["sensitivity"],
                    "first_action_divergence_step":
                        divergence,
                    "guard_enabled": True,
                    "lift_checks": len(events),
                    "early_recoveries": sum(
                        bool(e["intervened"])
                        for e in events
                    ),
                    "learned_grasp_used": False,
                    "privileged_policy_inputs": False,
                })

                write_json(
                    folder / "dynamics_ablation_result.json",
                    row,
                )

                write_json(
                    folder / "dynamics_guard_events.json",
                    events,
                )

                ablation_rows.append(row)

                write_json(
                    OUT / "dynamics_ablation_episodes.json",
                    ablation_rows,
                )

                print(
                    "[ABLATION RESULT]",
                    json.dumps(row),
                    flush=True,
                )

            print(
                "[MATCHED ABLATION]",
                scene,
                {
                    "full": round(
                        reference["height_cm"], 3
                    ),
                    **{
                        r["variant"]: round(
                            r["height_cm"], 3
                        )
                        for r in ablation_rows
                        if r["scene"] == scene
                    },
                },
                flush=True,
            )

            print(
                "[ABLATION PROGRESS]",
                j, "/", len(TEST_SCENES),
                flush=True,
            )

    finally:

        counter_ns["original_transition"] = (
            original_dispatch
        )

        print(
            "[PASS] Original prediction dispatcher restored",
            flush=True,
        )

    assert len(ablation_rows) == 90



finally:

    guard["enabled"] = False

    for cls, name, owned, original in reversed(
        saved_methods
    ):

        if owned:
            setattr(cls, name, original)

        elif name in cls.__dict__:
            delattr(cls, name)

    S["transition"] = saved_transition

    N["ObservationOnlyStackingAgent"] = (
        saved_agent
    )

    N["OUT"] = saved_output

    EV["_publish_membership"] = saved_publish

    changed = [
        str(path)
        for path, checksum in protected.items()
        if (
            not path.exists()
            or F["sha"](path) != checksum
        )
    ]

    assert not changed, changed

    print("[PASS] Original methods restored")
    print("[PASS] Protected artifacts unchanged")
    print("[NEW TRAINING RUNS] 0")
    print("[NEW WORLD MODEL TRAINING] 0")
    print("[NEW VERIFIER TRAINING] 0")
    print("[LEARNED GRASP INTERVENTIONS] 0")
    print("[COMPLETED GUARD EPISODES]", len(results))


# =========================================================
# MATCHED ANALYSIS
# =========================================================

def metrics(rows):

    h = np.asarray([
        r["height_cm"] for r in rows
    ], dtype=float)

    c = np.asarray([
        r["count"] for r in rows
    ], dtype=int)

    return {
        "episodes": len(rows),
        "mean_height_cm": float(h.mean()),
        "median_height_cm": float(np.median(h)),
        "mean_count": float(c.mean()),
        "zero_stacks": int((c == 0).sum()),
        "at_least_three": int((c >= 3).sum()),
        "full_stacks": int((c == 4).sum()),
    }


reference_rows = [
    archived[s] for s in TEST_SCENES
]

populations = {
    "full_temporal": reference_rows,
}

for variant in ABLATION_VARIANTS:

    by_scene = {
        r["scene"]: r
        for r in ablation_rows
        if r["variant"] == variant
    }

    assert set(by_scene) == set(TEST_SCENES)

    populations[variant] = [
        by_scene[s] for s in TEST_SCENES
    ]

performance = {
    key: metrics(rows)
    for key, rows in populations.items()
}

rng = np.random.default_rng(2083)

bootstrap_idx = rng.integers(
    0, 30, size=(20000, 30)
)

def paired(a, b):

    ra = populations[a]
    rb = populations[b]

    assert [
        r["scene"] for r in ra
    ] == [
        r["scene"] for r in rb
    ]

    ah = np.asarray([
        r["height_cm"] for r in ra
    ])

    bh = np.asarray([
        r["height_cm"] for r in rb
    ])

    ac = np.asarray([
        r["count"] for r in ra
    ])

    bc = np.asarray([
        r["count"] for r in rb
    ])

    d = ah - bh

    ci = np.quantile(
        d[bootstrap_idx].mean(axis=1),
        [.025, .975],
    )

    return {
        "mean_gain_cm": float(d.mean()),
        "ci95_cm": ci.tolist(),
        "wins": int((d > .01).sum()),
        "losses": int((d < -.01).sum()),
        "ties": int((np.abs(d) <= .01).sum()),
        "new_full_stacks": int(
            ((ac == 4) & (bc < 4)).sum()
        ),
        "lost_full_stacks": int(
            ((ac < 4) & (bc == 4)).sum()
        ),
    }


comparisons = {
    "temporal_residual_contribution":
        paired(
            "full_temporal",
            "backbone_only",
        ),

    "full_vs_no_action":
        paired(
            "full_temporal",
            "no_action",
        ),

    "full_vs_measurement_persistence":
        paired(
            "full_temporal",
            "measurement_persistence",
        ),

    "backbone_vs_no_action":
        paired(
            "backbone_only",
            "no_action",
        ),

    "backbone_vs_persistence":
        paired(
            "backbone_only",
            "measurement_persistence",
        ),
}

print("\n========== MATCHED DYNAMICS RESULTS ==========")

for i, scene in enumerate(TEST_SCENES):

    print(
        scene,
        " ".join(
            f"{name}="
            f"{rows[i]['height_cm']:.3f}cm"
            f"({rows[i]['count']})"
            for name, rows in populations.items()
        ),
    )

summary = {
    "scenes": list(TEST_SCENES),
    "performance": performance,
    "paired": comparisons,
    "new_evaluation_episodes": 90,
    "archived_episodes_reused": 30,
    "new_training_runs": 0,
    "verifier_and_guard_frozen": True,
    "learned_grasp_enabled": False,
    "official_metric": "final_stable_height_m",
    "evaluation_note":
        "Matched ablations on previously evaluated "
        "fresh benchmark scenes; no model fitting.",
}

print("\n========== FROZEN DYNAMICS ABLATION SUMMARY ==========")
print(json.dumps(summary, indent=2))

write_json(
    OUT / "final_summary.json",
    summary,
)

print("[NEW TRAINING RUNS] 0")
print("[NEW EPISODES]", len(ablation_rows))
print("[REUSED EPISODES]", len(reference_rows))
print("[COMPLETE] Frozen dynamics ablation")
print("[RESULTS]", OUT)
