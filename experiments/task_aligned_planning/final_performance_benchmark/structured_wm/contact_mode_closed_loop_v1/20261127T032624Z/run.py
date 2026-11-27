from pathlib import Path
import ast
import json
import hashlib
import copy
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]

VISUAL = (
    ROOT/"contact_mode_visual_v1"
    /"20261127T031916Z"/"run.py"
)

OLD_RECOVERY = (
    ROOT/"recovery_feasibility_v1"
    /"20261127T013203Z"
)

STRICT = (
    ROOT.parent/"teacher_visual_belief"
    /"20261126T231534Z"/"strict_impl.py"
)

SCENES = [
    76187,75053,71653,
    73945,78960,71917,
]

METHODS = [
    "contact_hybrid",
    "contact_learned",
    "mode_independent",
    "contact_no_action",
]

def save(path,data):
    path.write_text(
        json.dumps(data,indent=2)
    )

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

assert VISUAL.is_file(),VISUAL
assert STRICT.is_file(),STRICT

protected = {
    p:sha(p)
    for p in (VISUAL,STRICT)
}

# ============================================================
# 1. LOAD THE VERIFIED VISUAL MODEL WITHOUT RUNNING REPLAYS
# ============================================================

tree = ast.parse(VISUAL.read_text())
prefix = []

for node in tree.body:

    if isinstance(node,ast.Assign) and any(
        isinstance(t,ast.Name)
        and t.id=="snapshots"
        for t in node.targets
    ):
        break

    prefix.append(node)

else:
    raise RuntimeError(
        "Visual replay boundary not found"
    )

V = {
    "__file__":str(VISUAL),
    "__name__":"frozen_contact_visual",
}

exec(
    compile(
        ast.Module(
            body=prefix,
            type_ignores=[],
        ),
        str(VISUAL),
        "exec",
    ),
    V,
)

required = [
    "VisualContactFilter",
    "StreamingFilter",
    "visual",
    "models",
    "SCALE",
    "FUSION",
    "protected",
]

assert all(k in V for k in required)

original_visual = V["visual"]

assert "LiveBelief" in original_visual
assert "controller_namespace" in original_visual

BaseLiveBelief = original_visual["LiveBelief"]

controller_ns = dict(
    original_visual["controller_namespace"]
)

for method in METHODS:

    assert method in V["models"]

    model = V["models"][method]

    assert not model.training

    assert all(
        not p.requires_grad
        for p in model.parameters()
    )

print("[PASS] All new dynamics frozen")

# ============================================================
# 2. EXPOSE THE EXISTING MEASUREMENT HEAD OUTPUT
# ============================================================

# We need the measured bounds for the controller.
# Expose the already-computed observation without
# changing the verified filtering equations.

class_node = copy.deepcopy(next(
    node for node in tree.body
    if isinstance(node,ast.ClassDef)
    and node.name=="VisualContactFilter"
))

class_node.name = "ControllerContactFilter"

advance_node = next(
    n for n in class_node.body
    if isinstance(n,ast.FunctionDef)
    and n.name=="advance"
)

modified_returns = 0

for node in ast.walk(advance_node):

    if not isinstance(node,ast.Return):
        continue

    if not isinstance(node.value,ast.Dict):
        continue

    keys = [
        k.value
        for k in node.value.keys
        if isinstance(k,ast.Constant)
    ]

    if "prior_x" not in keys:
        continue

    node.value.keys.append(
        ast.Constant("observation")
    )

    node.value.values.append(
        ast.parse(
            "obs.copy()",mode="eval"
        ).body
    )

    modified_returns += 1

assert modified_returns==1

module = ast.Module(
    body=[class_node],
    type_ignores=[],
)

exec(
    compile(
        ast.fix_missing_locations(module),
        str(VISUAL),
        "exec",
    ),
    V,
)

ControllerContactFilter = (
    V["ControllerContactFilter"]
)

print("[PASS] Measurement output exposed")
print("[PASS] Original prediction equations preserved")

# ============================================================
# 3. ADAPTER TO THE EXISTING 64-D CONTROLLER CONTRACT
# ============================================================

class ContactStreamAdapter:

    def __init__(self,method):

        self.method = method
        self.belief = None
        self.filter = None
        self.initial_bounds = None
        self.state = None

        self.latest_prior_p = None
        self.latest_p = None

    def initialize(
        self,frame,targets,static,candidates,
        override=None,
    ):

        assert self.filter is None
        assert override is None

        initializer = V["StreamingFilter"](
            "analytical"
        )

        initial = initializer.initialize(
            frame,
            targets,
            static,
            candidates,
        )

        self.filter = ControllerContactFilter(
            self.method,
            initial,
            initializer,
            targets,
        )

        self.initial_bounds = (
            initializer.initial_bounds.copy()
        )

        self.state = (
            initial["posterior"].copy()
        )

        self.belief = torch.from_numpy(
            self.state[None].copy()
        )

        self.latest_p = self.filter.p.copy()
        self.latest_prior_p = self.latest_p.copy()

        # Exact original initial geometry preserved.
        return initial

    def advance(
        self,
        executed_block,
        expected_targets,
        candidates,
        missing=False,
    ):

        assert not missing
        assert self.filter is not None

        previous_state = self.state.copy()

        result = self.filter.advance(
            executed_block,
            candidates,
        )

        error = float(np.max(np.abs(
            self.filter.q-expected_targets
        )))

        assert error<=1e-6,error

        obs = result["observation"]

        visible = result["visible"]

        prior = previous_state.copy()

        prior[:12] = (
            result["prior_x"].reshape(12)
        )

        prior[36:40] = (
            result["prior_p"][:,1]
        )

        posterior = previous_state.copy()

        posterior[:12] = (
            result["x"].reshape(12)
        )

        # The new dynamics model does not predict
        # bounds. Maintain them with the same frozen
        # visual measurement head and visibility
        # weighting for every learned variant.

        weight = (
            V["FUSION"]
            *visible.astype(np.float32)[:,None]
        )

        old_bounds = (
            previous_state[12:36].reshape(4,6)
        )

        measured_bounds = (
            obs[12:36].reshape(4,6)
        )

        bounds = (
            weight*measured_bounds
            +(1-weight)*old_bounds
        )

        posterior[12:36] = (
            np.maximum(bounds,0.).reshape(24)
        )

        # Other fields are retained for compatibility.
        # The controller continues using its existing
        # privileged contact/support channels.
        # The actual learned mode probabilities are
        # archived separately.

        posterior[36:40] = result["p"][:,1]

        assert np.isfinite(posterior).all()

        assert np.allclose(
            result["p"].sum(-1),1.,
            atol=1e-5,
        )

        self.state = posterior

        self.belief = torch.from_numpy(
            posterior[None].copy()
        )

        self.latest_prior_p = (
            result["prior_p"].copy()
        )

        self.latest_p = (
            result["p"].copy()
        )

        return {
            "posterior":posterior.copy(),
            "prior":prior.copy(),
            "measurements":obs.copy(),
            "visible":visible.copy(),
            "measurement_xyz":(
                result["x"]*V["SCALE"]
            ),
        }

class ContactLiveBelief(BaseLiveBelief):

    def __init__(self,method):

        super().__init__("analytical")

        self.stream = ContactStreamAdapter(
            method
        )

        self.mode_trace = []

    def update(
        self,env,physical,targets,policy,
    ):

        observation = super().update(
            env,physical,targets,policy
        )

        self.mode_trace.append({
            "step":int(env.elapsed_steps),
            "posterior_p":(
                self.stream.latest_p.copy()
            ),
            "prior_p":(
                self.stream.latest_prior_p.copy()
            ),
        })

        return observation

    def save(self,folder):

        super().save(folder)

        np.savez_compressed(
            Path(folder)/"contact_modes.npz",
            step=np.asarray([
                r["step"]
                for r in self.mode_trace
            ]),
            posterior_p=np.stack([
                r["posterior_p"]
                for r in self.mode_trace
            ]),
            prior_p=np.stack([
                r["prior_p"]
                for r in self.mode_trace
            ]),
        )

print("[PASS] Contact-stream adapter installed")

# ============================================================
# 4. REUSE THE EXACT STRICT CONTROLLER WITH RECOVERY
# ============================================================

strict_tree = ast.parse(
    STRICT.read_text()
)

run_node = copy.deepcopy(next(
    n for n in strict_tree.body
    if isinstance(n,ast.FunctionDef)
    and n.name=="run"
))

modified_calls = 0

for node in ast.walk(run_node):

    if not isinstance(node,ast.Call):
        continue

    f = node.func

    if not (
        isinstance(f,ast.Attribute)
        and f.attr=="run"
        and isinstance(f.value,ast.Name)
        and f.value.id=="pc"
    ):
        continue

    assert len(node.args)==3

    assert isinstance(
        node.args[1],ast.Constant
    )

    assert node.args[1].value is False

    node.args[1] = ast.Constant(True)

    modified_calls += 1

assert modified_calls==1

module = ast.Module(
    body=[run_node],
    type_ignores=[],
)

exec(
    compile(
        ast.fix_missing_locations(module),
        str(STRICT),
        "exec",
    ),
    controller_ns,
)

print("[PASS] Exact controller reused")
print("[PASS] Only recovery argument modified")

# ============================================================
# 5. LOAD STRONG ARCHIVED RECOVERY REFERENCES
# ============================================================

references = {}

for scene in SCENES:

    for method in (
        "analytical",
        "contact_conditioned",
    ):

        path = (
            OLD_RECOVERY/method
            /str(scene)/"result.json"
        )

        assert path.is_file(),path

        protected[path] = sha(path)

        result = read(path)

        references[(scene,method)] = {
            "height_cm":100*float(
                result["outcome"][
                    "final_stable_height_m"
                ]
            ),
            "count":int(
                result["outcome"][
                    "scored_object_count"
                ]
            ),
            "control_steps":int(
                result["control_steps"]
            ),
        }

for method in (
    "analytical",
    "contact_conditioned",
):

    print(
        "[ARCHIVED REFERENCE]",
        method,
        np.mean([
            references[(s,method)]["height_cm"]
            for s in SCENES
        ]),
    )

# ============================================================
# 6. LIVE CLOSED-LOOP EVALUATION
# ============================================================

results = []
initial_states = {}
initial_actions = {}

def evaluate(scene,method):

    folder = OUT/method/str(scene)

    controller_ns["OUT"] = folder.parent

    instances = []

    def factory():

        belief = ContactLiveBelief(method)

        instances.append(belief)

        return belief

    controller_ns["VisualBelief"] = factory

    diagnostic = controller_ns["run"](scene)

    assert len(instances)==1

    belief = instances[0]

    assert diagnostic[
        "target_reconstruction_max_error"
    ]<=1e-6

    result = read(folder/"result.json")
    outcome = result["outcome"]

    records = belief.records

    initial = records[0]["posterior"].copy()

    first_actions = np.asarray(
        belief.first_actions
    ).copy()

    if scene not in initial_states:

        initial_states[scene] = initial
        initial_actions[scene] = first_actions

    else:

        assert np.array_equal(
            initial,initial_states[scene]
        )

        assert np.array_equal(
            first_actions,
            initial_actions[scene],
        )

    estimated = np.stack([
        r["estimated_xyz"]
        for r in records
    ])

    truth = np.stack([
        r["true_xyz"]
        for r in records
    ])

    held = np.stack([
        r["held"]
        for r in records
    ]).astype(bool)

    visible = np.stack([
        r["visible"]
        for r in records
    ]).astype(bool)

    probabilities = np.stack([
        r["posterior_p"]
        for r in belief.mode_trace
    ])

    assert probabilities.shape==(
        len(records),4,3
    )

    error_cm = np.linalg.norm(
        estimated-truth,axis=-1
    )*100

    predicted_held = (
        probabilities[:,:,1]>=.5
    )

    tp = int(
        (predicted_held&held).sum()
    )

    fp = int(
        (predicted_held&~held).sum()
    )

    fn = int(
        (~predicted_held&held).sum()
    )

    held_f1 = (
        2*tp/max(2*tp+fp+fn,1)
    )

    occluded = held&~visible

    events = result.get("events",[])

    row = {
        "scene":scene,
        "method":method,
        "height_cm":100*float(
            outcome["final_stable_height_m"]
        ),
        "count":int(
            outcome["scored_object_count"]
        ),
        "control_steps":int(
            result["control_steps"]
        ),
        "park_reached":bool(
            outcome["park_reached"]
        ),
        "xyz_cm":float(error_cm.mean()),
        "held_xyz_cm":(
            float(error_cm[held].mean())
            if held.any() else None
        ),
        "occluded_held_xyz_cm":(
            float(error_cm[occluded].mean())
            if occluded.any() else None
        ),
        "held_samples":int(held.sum()),
        "visibility":float(visible.mean()),
        "held_f1":held_f1,
        "held_brier":float(
            (
                probabilities[:,:,1]-held
            ).__pow__(2).mean()
        ),
        "recovery_events":sum(
            e.get("phase")=="recovery"
            for e in events
        ),
        "failed_grasp_events":sum(
            e.get("phase")=="failed_grasp"
            for e in events
        ),
        "placement_results":[
            e for e in events
            if e.get("phase")=="placement_result"
        ],
    }

    assert row["control_steps"]<=1800
    assert row["park_reached"]

    row["gain_vs_archived_analytical_cm"] = (
        row["height_cm"]
        -references[
            (scene,"analytical")
        ]["height_cm"]
    )

    row["gain_vs_previous_contact_cm"] = (
        row["height_cm"]
        -references[
            (scene,"contact_conditioned")
        ]["height_cm"]
    )

    return row

def summarize():

    summary = {}

    for method in METHODS:

        group = [
            r for r in results
            if r["method"]==method
        ]

        if not group:
            continue

        summary[method] = {
            "scenes":len(group),
            "mean_height_cm":float(np.mean([
                r["height_cm"] for r in group
            ])),
            "mean_count":float(np.mean([
                r["count"] for r in group
            ])),
            "four_object_completions":sum(
                r["count"]==4 for r in group
            ),
            "zero_height_episodes":sum(
                r["height_cm"]<=.1
                for r in group
            ),
            "mean_control_steps":float(
                np.mean([
                    r["control_steps"]
                    for r in group
                ])
            ),
            "mean_held_xyz_cm":(
                float(np.mean([
                    r["held_xyz_cm"]
                    for r in group
                    if r["held_xyz_cm"]
                    is not None
                ]))
                if any(
                    r["held_xyz_cm"] is not None
                    for r in group
                ) else None
            ),
            "mean_held_f1":float(np.mean([
                r["held_f1"] for r in group
            ])),
            "gain_vs_archived_analytical_cm":
                float(np.mean([
                    r[
                        "gain_vs_archived_analytical_cm"
                    ]
                    for r in group
                ])),
            "gain_vs_previous_contact_cm":
                float(np.mean([
                    r[
                        "gain_vs_previous_contact_cm"
                    ]
                    for r in group
                ])),
        }

    return summary

def compare():

    index = {
        (r["scene"],r["method"]):r
        for r in results
    }

    comparisons = {}

    for baseline in METHODS[1:]:

        paired = []

        for scene in SCENES:

            a = index.get(
                (scene,"contact_hybrid")
            )

            b = index.get(
                (scene,baseline)
            )

            if a is None or b is None:
                continue

            paired.append({
                "scene":scene,
                "hybrid_cm":a["height_cm"],
                "baseline_cm":b["height_cm"],
                "gain_cm":(
                    a["height_cm"]
                    -b["height_cm"]
                ),
            })

        if not paired:
            continue

        gains = np.asarray([
            r["gain_cm"]
            for r in paired
        ])

        comparisons[baseline] = {
            "paired_scenes":len(paired),
            "mean_gain_cm":float(gains.mean()),
            "wins":int((gains>.1).sum()),
            "losses":int((gains<-.1).sum()),
            "ties":int(
                (np.abs(gains)<=.1).sum()
            ),
            "per_scene":paired,
        }

    return comparisons

def check_integrity():

    assert all(
        sha(p)==digest
        for p,digest in protected.items()
    )

    assert all(
        V["sha"](p)==digest
        for p,digest in V["protected"].items()
    )

    print("[PASS] Protected inputs unchanged")

save(OUT/"protocol.json",{
    "scenes":SCENES,
    "methods":METHODS,
    "visual_source":str(VISUAL),
    "controller_source":str(STRICT),
    "archived_reference":str(OLD_RECOVERY),
    "recovery":True,
    "global_reacquisition":False,
    "new_training":False,
    "candidate_action_planning":False,
    "privileged_controller_channels":True,
    "development_scenes":True,
    "bounds_rule":
        "visible_measurement_fusion",
})

try:

    print("\n========== CLOSED LOOP ==========")

    for scene in SCENES:

        for method in METHODS:

            print(
                "\n[RUN]",scene,method,
                flush=True,
            )

            row = evaluate(scene,method)

            results.append(row)

            save(OUT/"results.json",results)
            save(
                OUT/"summary.json",
                summarize(),
            )

            print(
                "[RESULT]",
                json.dumps(row),
                flush=True,
            )

            print(
                "[PROGRESS]",
                len(results),"/",
                len(SCENES)*len(METHODS),
                flush=True,
            )

        save(
            OUT/"paired_comparisons.json",
            compare(),
        )

        check_integrity()

finally:

    save(OUT/"results.json",results)
    save(OUT/"summary.json",summarize())
    save(
        OUT/"paired_comparisons.json",
        compare(),
    )

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(summarize(),indent=2))

    print("\n========== PAIRED COMPARISONS ==========")
    print(json.dumps(compare(),indent=2))

    print("[COMPLETED ROLLOUTS]",len(results))
    print("[NEW TRAINING RUNS] 0")
    print("[RESULTS]",OUT)

    check_integrity()

    V["camera"].close()

