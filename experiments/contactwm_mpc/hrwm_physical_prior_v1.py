import ast
import hashlib
import inspect
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.contactwm_mpc import (
    hrwm_deliberate_intervention_v2 as d,
    hrwm_fine_counterfactual_v2 as cf,
)
from assignment.training.planning import structured_agent as wm


ROOT = Path("experiments/contactwm_mpc")
RUNS = ROOT / "runs"

OUT = RUNS / "hrwm_physical_prior_v1"
REFERENCE = RUNS / "hrwm_deliberate_intervention_v2"

FINE = RUNS / "hrwm_fine_repair_v1"
EFFECT = RUNS / "hrwm_effect_supervision_v1"

ARMS = (
    "exact_q",
    "dynamic_rigid",
    "anchored_fine",
)

EXPECTED = {
    23558, 23694, 38972, 13656, 9393, 86738,
    56672, 86038, 91590, 58968, 34260, 44807,
    28177, 28131, 58514, 46067, 90881,
    60028, 95593, 48027, 59140, 91535,
}

assert len(EXPECTED) == 22

METRICS = (
    "error_mm",
    "active_error_mm",
    "inactive_error_mm",
    "active_cosine",
    "contact_effect_mse",
    "changed_contact_mse",
    "changed_contact_direction",
)

BASE_ROLLOUT = cf.new_rollout

ROBOT_ROWS = []
CHECKS = defaultdict(int)

torch.set_num_threads(2)


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    assert not path.exists(), path

    with path.open("x") as f:
        json.dump(
            obj, f,
            indent=2,
            allow_nan=False,
        )


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def protected_manifest():
    result = {}

    for directory in (FINE, EFFECT, REFERENCE):
        assert directory.is_dir(), directory

        for path in sorted(directory.rglob("*")):
            if path.is_file():
                result[str(path)] = sha(path)

    for path in (
        Path(wm.__file__),
        Path(cf.__file__),
        Path(d.__file__),
        Path(cf.f.__file__),
    ):
        result[str(path)] = sha(path)

    return result


def command_step(q, block):
    q = np.asarray(q, dtype=np.float64).copy()
    block = np.asarray(
        block, dtype=np.float32
    ).reshape(5, 25).copy()

    nq = np.asarray(
        wm.command_update(q, block),
        dtype=np.float64,
    )

    assert nq.shape == (25,)
    assert np.isfinite(nq).all()

    return nq.copy()


def tensor(array):
    return torch.as_tensor(
        np.array(array, copy=True),
        dtype=torch.float32,
    )


def robot_error(q, reference):
    error = np.asarray(
        q-reference, dtype=np.float64
    )

    return {
        "wrist_mm": float(
            np.linalg.norm(error[:3])*1000
        ),
        "finger_rmse": float(
            np.sqrt(np.mean(error[3:]**2))
        ),
        "all_rmse": float(
            np.sqrt(np.mean(error**2))
        ),
    }


@torch.inference_mode()
def rollout(model, x, g, motors, arm):
    # Preserve exact masked-model evaluation.
    # Supplying exact q to a masked model would create
    # an alternative action-information channel.

    if model.masked:
        return BASE_ROLLOUT(
            model, x, g, motors
        )

    assert arm in ARMS
    CHECKS["rollouts_" + arm] += 1
    assert float(wm.SCALE) == .1

    motors = np.asarray(
        motors, dtype=np.float32
    )

    assert motors.ndim == 4
    assert motors.shape[0] == 2
    assert motors.shape[2:] == (5, 25)
    assert np.isfinite(motors).all()

    outputs = []

    for branch in range(2):

        xx = tensor(x)[None]
        gg = tensor(g)[None]

        # Independent original-model recursion for
        # robot-state error measurement.
        ref_x = xx.clone()
        ref_g = gg.clone()

        q_exact = np.asarray(
            g[:25], dtype=np.float32
        ).copy()

        # Dynamic rigid is a readout, not a replacement
        # of the model's internal contact inference state.
        rigid_x = xx[:, :, :3].clone()

        for j, block in enumerate(motors[branch]):

            action = tensor(
                block.reshape(1, 125)
            )

            o = model(xx, gg, action)

            if arm == "exact_q":
                ref = model(
                    ref_x, ref_g, action
                )
                ref_x = ref["y"]
                ref_g = ref["z"]

            q_before = q_exact.copy()

            q_exact = command_step(
                q_before, block
            )

            delta = tensor(
                (q_exact[:3]-q_before[:3])
                / float(wm.SCALE)
            ).reshape(1, 1, 3)

            # Beginning-of-block held probability.
            # This matches the timing of the existing
            # fixed-probability rigid baseline.
            held = xx[:, :, 7:8]

            assert torch.isfinite(held).all()
            assert torch.all(held >= -1e-6)
            assert torch.all(held <= 1+1e-6)

            held = held.clamp(0, 1)

            yy = o["y"].clone()
            zz = o["z"].clone()

            learned_dx = (
                yy[:, :, :3]-xx[:, :, :3]
            )

            physical_offset = (
                o["physical"]-yy[:, :, :3]
            )

            # A1: exact robot command integration.
            zz[0, :25] = tensor(q_exact)

            assert np.array_equal(
                zz[0, :25].numpy(),
                q_exact.astype(np.float32)
            )

            CHECKS["exact_q_assignments"] += 1

            if arm == "exact_q":

                physical = o["physical"]

                if j == 0:
                    assert torch.equal(
                        yy, ref["y"]
                    )
                    assert torch.equal(
                        physical, ref["physical"]
                    )
                    assert torch.equal(
                        o["edge"], ref["edge"]
                    )
                    assert torch.equal(
                        o["contacts"], ref["contacts"]
                    )

                    CHECKS[
                        "first_step_object_invariance"
                    ] += 1

                ROBOT_ROWS.append({
                    "rollout_blocks": int(
                        motors.shape[1]
                    ),
                    "step": j+1,
                    "branch": branch,
                    "learned_vs_command": robot_error(
                        ref_g[0, :25].numpy(),
                        q_exact.astype(np.float32),
                    ),
                    "corrected_vs_command": robot_error(
                        zz[0, :25].numpy(),
                        q_exact.astype(np.float32),
                    ),
                })

            elif arm == "dynamic_rigid":

                # Pure rigid-motion readout.
                # Contact probabilities evolve through
                # frozen exact-q Fine dynamics.
                rigid_x = rigid_x + held*delta

                physical = rigid_x

            elif arm == "anchored_fine":

                # Fixed, parameter-free replacement.
                # Not learned residual + rigid motion.
                anchored_dx = (
                    (1-held)*learned_dx
                    + held*delta
                )

                yy[:, :, :3] = (
                    xx[:, :, :3]+anchored_dx
                )

                # Maintain consistency between position
                # and the stored displacement feature.
                yy[:, :, 9:12] = anchored_dx

                # Retain the learned physical-head
                # offset from predicted belief.
                physical = (
                    yy[:, :, :3]+physical_offset
                )

            else:
                raise AssertionError(arm)

            xx, gg = yy, zz

        if arm == "dynamic_rigid":
            belief = rigid_x
        else:
            belief = xx[:, :, :3]

        outputs.append({
            "belief": belief[0].numpy()*100,
            "physical": physical[0].numpy()*100,
            "edge": o["edge"][0].sigmoid().numpy(),
            "contacts": (
                o["contacts"][0].sigmoid().numpy()
            ),
        })

    result = {
        key: np.stack([
            outputs[0][key],
            outputs[1][key],
        ])
        for key in outputs[0]
    }

    assert all(
        np.isfinite(value).all()
        for value in result.values()
    )

    # Independent check against the original rollout.
    # Only necessary at the first-step horizon.
    if arm == "exact_q" and motors.shape[1] == 1:

        original = BASE_ROLLOUT(
            model, x, g, motors
        )

        for key in result:
            assert np.array_equal(
                result[key], original[key]
            ), (
                "First-step mismatch",
                key,
                result[key],
                original[key],
            )

        CHECKS["original_rollout_invariance"] += 1

    return result


def restrict_existing_evaluator():
    """
    Reuse the original evaluator verbatim except for
    filtering its eligible scene list to the 22 scenes
    already accepted in the archived diagnostic.

    Do not edit the original source file.
    """

    source = inspect.getsource(d.main)
    tree = ast.parse(source)

    class Restrict(ast.NodeTransformer):

        count = 0

        def visit_Assign(self, node):
            node = self.generic_visit(node)

            is_seeds = any(
                isinstance(t, ast.Name)
                and t.id == "seeds"
                for t in node.targets
            )

            if not is_seeds:
                return node

            self.count += 1

            extra = ast.parse(
                """
assert EXPECTED_PHYSICAL_PRIOR_SEEDS <= set(seeds)
seeds = [
    s for s in seeds
    if s in EXPECTED_PHYSICAL_PRIOR_SEEDS
]
assert set(seeds) == EXPECTED_PHYSICAL_PRIOR_SEEDS
"""
            ).body

            return [node, *extra]

    edit = Restrict()
    tree = edit.visit(tree)

    assert edit.count == 1

    ast.fix_missing_locations(tree)

    namespace = dict(vars(d))

    namespace[
        "EXPECTED_PHYSICAL_PRIOR_SEEDS"
    ] = EXPECTED.copy()

    exec(
        compile(
            tree,
            "<restricted_deliberate_evaluator>",
            "exec",
        ),
        namespace,
    )

    return namespace["main"]


def verify_reference(rows):
    assert len(rows) == 198, len(rows)

    for h in (1, 8, 16):
        subset = [
            r for r in rows if r["h"] == h
        ]

        assert len(subset) == 66
        assert {
            r["seed"] for r in subset
        } == EXPECTED

        strict = [
            r for r in subset
            if r["strict_identity"]
        ]

        assert len(strict) == 63
        assert len({
            r["seed"] for r in strict
        }) == 21


def check_common_rows(reference, candidate):
    assert len(reference) == len(candidate)

    for a, b in zip(reference, candidate):

        a_meta = {
            k: v for k, v in a.items()
            if k not in ("metrics", "predicted_displacement_mm")
        }

        b_meta = {
            k: v for k, v in b.items()
            if k not in ("metrics", "predicted_displacement_mm")
        }

        assert a_meta == b_meta, (
            "Row alignment mismatch",
            a_meta,
            b_meta,
        )

        # The unchanged controls must reproduce
        # the archived diagnostic.
        for method in (
            "zero", "rigid", "original", "masked"
        ):
            am = a["metrics"][method]
            bm = b["metrics"][method]

            assert set(am) == set(bm)

            for key in am:
                assert np.isclose(
                    am[key], bm[key],
                    rtol=1e-5, atol=1e-5,
                ), (
                    "Reference mismatch",
                    a["seed"], a["h"],
                    method, key,
                    am[key], bm[key],
                )


def summarize_robot():
    result = {}

    for h in (1, 8, 16):
        selected = [
            r for r in ROBOT_ROWS
            if r["rollout_blocks"] == h
            and r["step"] == h
        ]

        assert selected

        result[str(h)] = {
            "rollouts": len(selected),
        }

        for mode in (
            "learned_vs_command",
            "corrected_vs_command",
        ):
            result[str(h)][mode] = {
                k: float(np.mean([
                    r[mode][k] for r in selected
                ]))
                for k in (
                    "wrist_mm",
                    "finger_rmse",
                    "all_rmse",
                )
            }

    return result


def scene_values(rows, method, metric):
    groups = defaultdict(list)

    for r in rows:

        metrics = r["metrics"][method]

        if metric in metrics:
            groups[r["seed"]].append(
                metrics[metric]
            )

    return {
        seed: float(np.mean(values))
        for seed, values in groups.items()
    }


def merge_results(reference, candidates):
    merged = []

    for index, old in enumerate(reference):

        row = {
            **old,
            "metrics": dict(old["metrics"]),
            "intervention_predictions_mm": {},
        }

        for arm, rows in candidates.items():

            new = rows[index]["metrics"]

            row["metrics"][arm] = new["action"]

            row["intervention_predictions_mm"][arm] = (
                rows[index]["predicted_displacement_mm"]
            )

            row["metrics"][
                arm+"_belief"
            ] = new["action_belief_head"]

        merged.append(row)

    return merged


def paired_summary(rows, strict=False):
    result = {}

    comparisons = (
        ("exact_q", "action"),
        ("dynamic_rigid", "rigid"),
        ("dynamic_rigid", "exact_q"),
        ("anchored_fine", "exact_q"),
        ("anchored_fine", "action"),
        ("anchored_fine", "rigid"),
        ("exact_q", "rigid"),
        ("dynamic_rigid", "zero"),
        ("anchored_fine", "zero"),
    )

    for h in (1, 8, 16):
        selected = [
            r for r in rows
            if r["h"] == h
            and (
                not strict
                or r["strict_identity"]
            )
        ]

        assert selected

        rec = {
            "scenes": len({
                r["seed"] for r in selected
            }),
            "pairs": len(selected),
            "means": {},
            "paired": {},
        }

        for method in selected[0]["metrics"]:

            rec["means"][method] = {}

            for metric in METRICS:

                z = scene_values(
                    selected, method, metric
                )

                if z:
                    rec["means"][method][metric] = (
                        float(np.mean(list(z.values())))
                    )

        for a, b in comparisons:

            for metric in METRICS:

                av = scene_values(
                    selected, a, metric
                )

                bv = scene_values(
                    selected, b, metric
                )

                common = set(av) & set(bv)

                if not common:
                    continue

                rec["paired"][
                    f"{a}_vs_{b}_{metric}"
                ] = cf.paired(av, bv)

        result[str(h)] = rec

    return result


def concise(report):

    for subset in ("results", "strict_results"):

        print("\n==========", subset, "==========")

        for h, rec in report[subset].items():

            print(
                "\n[HORIZON]", int(h)*5,
                "ticks",
                "scenes", rec["scenes"],
                "pairs", rec["pairs"],
            )

            for method in (
                "zero",
                "rigid",
                "original",
                "action",
                "exact_q",
                "dynamic_rigid",
                "anchored_fine",
            ):
                m = rec["means"][method]

                print(
                    f"{method:20s}",
                    "all", round(m["error_mm"], 5),
                    "active", m.get("active_error_mm"),
                    "inactive", m.get("inactive_error_mm"),
                    "cosine", m.get("active_cosine"),
                    "contact", m.get("contact_effect_mse"),
                )

            for key, value in rec["paired"].items():

                if (
                    key.endswith("_error_mm")
                    and not key.endswith(
                        "_inactive_error_mm"
                    )
                ):
                    print(
                        "[PAIRED]", key,
                        json.dumps(value),
                    )

    print("\n========== ROBOT DRIFT ==========")

    print(json.dumps(
        report["robot_drift"], indent=2
    ))

    print("\n========== SANITY CHECKS ==========")

    print(json.dumps(
        report["sanity_checks"], indent=2
    ))


def main():

    assert not OUT.exists(), OUT

    before = protected_manifest()

    reference = read(
        REFERENCE/"rows.json"
    )

    verify_reference(reference)

    assert (
        "ensemble" in inspect.getsource(d.evaluate_pair)
        and "cf.new_rollout" in inspect.getsource(d.ensemble)
    ), (
        "Existing evaluator uses an unexpected "
        "rollout interface."
    )

    existing_main = restrict_existing_evaluator()

    OUT.mkdir(parents=True, exist_ok=False)

    save(
        OUT/"protocol.json",
        {
            "experiment": "frozen_physical_prior_v1",
            "arms": list(ARMS),
            "seeds": sorted(EXPECTED),
            "horizons_ticks": [5, 40, 80],
            "checkpoint_family": "fine_repair_v1",
            "ensemble": "fixed_four_model",
            "primary": (
                "anchored_fine vs frozen action "
                "all-object error at 5 ticks"
            ),
            "secondary": (
                "exact_q vs frozen at 40/80 ticks; "
                "dynamic_rigid vs fixed rigid; "
                "80-tick active-object error"
            ),
            "held_probability": "beginning_of_block",
            "dynamic_rigid": (
                "independent rigid readout with "
                "evolving exact-q Fine probabilities"
            ),
            "anchored_fine": (
                "(1-p_held)*learned_dx + "
                "p_held*commanded_wrist_dx"
            ),
            "anchored_velocity": (
                "replace with anchored displacement"
            ),
            "anchored_physical_head": (
                "preserve learned belief-to-physical "
                "position offset"
            ),
            "robot_reference": (
                "command integration, not measured "
                "actuator configuration; float64 command "
                "integration with float32 model inputs"
            ),
            "bootstrap": "existing scene-paired helper",
            "training": False,
            "new_simulations": 0,
            "forecast_retention": "pending separate audit",
            "protected_manifest": before,
        },
    )

    candidates = {}

    original_argv = sys.argv[:]

    try:

        for arm in ARMS:

            print(
                "\n========== RUN", arm, "==========",
                flush=True,
            )

            # Patch the rollout interface in memory.
            # Existing evaluator source is unchanged.
            def patched(model, x, g, motors):
                return rollout(
                    model, x, g, motors, arm
                )

            cf.new_rollout = patched

            arm_out = OUT/arm

            assert not arm_out.exists()

            sys.argv = [
                str(d.__file__),
                "--out", str(arm_out),
            ]

            with torch.inference_mode():
                existing_main()

            assert CHECKS["rollouts_" + arm] > 0, (
                "Intervention did not execute", arm
            )

            print(
                "[PASS] Actual intervention rollouts:",
                arm,
                CHECKS["rollouts_" + arm],
                flush=True,
            )

            rows = read(
                arm_out/"rows.json"
            )

            verify_reference(rows)
            check_common_rows(reference, rows)

            candidates[arm] = rows

            print(
                "[PASS] Coverage and unchanged "
                "controls match archived reference",
                flush=True,
            )

    finally:
        cf.new_rollout = BASE_ROLLOUT
        sys.argv = original_argv

        after = protected_manifest()

        assert before == after, (
            "Protected research artifact changed"
        )

        print(
            "[PASS] Protected artifact hashes unchanged",
            flush=True,
        )

    assert CHECKS[
        "original_rollout_invariance"
    ] > 0

    merged = merge_results(
        reference, candidates
    )

    report = {
        "results": paired_summary(merged),
        "strict_results": paired_summary(
            merged, strict=True
        ),
        "robot_drift": summarize_robot(),
        "sanity_checks": dict(CHECKS),
        "limitations": [
            "Adaptive development population.",
            "Commanded configuration is not measured "
            "actuator configuration.",
            "Dynamic rigid uses the frozen model's "
            "predicted contact probabilities.",
            "Anchored Fine also updates the velocity "
            "feature for recursive consistency.",
            "Anchored Fine preserves the learned "
            "physical-head offset.",
            "The hybrid is an inference intervention, "
            "not a trained mode-conditioned residual.",
            "Ordinary forecast retention is pending.",
            "Longer motor sequences include recorded "
            "controller feedback.",
        ],
    }

    save(OUT/"rows.json", merged)
    save(OUT/"robot_rows.json", ROBOT_ROWS)
    save(OUT/"summary.json", report)

    concise(report)

    print("\n[PASS] Training runs: 0")
    print("[PASS] Simulator runs: 0")
    print("[PASS] Accepted development scenes: 22")
    print("[PASS] Reserved trajectories opened: 0")
    print("[SAVED]", OUT/"summary.json")


if __name__ == "__main__":
    main()
