"""Offline support-state labels at completed placement boundaries.

The executing planner/controller never receives fork outcomes.
All physical labels are for offline training and evaluation.
"""
import ast
import json
import os
from pathlib import Path

import numpy as np

from experiments.candidate_audit.two_phase import snapshot, restore
from experiments.phase_world_model import four_object_mpc as m


seed = int(os.environ["ROBO_COLLECTION_SEED"])
first_id = int(os.environ["ROBO_FORCE_FIRST_OBJECT"])

root = Path(
    os.environ.get(
        "ROBO_SUPPORT_COLLECTION_ROOT",
        "experiments/phase_world_model/learning_data/"
        "support_transition_collection",
    )
)
root.mkdir(parents=True, exist_ok=True)

run_dir = root / "all_attempts" / f"first_{first_id}"
audit_file = run_dir / f"support_audit_{seed}.json"

original_execute = m.execute_layer
audits = []


def supported_ids(outcome):
    raw = outcome["scored_objects"]
    ids = ast.literal_eval(raw) if isinstance(raw, str) else raw
    return sorted(int(x) for x in ids)


def audited_execute(sim, choice, layer, **kwargs):
    record = original_execute(
        sim, choice, layer, **kwargs
    )

    # Audit ALL attempted actions, including failed phases.
    # A non-running simulator cannot safely be forked here.
    if sim.status != "running":
        audits.append({
            "scene": seed,
            "forced_first_object": first_id,
            "layer": int(layer),
            "attempted_object_id": int(choice["object_id"]),
            "step": int(sim.elapsed_steps),
            "valid": False,
            "skip_reason": "simulator_not_running",
            "sim_status": str(sim.status),
            "controller_failure": record.get("failure"),
            "pickup_completed": bool(record.get("pickup")),
            "transport_completed": bool(record.get("transport")),
            "placement_completed": bool(record.get("placement")),
            "withdrawal_completed": bool(record.get("withdrawal")),
        })
        return record

    snap = snapshot(sim)
    step_before = int(sim.elapsed_steps)

    outcome = None
    error = None

    try:
        outcome = m.finalize(sim)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        restore(sim, snap)

    restored = snapshot(sim)
    state_error = float(np.max(np.abs(
        restored["state"] - snap["state"]
    )))
    target_error = float(np.max(np.abs(
        restored["targets"] - snap["targets"]
    )))

    if (
        state_error > 1e-7
        or target_error > 1e-9
        or int(sim.elapsed_steps) != step_before
        or sim.status != snap["status"]
    ):
        raise RuntimeError(
            "Passive support audit changed simulator state: "
            f"state={state_error}, targets={target_error}"
        )

    entry = {
        "scene": seed,
        "forced_first_object": first_id,
        "layer": int(layer),
        "attempted_object_id": int(choice["object_id"]),
        "step": step_before,
        "pickup_completed": bool(record.get("pickup")),
        "transport_completed": bool(record.get("transport")),
        "placement_completed": bool(record.get("placement")),
        "withdrawal_completed": bool(record.get("withdrawal")),
        "controller_failure": record.get("failure"),
        "transport_reason": record.get("transport_reason"),
        "placement_reason": record.get("placement_reason"),
        "phase_steps": record.get("phase_steps", {}),
        "physical_label_type": "hands_off_if_stop_now",
        "valid": outcome is not None,
        "error": error,
        "supported_ids_if_stopped": (
            supported_ids(outcome)
            if outcome is not None else None
        ),
        "stable_height_m_if_stopped": (
            outcome["final_stable_height_m"]
            if outcome is not None else None
        ),
    }

    audits.append(entry)

    print(
        "[SUPPORT AUDIT]",
        f"layer={layer}",
        f"object={choice['object_id']}",
        f"step={step_before}",
        f"supported={entry['supported_ids_if_stopped']}",
        f"height_cm="
        f"{100*entry['stable_height_m_if_stopped']:.3f}"
        if outcome is not None else "height=unavailable",
        f"restore_error={state_error:.2e}",
        flush=True,
    )

    return record


m.execute_layer = audited_execute
m.OUT = run_dir

run_error = None

try:
    m.run(seed, m.training_examples())
except Exception as exc:
    message = str(exc)

    if (
        isinstance(exc, RuntimeError)
        and "Forced object" in message
        and "is not available" in message
    ):
        run_error = "SKIPPED_UNAVAILABLE_OBJECT: " + message
        print("[SKIPPED]", run_error, flush=True)
    else:
        run_error = f"{type(exc).__name__}: {exc}"
finally:
    run_dir.mkdir(parents=True, exist_ok=True)

    episode_path = run_dir / f"scene_{seed}.json"
    episode = (
        json.loads(episode_path.read_text())
        if episode_path.exists() else {}
    )

    audit_file.write_text(json.dumps({
        "scene": seed,
        "forced_first_object": first_id,
        "label_type": "counterfactual_hands_off_support",
        "transitions": audits,
        "original_episode_finalized_outcome":
            episode.get("finalized_outcome"),
        "original_episode_final_step":
            episode.get("final_step"),
        "run_error": run_error,
    }, indent=2))

    print("[AUDIT SAVED]", audit_file, flush=True)

if run_error and not run_error.startswith(
    "SKIPPED_UNAVAILABLE_OBJECT:"
):
    raise RuntimeError(run_error)
