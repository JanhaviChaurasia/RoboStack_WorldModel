"""Read-only audit of RGB-aligned physical support collection."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "support_transition_collection/all_attempts"
)

scenes = range(100290, 100300)
counts = Counter()
errors = []
records = []

for scene in scenes:
    for first in range(4):
        branch = ROOT / f"first_{first}"
        ep_path = branch / f"scene_{scene}.json"
        audit_path = branch / f"support_audit_{scene}.json"
        rgb_dir = branch / "decision_rgb" / f"scene_{scene}"

        if not ep_path.exists() or not audit_path.exists():
            errors.append(f"{scene}/{first}: missing JSON")
            continue

        ep = json.loads(ep_path.read_text())
        audit = json.loads(audit_path.read_text())

        if audit.get("run_error") is not None:
            errors.append(
                f"{scene}/{first}: {audit['run_error']}"
            )

        decisions = ep["decisions"]
        layers = ep["layers"]
        transitions = audit["transitions"]
        rgb_files = list(rgb_dir.glob("*.npz"))

        if not (
            len(decisions) >= len(layers)
            == len(transitions)
        ):
            errors.append(
                f"{scene}/{first}: count mismatch "
                f"d={len(decisions)} "
                f"l={len(layers)} "
                f"t={len(transitions)}"
            )

        if len(rgb_files) != len(decisions):
            errors.append(
                f"{scene}/{first}: RGB count mismatch"
            )

        for i, decision in enumerate(decisions, 1):
            obj = int(decision["chosen_id"])
            step = int(decision["step"])
            path = rgb_dir / (
                f"decision_layer{i}_step{step}_object{obj}.npz"
            )

            if not path.exists():
                errors.append(f"Missing: {path}")
                continue

            try:
                with np.load(path, allow_pickle=False) as d:
                    rgb = d["rgb"]
                    metadata = json.loads(d["metadata"].item())

                assert rgb.shape == (128, 256, 3)
                assert metadata["scene"] == scene
                assert metadata["layer"] == i
                assert metadata["chosen_id"] == obj
                assert metadata["step"] == step
                assert metadata["candidate_observations"] == (
                    decision["candidate_observations"]
                )
                assert metadata["rgb_sha256"] == (
                    hashlib.sha256(rgb.tobytes()).hexdigest()
                )
            except Exception as exc:
                errors.append(
                    f"{scene}/{first}/decision{i}: "
                    f"{type(exc).__name__}: {exc}"
                )

            if i > len(layers):
                counts["unexecuted_decisions"] += 1

        for i, (layer, trans) in enumerate(
            zip(layers, transitions)
        ):
            if i >= len(decisions):
                errors.append(
                    f"{scene}/{first}: action without decision"
                )
                continue

            chosen = int(decisions[i]["chosen_id"])

            if not (
                chosen == int(layer["object_id"])
                == int(trans["attempted_object_id"])
            ):
                errors.append(
                    f"{scene}/{first}/layer{i+1}: object mismatch"
                )

            counts["executed_attempts"] += 1

            if trans.get("valid", False):
                counts["valid_physical_labels"] += 1
            else:
                counts["invalid_physical_labels"] += 1

        outcome = ep.get("finalized_outcome")
        height = (
            100 * float(outcome["final_stable_height_m"])
            if isinstance(outcome, dict)
            and "final_stable_height_m" in outcome
            else None
        )

        records.append({
            "scene": scene,
            "first": first,
            "height_cm": height,
            "failure": ep.get("failure"),
            "decisions": len(decisions),
            "attempts": len(layers),
            "valid_labels": sum(
                bool(t.get("valid", False))
                for t in transitions
            ),
        })

        counts["branches"] += 1

print("========== COLLECTION SUMMARY ==========")
print("Scenes:", len(set(r["scene"] for r in records)))

for key, value in sorted(counts.items()):
    print(f"{key}: {value}")

print("\n========== FINAL HEIGHTS (CM) ==========")
for scene in scenes:
    values = {
        r["first"]: (
            round(r["height_cm"], 3)
            if r["height_cm"] is not None
            else None
        )
        for r in records if r["scene"] == scene
    }
    print(scene, values)

print("\n========== MISSING FINAL SCORES ==========")
for r in records:
    if r["height_cm"] is None:
        print(r)

print("\n========== DATA ERRORS ==========")
for error in errors:
    print("ERROR:", error)

print("Total errors:", len(errors))

if errors:
    raise SystemExit(1)

print("\nCOLLECTION AUDIT PASSED")
