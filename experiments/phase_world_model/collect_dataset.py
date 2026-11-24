"""Generalized matched manipulation counterfactual collector.

Research-only offline simulator branching.

No controller redesign or learned-model training.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore
from experiments.world_model_transfer.prepare_two_box import find_target
from experiments.phase_world_model.collect_counterfactual import (
    run_branch
)


SOURCE_ROOT = Path(
    "experiments/world_model_transfer/scenes"
)

OUTPUT_ROOT = Path(
    "experiments/phase_world_model/counterfactual_dataset"
)


def load_json(path):
    return json.loads(path.read_text())


def discover_scene(seed):
    source = SOURCE_ROOT / str(seed) / "base_running.pt"

    if not source.exists():
        return {
            "scene": seed,
            "eligible": False,
            "reason": "missing_base_snapshot",
            "candidates": [],
        }

    rec = torch.load(
        source,
        map_location="cpu",
        weights_only=False,
    )

    config = replace(
        rec["config"],
        time_limit=180.0,
    )

    sim = VariedBoxEnv(
        config=config,
        resolution=128,
    )

    try:
        restore(sim, rec["sim"])

        initial_step = int(sim.elapsed_steps)
        base_id = int(rec["base_id"])

        if sim.status != "running" or initial_step >= 1800:
            return {
                "scene": seed,
                "eligible": False,
                "reason": "not_running_within_budget",
                "candidates": [],
            }

        goal = np.array(
            [sim.config.goal_x, sim.config.goal_y],
            dtype=float,
        )

        candidates = []
        seen_ids = set()

        remaining_colors = sorted({
            spec.material
            for i, spec in enumerate(sim.config.objects)
            if i != base_id
        })

        for color in remaining_colors:
            found = find_target(
                sim,
                exclude=(base_id,),
                preferred=(color,),
            )

            if found is None:
                continue

            idx, detected_color, xyz, residual = found
            idx = int(idx)

            if idx == base_id or idx in seen_ids:
                continue

            seen_ids.add(idx)
            spec = sim.config.objects[idx]

            xyz = np.asarray(xyz, dtype=float)

            candidates.append({
                "object_id": idx,
                "color": detected_color,
                "observed_xyz_m": xyz.tolist(),
                "stereo_residual_m": float(residual),
                "nominal_size_m": [
                    float(x) for x in spec.size
                ],
                "distance_to_goal_m": float(
                    np.linalg.norm(xyz[:2] - goal)
                ),
            })

        return {
            "scene": seed,
            "eligible": len(candidates) >= 2,
            "reason": (
                "paired_candidates_available"
                if len(candidates) >= 2
                else "fewer_than_two_detected_candidates"
            ),
            "initial_step": initial_step,
            "remaining_steps": 1800 - initial_step,
            "base_object_id": base_id,
            "goal_xy_m": goal.tolist(),
            "candidate_count": len(candidates),
            "candidates": candidates,
            "identity_association": (
                "RGB stereo with initial config position prior"
            ),
            "execution": "existing_rgb_manipulation_primitives",
        }

    finally:
        sim.close()


def baseline_choices(candidates):
    return {
        "shortest_distance": min(
            candidates,
            key=lambda x: x["distance_to_goal_m"],
        )["object_id"],
        "tallest_object": max(
            candidates,
            key=lambda x: x["nominal_size_m"][2],
        )["object_id"],
        "lowest_initial_stereo_residual": min(
            candidates,
            key=lambda x: x["stereo_residual_m"],
        )["object_id"],
    }


def collect_scene(info, root, force=False):
    seed = int(info["scene"])

    if not info["eligible"]:
        return info

    folder = root / f"scene{seed}"
    folder.mkdir(parents=True, exist_ok=True)

    results = []
    seen = set()

    # Every candidate uses the same initial simulator state.
    for candidate in info["candidates"]:
        color = candidate["color"]
        idx = int(candidate["object_id"])

        if idx in seen:
            raise RuntimeError("Duplicate candidate identity")
        seen.add(idx)

        result_path = folder / color / "result.json"

        if result_path.exists() and not force:
            result = load_json(result_path)

            # An older unlabeled result is not silently accepted
            # as a complete transition record.
            required = (
                "physical_initial",
                "physical_after_primitive",
                "physical_final",
            )

            if any(k not in result for k in required):
                raise RuntimeError(
                    f"Existing result lacks physical labels: "
                    f"{result_path}. Use a new output root."
                )

            print("[REUSE]", result_path, flush=True)

        else:
            if result_path.exists() and force:
                raise RuntimeError(
                    "Refusing to overwrite an existing "
                    "counterfactual result. "
                    "Use a fresh --out directory."
                )

            print(
                f"[BRANCH] scene={seed} "
                f"color={color} id={idx}",
                flush=True,
            )

            result = run_branch(
                seed,
                color,
                idx,
                root,
            )

        results.append(result)

    if len(results) < 2:
        raise RuntimeError("Expected at least two branches")

    initial_steps = {
        r["initial_step"] for r in results
    }
    initial_hashes = {
        r["initial_rgb_sha256"] for r in results
    }

    assert len(initial_steps) == 1
    assert len(initial_hashes) == 1

    available = {
        int(r["expected_object_id"]): r
        for r in results
    }

    oracle = max(
        results,
        key=lambda r: r["final_height_m"],
    )

    best_height = float(oracle["final_height_m"])

    baselines = {}

    for name, object_id in baseline_choices(
        info["candidates"]
    ).items():
        selected = available[object_id]

        baselines[name] = {
            "object_id": int(object_id),
            "final_height_m": float(
                selected["final_height_m"]
            ),
            "regret_m": float(
                best_height - selected["final_height_m"]
            ),
        }

    info = dict(info)
    info.update({
        "collected": True,
        "matched_initial_rgb_sha256": (
            next(iter(initial_hashes))
        ),
        "oracle_object_id": int(
            oracle["expected_object_id"]
        ),
        "oracle_height_m": best_height,
        "height_spread_m": float(
            max(r["final_height_m"] for r in results)
            - min(r["final_height_m"] for r in results)
        ),
        "baselines": baselines,
        "branches": [
            {
                "object_id": int(r["expected_object_id"]),
                "color": r["branch"],
                "final_height_m": float(
                    r["final_height_m"]
                ),
                "final_count": int(r["final_count"]),
                "duration_steps": int(
                    r["branch_control_steps"]
                ),
                "failure": r.get("failure"),
                "stop_reason": r["outcome"]["stop_reason"],
            }
            for r in results
        ],
    })

    (folder / "decision_record.json").write_text(
        json.dumps(info, indent=2)
    )

    print(
        f"[MATCHED] scene={seed} "
        f"branches={len(results)} "
        f"height_spread_cm={100*info['height_spread_m']:.2f}",
        flush=True
    )

    return info


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[100221, 100222, 100224, 100231],
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_ROOT,
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute matched simulator branches",
    )

    args = parser.parse_args()

    torch.set_num_threads(1)

    records = []

    for seed in args.seeds:
        print(
            f"\n========== DISCOVER {seed} ==========",
            flush=True
        )

        info = discover_scene(seed)

        print(
            "Eligible:", info["eligible"],
            "Candidates:", [
                (c["object_id"], c["color"])
                for c in info["candidates"]
            ],
            "Reason:", info["reason"],
            flush=True,
        )

        if args.execute and info["eligible"]:
            info = collect_scene(
                info,
                args.out,
            )

        records.append(info)

    eligible = sum(r["eligible"] for r in records)
    completed = sum(
        bool(r.get("collected", False))
        for r in records
    )

    print("\n========== DATASET SUMMARY ==========")
    print("Scenes inspected:", len(records))
    print("Eligible paired states:", eligible)
    print("Completed matched states:", completed)

    if args.execute:
        args.out.mkdir(parents=True, exist_ok=True)

        manifest = {
            "schema_version": 1,
            "experiment": "phase_object_choice_counterfactual",
            "official_control_budget_steps": 1800,
            "online_submission_compatible": False,
            "privileged_labels_are_offline_only": True,
            "records": records,
        }

        destination = args.out / "manifest.json"
        destination.write_text(
            json.dumps(manifest, indent=2)
        )

        print("[SAVED]", destination)


if __name__ == "__main__":
    main()
