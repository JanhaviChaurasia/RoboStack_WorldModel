"""Passive, online-feasible JEPA transport comparison.

Propose candidate commands BEFORE executing them.
Never modifies the selected controller action.

Assumptions:
- 5 actions per transport iteration
- Constant desired wrist position within one block
- sim.targets advances according to action * action_scale

The last assumption is checked against executed actions.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.jepa import load_model


ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "jepa_physical_readout"
)

OUT = Path(
    "experiments/phase_world_model/learning_data/"
    "transport_jepa_shadow"
)


class TransportJEPAShadow:
    def __init__(self, controller):
        self.controller = controller
        self.sim = controller.sim
        self.target = int(controller.target)
        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.every = max(
            1,
            int(os.environ.get("ROBO_JEPA_SHADOW_EVERY", "4"))
        )

        self.model, info = load_model(
            "checkpoints/jepa/smwm-c3/model.pt",
            self.device,
        )

        self.mean = np.tile(
            np.asarray(info["action_mean"], np.float32), 5
        )
        self.std = np.tile(
            np.asarray(info["action_std"], np.float32), 5
        )

        with np.load(ROOT / "readout.npz") as f:
            self.readout = {
                k: f[k].copy()
                for k in f.files
            }

        self.frames = []
        self.blocks = []
        self.rows = []
        self.all_actions = []
        self.pending = None

        self.original_step = self.sim.step

        def traced_step(action):
            a = np.asarray(
                action, dtype=np.float32
            ).copy()
            result = self.original_step(action)
            self.all_actions.append(a)
            return result

        self.sim.step = traced_step

        assert self.mean.shape == self.std.shape == (125,)
        assert np.all(self.std > 0)

    def image(self):
        return np.ascontiguousarray(
            np.concatenate(
                self.sim.render()[:2],
                axis=1,
            ),
            dtype=np.uint8,
        )

    def proposal(self, wrist, error, distance, step, limit):
        """Generate the next five actuator commands without stepping."""
        desired = wrist.copy()
        desired[:2] += (
            error / distance * min(step, distance)
        )

        target = np.asarray(
            self.sim.targets,
            dtype=np.float64,
        ).copy()

        scale = np.asarray(
            self.sim.action_scale,
            dtype=np.float64,
        )

        fingers = np.asarray(
            self.controller.closed,
            dtype=np.float64,
        )

        desired_full = np.r_[desired, fingers]
        wrist_limits = np.r_[
            [limit, limit, .002],
            np.full(len(fingers), np.inf),
        ]

        actions = []

        for _ in range(5):
            delta = np.clip(
                desired_full - target,
                -wrist_limits,
                wrist_limits,
            )

            action = np.clip(
                delta / scale,
                -1,
                1,
            ).astype(np.float32)

            actions.append(action)

            # Nominal evolution of actuator targets;
            # checked later against executed actions.
            target += action.astype(np.float64) * scale

        return np.stack(actions)

    def predict(self, proposals):
        frames = np.stack(self.frames[-3:])
        history = np.stack(self.blocks[-2:])

        with torch.inference_mode():
            device = self.device

            context = self.model.encode(
                torch.from_numpy(frames[None]).to(device)
            ).float()

            raw = np.stack([
                np.concatenate(
                    [history, proposal[None]],
                    axis=0,
                ).reshape(3, 125)
                for proposal in proposals
            ])

            normalized = (
                raw - self.mean[None, None]
            ) / self.std[None, None]

            tensor = torch.from_numpy(
                np.ascontiguousarray(
                    normalized.astype(np.float32)
                )
            ).to(device)

            action_emb = self.model.action_encoder(tensor)

            forecast = self.model.rollout(
                context.expand(len(proposals), -1, -1),
                action_emb,
                1,
            ).float()[:, 0]

            delta_z = (
                forecast - context[:, -1]
            ).cpu().numpy()

        r = self.readout
        features = (
            delta_z - r["jepa_mean"]
        ) / r["jepa_scale"]

        delta_xyz = (
            features @ r["jepa_weights"]
            + r["jepa_target_mean"]
        ).reshape(-1, 4, 3)

        return delta_xyz[:, self.target]

    def begin_iteration(
        self, iteration, current, error, distance, wrist
    ):
        if not self.frames:
            self.frames.append(self.image())

        if self.pending is not None:
            raise RuntimeError("Unfinished shadow iteration")

        proposals = [
            self.proposal(
                wrist, error, distance, .01, .002
            ),
            self.proposal(
                wrist, error, distance, .015, .003
            ),
        ]

        forecasts = None

        if (
            len(self.frames) >= 3
            and len(self.blocks) >= 2
            and iteration % self.every == 0
        ):
            forecasts = self.predict(proposals)

        self.pending = {
            "iteration": int(iteration),
            "step": int(self.sim.elapsed_steps),
            "start_action": len(self.all_actions),
            "current_xyz": np.asarray(
                current, dtype=float
            ).tolist(),
            "goal_xy": np.asarray(
                self.controller.goal, dtype=float
            ).tolist(),
            "proposals": proposals,
            "forecasts": forecasts,
            "kinematic_deltas": [
                np.array([
                    *(
                        np.asarray(error, dtype=float)
                        / distance * min(step, distance)
                    ),
                    0.0,
                ])
                for step in (.01, .015)
            ],
        }

    def end_iteration(self, observed=None, residual=None):
        item = self.pending
        if item is None:
            raise RuntimeError("Missing pending iteration")

        executed = np.asarray(
            self.all_actions[item["start_action"]:],
            dtype=np.float32,
        )

        if executed.shape != (5, 25):
            raise RuntimeError(
                f"Expected executed (5,25), got {executed.shape}"
            )

        self.blocks.append(executed)
        self.frames.append(self.image())

        if item["forecasts"] is not None:
            conservative, fast = item["forecasts"]

            current = np.asarray(
                item["current_xyz"], dtype=float
            )
            goal = np.asarray(
                item["goal_xy"], dtype=float
            )

            predicted = [
                current + conservative,
                current + fast,
            ]

            goal_errors = [
                float(np.linalg.norm(p[:2] - goal))
                for p in predicted
            ]

            # Compare proposals with actual executed block.
            discrepancies = [
                float(np.max(
                    np.abs(executed - proposal)
                ))
                for proposal in item["proposals"]
            ]

            actual_profile = os.environ.get(
                "ROBO_TRANSPORT_PROFILE",
                "conservative",
            )

            chosen_index = (
                1 if actual_profile == "fast" else 0
            )

            row = {
                "step": item["step"],
                "iteration": item["iteration"],
                "profile_executed": actual_profile,
                "predicted_goal_error_cm": [
                    float(100 * x) for x in goal_errors
                ],
                "predicted_fast_advantage_cm": float(
                    100 * (goal_errors[0] - goal_errors[1])
                ),
                "proposal_vs_executed_max_abs": discrepancies,
                "executed_profile_proposal_error": (
                    discrepancies[chosen_index]
                ),
                "shadow_preference": (
                    "fast"
                    if goal_errors[1] < goal_errors[0]
                    else "conservative"
                ),
            }

            # Only the EXECUTED action has an observed
            # next state. We do not claim to know what
            # would have happened under the other profile.
            if observed is not None:
                observed = np.asarray(
                    observed, dtype=float
                )
                selected_delta = np.asarray(
                    item["forecasts"][chosen_index],
                    dtype=float,
                )

                measured_delta = (
                    observed - current
                )

                row["observed_delta_cm"] = (
                    100 * measured_delta
                ).tolist()

                row["predicted_executed_delta_cm"] = (
                    100 * selected_delta
                ).tolist()

                row["executed_prediction_error_cm"] = float(
                    100 * np.linalg.norm(
                        selected_delta - measured_delta
                    )
                )

                current_goal_error = float(
                    np.linalg.norm(
                        current[:2] - goal
                    )
                )

                observed_goal_error = float(
                    np.linalg.norm(
                        observed[:2] - goal
                    )
                )

                row["observed_progress_cm"] = float(
                    100 * (
                        current_goal_error
                        - observed_goal_error
                    )
                )

                row["predicted_progress_cm"] = float(
                    100 * (
                        current_goal_error
                        - goal_errors[chosen_index]
                    )
                )

                row["stereo_residual_mm"] = (
                    None if residual is None
                    else float(1000 * residual)
                )

                # Simple held-object kinematic prior:
                # object follows the commanded wrist XY move.
                # This prediction is available BEFORE execution.
                kinematic = np.asarray(
                    item["kinematic_deltas"][chosen_index],
                    dtype=float,
                )

                row["kinematic_predicted_delta_cm"] = (
                    100 * kinematic
                ).tolist()

                row["kinematic_xyz_error_cm"] = float(
                    100 * np.linalg.norm(
                        kinematic - measured_delta
                    )
                )

                kinematic_position = current + kinematic
                kinematic_goal_error = np.linalg.norm(
                    kinematic_position[:2] - goal
                )

                row["kinematic_progress_cm"] = float(
                    100 * (
                        current_goal_error
                        - kinematic_goal_error
                    )
                )

                print(
                    "[MODEL COMPARISON]",
                    f"step={item['step']}",
                    f"jepa_xyz_error_cm="
                    f"{row['executed_prediction_error_cm']:.4f}",
                    f"kinematic_xyz_error_cm="
                    f"{row['kinematic_xyz_error_cm']:.4f}",
                    flush=True,
                )
            else:
                row["observed_delta_cm"] = None
                row["predicted_executed_delta_cm"] = None
                row["executed_prediction_error_cm"] = None
                row["observed_progress_cm"] = None
                row["predicted_progress_cm"] = None
                row["stereo_residual_mm"] = None

            self.rows.append(row)

            if row["observed_progress_cm"] is not None:
                print(
                    "[JEPA MOTION]",
                    f"step={item['step']}",
                    f"pred_progress_cm="
                    f"{row['predicted_progress_cm']:+.4f}",
                    f"actual_progress_cm="
                    f"{row['observed_progress_cm']:+.4f}",
                    f"xyz_error_cm="
                    f"{row['executed_prediction_error_cm']:.4f}",
                    flush=True,
                )

            print(
                "[JEPA SHADOW]",
                f"step={item['step']}",
                f"pred_fast_adv_cm="
                f"{row['predicted_fast_advantage_cm']:+.4f}",
                f"preferred={row['shadow_preference']}",
                f"proposal_error="
                f"{row['executed_profile_proposal_error']:.6f}",
                flush=True,
            )

        self.pending = None

    def close(self):
        self.sim.step = self.original_step

        if self.pending is not None:
            print(
                "[JEPA SHADOW] Incomplete iteration discarded",
                flush=True,
            )

        OUT.mkdir(parents=True, exist_ok=True)

        path = OUT / (
            f"scene_step_{self.sim.elapsed_steps}_"
            f"target_{self.target}.json"
        )

        path.write_text(json.dumps({
            "target_id": self.target,
            "records": self.rows,
            "note": (
                "Shadow predictions only; no JEPA actions executed"
            ),
        }, indent=2))

        print(
            "[JEPA SHADOW SAVED]",
            path,
            f"predictions={len(self.rows)}",
            flush=True,
        )
