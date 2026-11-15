"""Two-phase, non-interfering world-model candidate audit.

record: run original GoalPlanningAgent; save snapshots, never branch.
branch: after recording finishes, independently execute candidates.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from assignment.training.data.cache import STRIDE, RAW_ACTION_DIM
from assignment.training.data.recording import STATE_SPEC
from assignment.training.data.signals import row_lifted, tower
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.evaluate import scene_goal_frames
from cube_pick.varied_boxes import VariedBoxEnv

POLICY = "checkpoints/policy/df-smwm-c1-sigma04/policy.pt"
WM = "checkpoints/jepa/smwm-c3/model.pt"
GOALS = "dataset/goals/scripted-val300-every80/goals.npz"

DEFAULT_CASES = (
    "100035:250,550,1000",
    "100060:300,750,1100",
    "100085:100,300,700",
)


def create_agent():
    return GoalPlanningAgent(
        POLICY, device="cuda", world_model=WM,
        candidates=16, generate=16, execute=1, tau=.25
    )


def image(sim):
    return np.concatenate(list(sim.render()), axis=1)


def count(sim):
    row = sim.history[-1]
    members, height = tower(
        row,
        (sim.config.goal_x, sim.config.goal_y),
        sim.config.goal_half_width,
    )
    return int(members.sum()), float(height)


def snapshot(sim):
    state = np.empty(
        mujoco.mj_stateSize(sim.model, STATE_SPEC),
        dtype=np.float64,
    )
    mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)

    return {
        "state": state,
        "targets": sim.targets.copy(),
        "warmstart": sim.data.qacc_warmstart.copy(),
        "elapsed": sim.elapsed_steps,
        "status": sim.status,
        "stop_reason": sim.stop_reason,
        "finalization_steps": sim.finalization_steps,
        "history": copy.deepcopy(list(sim.history)),
    }


def restore(sim, snap):
    mujoco.mj_setState(
        sim.model, sim.data, snap["state"], STATE_SPEC
    )
    sim.targets = snap["targets"].copy()
    sim.data.ctrl[:] = sim.targets
    sim.elapsed_steps = snap["elapsed"]
    sim.status = snap["status"]
    sim.stop_reason = snap["stop_reason"]
    sim.finalization_steps = snap["finalization_steps"]

    sim.history.clear()
    sim.history.extend(copy.deepcopy(snap["history"]))

    mujoco.mj_forward(sim.model, sim.data)
    sim.data.qacc_warmstart[:] = snap["warmstart"]
    sim.data.warning.number[:] = 0


def parse_cases(items):
    cases = {}
    for item in items:
        scene, steps = item.split(":")
        scene = int(scene)
        selected = [int(x) for x in steps.split(",")]
        if any(x % STRIDE for x in selected):
            raise ValueError("Steps must be divisible by STRIDE=5")
        cases.setdefault(scene, set()).update(selected)
    return {scene: sorted(steps) for scene, steps in cases.items()}


def record_scene(agent, scene, selected_steps, out, horizon):
    goal_frames, init_frame = scene_goal_frames(GOALS, scene)
    agent.reset(goal_frames, init_frame, scene)

    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=horizon,
            terminate_on_ground=False,
        ),
        scene,
    )
    env.reset(("init", scene))
    env.env.resolution = 128

    peak = 0
    stages = []
    captured = []
    info = {}
    success = False

    try:
        for step in range(horizon):
            if step % STRIDE == 0:
                frame = image(env.env)
                audit = step in selected_steps

                if audit:
                    snap = snapshot(env.env)
                    generator_state = (
                        agent.generator.get_state().clone()
                    )
                    frame_hash = hashlib.sha256(
                        frame.tobytes()
                    ).hexdigest()

                block = agent.step(frame)

                if audit:
                    record = {
                        "scene": scene,
                        "step": step,
                        "config": copy.deepcopy(env.env.config),
                        "sim": snap,
                        "generator_state": generator_state,
                        "policy_history": torch.stack(
                            agent.history
                        ).detach().cpu(),
                        "goal": (
                            agent.goals[agent.index]
                            .detach().cpu()
                        ),
                        "goal_index": int(agent.index),
                        "num_goals": len(agent.goals),
                        "predicted_costs": (
                            agent.last_distance
                            .detach().float().cpu()
                        ),
                        "first_block": block.copy(),
                        "frame_sha256": frame_hash,
                        "initial_count": count(env.env)[0],
                    }
                    path = out / (
                        f"scene{scene}_step{step}.pt"
                    )
                    torch.save(record, path)
                    captured.append(step)
                    print(
                        f"[RECORD] scene={scene} step={step} "
                        f"goal={agent.index} "
                        f"selected={int(agent.last_distance.argmin())}",
                        flush=True,
                    )

            _, _, terminated, truncated, info = env.step(
                block[step % STRIDE]
            )
            peak = max(peak, int(info["placed"]))

            while len(stages) < info["placed"]:
                stages.append(step + 1)

            if terminated or truncated:
                success = bool(info["success"])
                break

        result = {
            "scene": scene,
            "peak": peak,
            "final": int(info.get("count", 0)),
            "success": success,
            "goal_index": int(agent.index),
            "steps": step + 1,
            "stage_steps": stages,
            "recorded_steps": captured,
        }
        print("[EPISODE]", json.dumps(result), flush=True)
        return result

    finally:
        env.close()


def record(args, cases):
    out = args.out / "snapshots"
    out.mkdir(parents=True, exist_ok=True)

    agent = create_agent()
    results = []

    for scene, steps in cases.items():
        results.append(
            record_scene(
                agent, scene, steps, out, args.horizon
            )
        )

    (args.out / "episodes.json").write_text(
        json.dumps(results, indent=2)
    )


@torch.no_grad()
def reconstruct(agent, record):
    generator = torch.Generator(
        device=agent.device
    )
    generator.set_state(record["generator_state"])

    history = record["policy_history"].to(agent.device)
    c = agent.policy.cfg.context

    pctx = (
        [history[0]] * (c - len(history))
        + list(history)
    )

    blocks = agent.policy.sample(
        torch.stack(pctx)[None].expand(
            agent.candidates, -1, -1
        ),
        agent.generate,
        agent.n_steps,
        agent.lag,
        generator,
    ).float().cpu().numpy()

    unbounded = blocks * agent.a_std + agent.a_mean

    clipped = np.clip(unbounded, -1, 1)

    raw = clipped.reshape(
        agent.candidates,
        agent.generate,
        STRIDE,
        RAW_ACTION_DIM,
    ).astype(np.float32)

    selected = int(
        record["predicted_costs"].argmin()
    )

    error = float(np.max(np.abs(
        raw[selected, 0] - record["first_block"]
    )))

    if error > 2e-5:
        raise RuntimeError(
            f"Candidate reconstruction mismatch: {error}"
        )

    fractions = (
        ((unbounded < -1) | (unbounded > 1))
        .mean(axis=(1, 2))
    )

    return raw, fractions, selected, error


@torch.no_grad()
def branch_one(agent, path, out):
    rec = torch.load(
        path, map_location="cpu", weights_only=False
    )

    raw, clipping, selected, reconstruction_error = (
        reconstruct(agent, rec)
    )

    sim = VariedBoxEnv(
        config=rec["config"], resolution=128
    )

    candidates = []
    final_frames = []
    initial_count = rec["initial_count"]

    try:
        restore(sim, rec["sim"])

        restored_count, _ = count(sim)
        restored_frame = image(sim)
        restored_hash = hashlib.sha256(
            restored_frame.tobytes()
        ).hexdigest()

        if restored_count != initial_count:
            raise RuntimeError(
                "Restored physical count differs from recorded count"
            )

        for i in range(len(raw)):
            restore(sim, rec["sim"])

            peak = initial_count
            lifted_steps = 0
            failed = None

            try:
                for actions in raw[i]:
                    for action in actions:
                        sim.step(action)
                        current_count, _ = count(sim)
                        peak = max(peak, current_count)
                        lifted_steps += int(
                            row_lifted(sim.history[-1]).any()
                        )

                final_count, final_height = count(sim)
                stable = sim.score(window=31)
                final_frames.append(image(sim))

            except Exception as exc:
                failed = str(exc)
                final_count = -1
                final_height = 0.
                stable = {
                    "height_m": 0.,
                    "object_count": 0,
                }
                final_frames.append(None)

            candidates.append({
                "id": i,
                "predicted_cost": float(
                    rec["predicted_costs"][i]
                ),
                "clipping_fraction": float(
                    clipping[i]
                ),
                "peak": int(peak),
                "final": int(final_count),
                "instant_height_m": float(final_height),
                "stable_count": int(
                    stable["object_count"]
                ),
                "stable_height_m": float(
                    stable["height_m"]
                ),
                "lifted_steps": lifted_steps,
                "error": failed,
            })

        valid_ids = [
            i for i, frame in enumerate(final_frames)
            if frame is not None
        ]

        if valid_ids:
            latent_chunks = []
            for j in range(0, len(valid_ids), 4):
                ids = valid_ids[j:j + 4]
                frames = np.stack(
                    [final_frames[i] for i in ids]
                )
                latent_chunks.append(
                    agent._encode(frames).float().cpu()
                )

            latents = torch.cat(latent_chunks)
            goal = rec["goal"].float()
            costs = (latents - goal).square().sum(-1)

            for i, value in zip(valid_ids, costs):
                candidates[i]["actual_cost"] = float(value)

            # Save real counterfactual endpoints for supervised
            # candidate-outcome critic training.
            # Privileged physical measurements are labels only.
            np.savez_compressed(
                out / f"scene{rec['scene']}_step{rec['step']}.npz",
                z=latents.numpy().astype(np.float32),
                candidate_id=np.asarray(valid_ids, np.int32),
                height=np.asarray([
                    candidates[i]["stable_height_m"]
                    for i in valid_ids
                ], np.float32),
                count=np.asarray([
                    candidates[i]["stable_count"]
                    for i in valid_ids
                ], np.int64),
                peak=np.asarray([
                    candidates[i]["peak"]
                    for i in valid_ids
                ], np.int64),
                goal_distance=np.asarray([
                    candidates[i]["predicted_cost"]
                    for i in valid_ids
                ], np.float32),
                scene=np.asarray(rec["scene"], np.int32),
                step=np.asarray(rec["step"], np.int32),
            )

        valid = [
            c for c in candidates
            if "actual_cost" in c
        ]

        actual_best = (
            min(valid, key=lambda c: c["actual_cost"])["id"]
            if valid else None
        )

        improving = sum(
            c["peak"] > initial_count for c in valid
        )

        result = {
            "scene": rec["scene"],
            "step": rec["step"],
            "goal_index": rec["goal_index"],
            "initial_count": initial_count,
            "selected": selected,
            "actual_latent_best": actual_best,
            "improving_candidates": improving,
            "frame_restore_match": (
                restored_hash == rec["frame_sha256"]
            ),
            "reconstruction_error": reconstruction_error,
            "candidates": candidates,
        }

        dest = out / (
            f"scene{rec['scene']}_step{rec['step']}.json"
        )
        dest.write_text(json.dumps(result, indent=2))

        print(
            f"[BRANCH] scene={rec['scene']} "
            f"step={rec['step']} "
            f"selected={selected} "
            f"actual_best={actual_best} "
            f"improving={improving}/{len(valid)} "
            f"frame_match={result['frame_restore_match']}",
            flush=True,
        )

        return result

    finally:
        sim.close()


def branch(args):
    paths = sorted(
        (args.out / "snapshots").glob(
            "scene*_step*.pt"
        )
    )

    if not paths:
        raise RuntimeError("No recorded snapshots found")

    dest = args.out / "branches"
    dest.mkdir(parents=True, exist_ok=True)

    agent = create_agent()

    for path in paths:
        branch_one(agent, path, dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase", choices=("record", "branch")
    )
    parser.add_argument(
        "--cases", nargs="+", default=DEFAULT_CASES
    )
    parser.add_argument(
        "--horizon", type=int, default=1795
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path(
            "experiments/candidate_audit/two_phase_results"
        )
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    if args.phase == "record":
        record(args, parse_cases(args.cases))
    else:
        branch(args)


if __name__ == "__main__":
    main()
