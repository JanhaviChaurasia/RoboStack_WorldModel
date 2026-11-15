"""Diagnose action coverage and visual-world-model fidelity.

Privileged scripted controller generates reference trajectories ONLY.
Frozen policy and world model receive RGB latents and actions only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from assignment.training.data.scripted import ScriptedStackPolicy
from assignment.training.planning.evaluate import scene_goal_frames
from experiments.candidate_audit.two_phase import create_agent

ROOT = Path("experiments/planning_gap")
GOALS = "dataset/goals/scripted-val300-every80/goals.npz"
STRIDE = 5
HORIZON = 16

# Probe manipulation at several points rather than only episode ends.
PROBE_STEPS = [100, 200, 300, 400, 600, 900, 1200, 1450]


def collect(scene):
    path = ROOT / f"scripted_scene{scene}.npz"
    if path.exists():
        with np.load(path) as d:
            return (
                d["frames"].copy(),
                d["actions"].copy(),
                d["counts"].copy(),
            )

    env = VariedBoxEnv(seed=scene, resolution=128, time_limit=180.)
    policy = ScriptedStackPolicy(
        env, mode="nominal", seed=scene, recovery=False
    )

    frames, actions, counts = [], [], []
    try:
        while env.status == "running":
            if env.elapsed_steps % STRIDE != 0:
                raise RuntimeError("Unexpected action-block alignment")

            frames.append(
                np.concatenate(list(env.render()), axis=1)
            )
            counts.append(int(env.score()["object_count"]))

            block = []
            for _ in range(STRIDE):
                action, phase = policy.action(env, env.elapsed_steps)
                if action is None:
                    break
                block.append(np.asarray(action, np.float32))
                env.step(action)
                if env.status != "running":
                    break

            if len(block) != STRIDE:
                # Only complete 5-step blocks enter WM evaluation.
                frames.pop()
                counts.pop()
                break

            actions.append(np.stack(block))

        while env.status == "running":
            env.stop("agent_stop")

        while env.status == "finalizing":
            env.finalize_step()

        outcome = env.outcome()
        print(
            f"[EXPERT] scene={scene} "
            f"official_boxes={outcome['scored_object_count']} "
            f"official_height={outcome['final_stable_height_m']:.4f}",
            flush=True,
        )
    finally:
        env.close()

    frames = np.stack(frames).astype(np.uint8)
    actions = np.stack(actions).astype(np.float32)
    counts = np.asarray(counts, np.int32)

    assert len(frames) == len(actions) == len(counts)
    assert frames.shape[1:] == (128, 256, 3)
    assert actions.shape[1:] == (5, 25)

    np.savez_compressed(
        path, frames=frames, actions=actions, counts=counts
    )
    return frames, actions, counts


@torch.no_grad()
def encode(agent, frames):
    chunks = []
    for k in range(0, len(frames), 32):
        chunks.append(agent._encode(frames[k:k + 32]))
    return torch.cat(chunks)


@torch.no_grad()
def predict(agent, z, normalized_actions, j, future_actions):
    """Rollout from real context ending at block j."""
    c = min(agent.encoder.cfg.context, j + 1)
    past_frames = z[j-c+1:j+1][None]

    if c > 1:
        past_actions = normalized_actions[j-c+1:j]
        all_actions = torch.cat(
            [past_actions, future_actions], dim=0
        )
    else:
        all_actions = future_actions

    with agent._autocast():
        prediction = agent.encoder.rollout(
            past_frames,
            agent.encoder.action_encoder(all_actions[None]),
            len(future_actions),
        )

    return prediction[0, -1].float()


def normalized_actions(agent, actions):
    flat = actions.reshape(len(actions), -1)
    a = (flat - agent.a_mean) / agent.a_std
    return torch.from_numpy(a.astype(np.float32)).to(agent.device)


@torch.no_grad()
def diagnose_scene(agent, scene, candidates):
    frames, actions, counts = collect(scene)

    z = encode(agent, frames)
    a = normalized_actions(agent, actions)

    goal_frames, init_frame = scene_goal_frames(GOALS, scene)
    goals = encode(agent, np.asarray(goal_frames))
    initial = encode(agent, np.asarray(init_frame)[None])[0]
    prev = torch.cat([initial[None], goals[:-1]])
    gap = (goals-prev).square().sum(-1)

    goal_index = 0
    probes = []

    for step in PROBE_STEPS:
        j = step // STRIDE

        if j < 3 or j + HORIZON >= len(frames):
            continue

        # Reconstruct the monotonic baseline subgoal index
        # using all real preceding visual observations.
        goal_index = 0
        for k in range(j + 1):
            while (
                goal_index < len(goals) - 1
                and (z[k]-goals[goal_index]).square().sum()
                    < 0.25 * gap[goal_index]
            ):
                goal_index += 1

        expert_actions = a[j:j+HORIZON]

        predicted_1 = predict(
            agent, z, a, j, expert_actions[:1]
        )
        predicted_16 = predict(
            agent, z, a, j, expert_actions
        )

        actual_1 = z[j + 1]
        actual_16 = z[j + HORIZON]

        # Prediction error compared against the trivial
        # "nothing changes" prediction.
        error_1 = float(
            (predicted_1-actual_1).square().mean()
        )
        error_16 = float(
            (predicted_16-actual_16).square().mean()
        )
        persistence_1 = float(
            (z[j]-actual_1).square().mean()
        )
        persistence_16 = float(
            (z[j]-actual_16).square().mean()
        )

        # Sample diffusion proposals from the actual scripted
        # visual history, without privileged object state.
        pc = agent.policy.cfg.context
        history = (z[:j+1]-agent.z_mean) / agent.z_std
        context = history[max(0, j+1-pc):j+1]
        if len(context) < pc:
            context = torch.cat([
                context[:1].expand(pc-len(context), -1),
                context,
            ])

        rng = torch.Generator(device=agent.device)
        rng.manual_seed(scene * 10000 + step)

        proposals = agent.policy.sample(
            context[None].expand(candidates, -1, -1),
            HORIZON,
            agent.n_steps,
            agent.lag,
            rng,
        ).float()

        # Compare normalized first-block actions.
        first_errors = (
            proposals[:, 0] - expert_actions[0]
        ).square().mean(-1)

        # This describes action-space coverage, not success
        # probability of executing the candidate.
        nearest = float(first_errors.min())
        median = float(first_errors.median())

        # Does a complete 16-block proposal resemble the
        # expert's full 80-step action sequence?
        trajectory_errors = (
            proposals - expert_actions[None]
        ).square().mean(dim=(1, 2))
        nearest_trajectory = float(trajectory_errors.min())
        median_trajectory = float(trajectory_errors.median())

        # Does the world model's goal objective favor the
        # successful expert continuation over sampled options?
        goal = goals[goal_index]
        expert_goal_cost = float(
            (predicted_16 - goal).square().sum()
        )

        actual_expert_goal_cost = float(
            (actual_16 - goal).square().sum()
        )
        current_goal_cost = float(
            (z[j] - goal).square().sum()
        )

        c = min(agent.encoder.cfg.context, j + 1)
        past_frames = z[j-c+1:j+1][None].expand(
            candidates, -1, -1
        )

        if c > 1:
            past = a[j-c+1:j][None].expand(
                candidates, -1, -1
            )
            rollout_actions = torch.cat(
                [past, proposals], dim=1
            )
        else:
            rollout_actions = proposals

        with agent._autocast():
            imagined = agent.encoder.rollout(
                past_frames,
                agent.encoder.action_encoder(rollout_actions),
                HORIZON,
            )

        candidate_costs = (
            imagined[:, -1].float() - goal
        ).square().sum(-1)

        fraction_better = float(
            (candidate_costs < expert_goal_cost).float().mean()
        )

        record = {
            "scene": scene,
            "step": step,
            "goal_index": goal_index,
            "stable_count_at_start": int(counts[j]),
            "stable_count_after_80_steps": int(
                counts[j+HORIZON]
            ),
            "wm_mse_1block": error_1,
            "wm_mse_16blocks": error_16,
            "persistence_mse_1block": persistence_1,
            "persistence_mse_16blocks": persistence_16,
            "nearest_policy_first_block_mse": nearest,
            "median_policy_first_block_mse": median,
            "nearest_policy_trajectory_mse": nearest_trajectory,
            "median_policy_trajectory_mse": median_trajectory,
            "current_goal_cost": current_goal_cost,
            "actual_expert_goal_cost": actual_expert_goal_cost,
            "expert_predicted_goal_cost": expert_goal_cost,
            "best_candidate_goal_cost": float(
                candidate_costs.min()
            ),
            "fraction_candidates_ranked_above_expert":
                fraction_better,
        }
        probes.append(record)

        print(
            f"[PROBE] scene={scene} step={step} "
            f"goal={goal_index} count={counts[j]} "
            f"WM16={error_16:.5f} "
            f"persist16={persistence_16:.5f} "
            f"first_action_MSE={nearest:.4f} "
            f"candidates_better_goal={fraction_better:.2f}",
            flush=True,
        )

    return probes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenes", nargs="+", type=int,
        default=[100035, 100164, 100175],
    )
    parser.add_argument("--candidates", type=int, default=16)
    args = parser.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    agent = create_agent()
    agent.policy.eval()
    agent.encoder.eval()

    results = []

    for scene in args.scenes:
        results.extend(
            diagnose_scene(agent, scene, args.candidates)
        )

    output = ROOT / "diagnostics.json"
    output.write_text(json.dumps(results, indent=2))

    print("\n===== SUMMARY =====")
    print("Probes:", len(results))

    for key in (
        "wm_mse_1block",
        "persistence_mse_1block",
        "wm_mse_16blocks",
        "persistence_mse_16blocks",
        "nearest_policy_first_block_mse",
        "median_policy_first_block_mse",
        "fraction_candidates_ranked_above_expert",
    ):
        values = [r[key] for r in results]
        print(f"{key}: {np.mean(values):.6f}")

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
