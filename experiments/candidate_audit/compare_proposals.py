"""Physical comparison of independent sampling vs frozen-flow refinement.

Each saved decision state gets:
  baseline: 16 original diffusion proposals
  independent: 16 additional independently sampled proposals
  refined: 16 partially re-noised original proposals

All candidates are executed open-loop from the same MuJoCo state.
No privileged state is used to generate or select proposals.
Privileged scores are used only for the physical oracle analysis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import (
    create_agent, reconstruct, restore,
)
from experiments.candidate_audit.flow_refinement import refine_actions


ROOT = Path("experiments/visual_critic/candidate_training")
OUTPUT = Path("experiments/candidate_audit/proposal_comparison")
OUTPUT.mkdir(parents=True, exist_ok=True)


def normalized_context(agent, rec, batch):
    history = torch.as_tensor(
        rec["policy_history"],
        device=agent.device,
        dtype=torch.float32,
    )

    if history.ndim == 3:
        assert history.shape[0] == 1
        history = history[0]

    assert history.ndim == 2
    assert history.shape[1] == len(agent.z_mean)

    c = agent.policy.cfg.context
    history = history[-c:]

    padded = torch.cat(
        [history[:1].expand(c - len(history), -1), history],
        dim=0,
    )

    return padded[None].expand(batch, -1, -1)


def denormalize(agent, actions):
    raw = (
        actions.float().cpu().numpy() * agent.a_std
        + agent.a_mean
    )

    raw = np.clip(raw, -1, 1).astype(np.float32)

    return raw.reshape(len(raw), 16, 5, 25)


@torch.no_grad()
def generate_pools(agent, rec, noise_level):
    # Restore the original policy sampler state.
    agent.generator.set_state(rec["generator_state"])

    ctx = normalized_context(agent, rec, 16)

    original = agent.policy.sample(
        ctx,
        steps=16,
        n_steps=agent.n_steps,
        lag=agent.lag,
        generator=agent.generator,
    )

    # Additional independent samples, from the same context.
    independent = agent.policy.sample(
        ctx,
        steps=16,
        n_steps=agent.n_steps,
        lag=agent.lag,
        generator=agent.generator,
    )

    # Re-noise and denoise the original 16 trajectories.
    refined = refine_actions(
        agent.policy,
        ctx,
        original,
        noise_level=noise_level,
        n_steps=agent.n_steps,
        generator=agent.generator,
    )

    pools = {
        "original": denormalize(agent, original),
        "independent": denormalize(agent, independent),
        "refined": denormalize(agent, refined),
    }

    return pools


def rollout(sim, snapshot, actions):
    restore(sim, snapshot)

    initial = sim.score(window=31)
    initial_count = int(initial["object_count"])
    initial_height = float(initial["height_m"])

    peak_count = initial_count
    peak_height = initial_height

    # Each proposal contains 16 blocks of 5 environment actions.
    for block in actions:
        for action in block:
            if sim.status != "running":
                raise RuntimeError(
                    f"Candidate terminated early: {sim.status}"
                )
            sim.step(action)

        score = sim.score(window=31)
        peak_count = max(
            peak_count, int(score["object_count"])
        )
        peak_height = max(
            peak_height, float(score["height_m"])
        )

    score = sim.score(window=31)

    return {
        "final_count": int(score["object_count"]),
        "final_height_m": float(score["height_m"]),
        "peak_count": peak_count,
        "peak_height_m": peak_height,
        "initial_count": initial_count,
        "initial_height_m": initial_height,
    }


def evaluate_snapshot(agent, path, noise_level):
    rec = torch.load(
        path, map_location="cpu", weights_only=False
    )

    pools = generate_pools(agent, rec, noise_level)

    # Verify that the original diffusion proposals are identical
    # to those reconstructed by our established candidate audit.
    reconstructed, _, selected, error = reconstruct(agent, rec)

    reference = np.asarray(
        reconstructed.detach().cpu().numpy()
        if isinstance(reconstructed, torch.Tensor)
        else reconstructed,
    )

    assert reference.shape == pools["original"].shape, (
        reference.shape, pools["original"].shape
    )

    max_difference = float(
        np.max(np.abs(reference - pools["original"]))
    )

    assert max_difference < 2e-5, (
        f"Original candidate reproduction failed: "
        f"max difference={max_difference}"
    )

    sim = VariedBoxEnv(
        config=rec["config"],
        resolution=128,
    )

    result = {
        "scene": int(rec["scene"]),
        "step": int(rec["step"]),
        "selected_original": int(selected),
        "reconstruction_max_error": max_difference,
        "noise_level": noise_level,
        "pools": {},
    }

    try:
        for name, actions in pools.items():
            outcomes = [
                rollout(sim, rec["sim"], candidate)
                for candidate in actions
            ]
            result["pools"][name] = outcomes
    finally:
        sim.close()

    original = result["pools"]["original"]
    extra = result["pools"]["independent"]
    refined = result["pools"]["refined"]

    def best_count(rows):
        return max(x["peak_count"] for x in rows)

    def best_height(rows):
        return max(x["final_height_m"] for x in rows)

    baseline_count = best_count(original)
    independent_count = best_count(original + extra)
    refined_count = best_count(original + refined)

    baseline_height = best_height(original)
    independent_height = best_height(original + extra)
    refined_height = best_height(original + refined)

    print(
        f"scene={rec['scene']} step={rec['step']} "
        f"peak_oracle={baseline_count}/"
        f"{independent_count}/{refined_count} "
        f"height_oracle_cm="
        f"{100*baseline_height:.2f}/"
        f"{100*independent_height:.2f}/"
        f"{100*refined_height:.2f} "
        f"reconstruction_error={max_difference:.2e}",
        flush=True,
    )

    return result


def summarize(results):
    rows = []

    for r in results:
        original = r["pools"]["original"]
        independent = original + r["pools"]["independent"]
        refined = original + r["pools"]["refined"]

        rows.append({
            "baseline_peak": max(
                x["peak_count"] for x in original
            ),
            "independent_peak": max(
                x["peak_count"] for x in independent
            ),
            "refined_peak": max(
                x["peak_count"] for x in refined
            ),
            "baseline_height": max(
                x["final_height_m"] for x in original
            ),
            "independent_height": max(
                x["final_height_m"] for x in independent
            ),
            "refined_height": max(
                x["final_height_m"] for x in refined
            ),
        })

    print("\n===== PHYSICAL PROPOSAL ORACLE =====")
    print("Decision states:", len(rows))

    for metric in ("peak", "height"):
        b = np.array([
            r[f"baseline_{metric}"] for r in rows
        ])
        i = np.array([
            r[f"independent_{metric}"] for r in rows
        ])
        f = np.array([
            r[f"refined_{metric}"] for r in rows
        ])

        scale = 100 if metric == "height" else 1
        unit = "cm" if metric == "height" else "boxes"

        print(f"\n{metric.upper()} ({unit})")
        print("Baseline oracle mean:",
              round(float(scale*b.mean()), 4))
        print("32 independent oracle mean:",
              round(float(scale*i.mean()), 4))
        print("16 + refinement oracle mean:",
              round(float(scale*f.mean()), 4))

        print("Independent improves states:",
              int((i > b + 1e-6).sum()))
        print("Refinement improves states:",
              int((f > b + 1e-6).sum()))

        print("Refinement beats independent:",
              int((f > i + 1e-6).sum()))
        print("Independent beats refinement:",
              int((i > f + 1e-6).sum()))

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-level", type=float, default=0.35)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    files = sorted((ROOT / "snapshots").glob("*.pt"))
    assert len(files) == 24, (
        f"Expected 24 decision states; found {len(files)}"
    )

    if args.limit:
        files = files[:args.limit]

    torch.set_num_threads(1)
    agent = create_agent()

    results = []

    for path in files:
        out = OUTPUT / f"{path.stem}.json"

        if out.exists():
            result = json.loads(out.read_text())
            if result["noise_level"] == args.noise_level:
                results.append(result)
                print(f"[SKIP] {path.stem}", flush=True)
                continue

        result = evaluate_snapshot(
            agent, path, args.noise_level
        )

        out.write_text(json.dumps(result, indent=2))
        results.append(result)

    summary = summarize(results)

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )


if __name__ == "__main__":
    main()
