"""Physical stacking positive control using existing calibrated primitives.

Privileged-state controller: engineering validation only.
Not the final RGB-only planner.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cube_pick.varied_boxes import VariedBoxEnv
from assignment.training.data.scripted import ScriptedStackPolicy


def run(scene, recovery, time_limit):
    env = VariedBoxEnv(
        seed=scene,
        resolution=128,
        time_limit=time_limit,
    )

    # Two recovery attempts after the first unsuccessful attempt
    # are the intended three-attempt limit per object.
    # Inspect event logs to verify the exact attempt accounting.
    policy = ScriptedStackPolicy(
        env,
        mode="nominal",
        seed=scene,
        recovery=recovery,
        max_retries=12,
        max_object_retries=2,
    )

    geometry = [
        {
            "object": i,
            "width": float(spec.size[0]),
            "depth": float(spec.size[1]),
            "height": float(spec.size[2]),
            "area": float(spec.size[0] * spec.size[1]),
        }
        for i, spec in enumerate(env.config.objects)
    ]

    initial_order = list(map(int, policy.order))
    steps = 0
    labels = []
    placement_events = []
    last_count = 0

    try:
        while env.status != "done":
            if env.status == "running":
                action, label = policy.action(env, env.elapsed_steps)

                if action is None:
                    env.stop("agent_stop")
                    continue

                action = np.asarray(action, dtype=np.float32)

                assert action.shape == (25,), action.shape
                assert np.isfinite(action).all()
                assert np.max(np.abs(action)) <= 1.00001

                env.step(action)
                steps += 1

                labels.append(label)

                score = env.score()
                count = int(score["object_count"])

                if count != last_count:
                    placement_events.append({
                        "step": steps,
                        "previous": last_count,
                        "new": count,
                        "height_m": float(score["height_m"]),
                    })
                    print(
                        f"[STACK] scene={scene} step={steps} "
                        f"count={last_count}->{count} "
                        f"height={score['height_m']:.3f}",
                        flush=True,
                    )
                    last_count = count

            elif env.status == "finalizing":
                env.finalize_step()

            else:
                raise RuntimeError(
                    f"Unexpected simulator status: {env.status}"
                )

        outcome = env.outcome()

        result = {
            "scene": scene,
            "recovery": recovery,
            "geometry": geometry,
            "initial_order": initial_order,
            "control_steps": steps,
            "events": policy.events,
            "placement_events": placement_events,
            "outcome": outcome,
        }

        print(
            f"[RESULT] scene={scene} "
            f"recovery={recovery} "
            f"initial_order={initial_order} "
            f"final_boxes={outcome['scored_object_count']} "
            f"final_height={outcome['final_stable_height_m']:.3f} "
            f"park={outcome.get('park_reached')}",
            flush=True,
        )

        return result

    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenes",
        type=int,
        nargs="+",
        default=[100164, 100175, 100035],
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=180.0,
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/box_supervisor"),
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    results = []

    for scene in args.scenes:
        for recovery in (False, True):
            path = args.out / (
                f"scene{scene}_"
                f"{'recovery' if recovery else 'nominal'}.json"
            )

            if path.exists():
                result = json.loads(path.read_text())
                print(f"[SKIP] {path}", flush=True)
            else:
                result = run(scene, recovery, args.time_limit)
                path.write_text(json.dumps(result, indent=2))

            results.append(result)

    print("\n===== PHYSICAL CONTROLLER COMPARISON =====")
    print(
        f"{'Scene':>8} {'Mode':>10} "
        f"{'Final boxes':>12} {'Height cm':>11} "
        f"{'Recoveries':>11}"
    )

    for result in results:
        outcome = result["outcome"]
        recoveries = sum(
            e.get("phase") == "recovery"
            for e in result["events"]
        )

        print(
            f"{result['scene']:>8} "
            f"{'recovery' if result['recovery'] else 'nominal':>10} "
            f"{outcome['scored_object_count']:>12} "
            f"{100*outcome['final_stable_height_m']:>11.2f} "
            f"{recoveries:>11}"
        )


if __name__ == "__main__":
    main()
