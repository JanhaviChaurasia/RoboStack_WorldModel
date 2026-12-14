import contextlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import expanded_hrwm_live_v9 as r

live = r.live
h = live.h

OUT = Path(
    "experiments/contact_tdmpc/runs/"
    "egl_local_objective_audit_v1"
)

N = 8


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(
        data, indent=2, allow_nan=False
    ))
    tmp.replace(path)


def quiet(fn, *args):
    with open(os.devnull, "w") as sink:
        with contextlib.redirect_stdout(sink):
            return fn(*args)


def outcome(branch, k, prefix):

    t = branch["macro_transitions"][k]

    rec = live.v.make_record(t)

    duration = float(rec["duration"])

    assert 0 <= duration <= 1.01

    local = (
        max(prefix, float(t["local_peak"]))
        + .1 * float(t["endpoint_count"])
        - .02 * duration
    )

    result = branch["result"]

    return dict(
        local_utility=float(local),
        local_peak=int(t["local_peak"]),
        endpoint_count=int(t["endpoint_count"]),
        duration_ticks=int(t["duration_ticks"]),
        peak=int(result["max_placed"]),
        final=int(result["final_count"]),
        endpoint_reason=t["endpoint_reason"],
    )


def group(seed, nominal, k, models):

    event = nominal["events"][k]

    candidates = event["candidates"]

    if len(candidates) < 2:
        return None

    b = event["belief"]

    scores, members = live.ensemble_scores(
        models, b, candidates, 1, r.DEVICE
    )

    prefix = len(b["stable"])

    outcomes = []

    for i, target in enumerate(candidates):

        branch = (
            nominal if i == 0 else
            quiet(
                h.run, seed,
                i if k == 0 else 0,
                i if k == 1 else 0,
            )
        )

        actual = branch["events"][k]

        for key in (
            "step", "belief", "candidates",
            "generated_prefix",
            "physics_frame_prefix",
            "rgb_frame_prefix",
        ):
            assert actual[key] == event[key], (
                seed, k, i, key
            )

        assert int(actual["goal"]["object"]) == target

        row = outcome(branch, k, prefix)

        row.update(
            object=int(target),
            predicted_utility=float(scores[i]),
            per_model=members[:, i].tolist(),
        )

        outcomes.append(row)

    local = np.asarray([
        a["local_utility"] for a in outcomes
    ])

    learned = int(live.p.pick(scores))
    oracle_local = int(live.p.pick(local))

    oracle_episode = max(
        range(len(outcomes)),
        key=lambda i: (
            outcomes[i]["peak"],
            outcomes[i]["final"],
        )
    )

    correct = total = 0

    for i in range(len(outcomes)):
        for j in range(i+1, len(outcomes)):

            truth = local[i] - local[j]

            if abs(truth) <= 1e-6:
                continue

            predicted = scores[i] - scores[j]

            total += 1
            correct += int(truth * predicted > 0)

    return dict(
        seed=seed,
        decision=k,
        step=event["step"],
        stable=b["stable"],
        outcomes=outcomes,
        selected={
            "nominal": 0,
            "learned_d1": learned,
            "local_oracle": oracle_local,
            "episode_oracle": oracle_episode,
        },
        correct_pairs=correct,
        informative_pairs=total,
    )


def summary(groups):

    result = {}

    for label, k in (
        ("root", 0),
        ("child", 1),
        ("combined", None),
    ):

        rows = [
            x for x in groups
            if k is None or x["decision"] == k
        ]

        if not rows:
            continue

        total = sum(
            x["informative_pairs"] for x in rows
        )

        report = dict(
            groups=len(rows),
            pairwise_local_accuracy=(
                sum(x["correct_pairs"] for x in rows)
                / total if total else None
            ),
        )

        for strategy in (
            "nominal", "learned_d1",
            "local_oracle", "episode_oracle",
        ):

            chosen = [
                x["outcomes"][x["selected"][strategy]]
                for x in rows
            ]

            nominal = [
                x["outcomes"][0] for x in rows
            ]

            report[strategy] = {
                key: float(np.mean([
                    a[key] for a in chosen
                ]))
                for key in (
                    "local_utility", "peak", "final"
                )
            }

            report[strategy]["peak_gain"] = float(
                np.mean([
                    a["peak"] - b["peak"]
                    for a, b in zip(chosen, nominal)
                ])
            )

            report[strategy]["final_gain"] = float(
                np.mean([
                    a["final"] - b["final"]
                    for a, b in zip(chosen, nominal)
                ])
            )

        result[label] = report

    return result


def main():

    torch.set_num_threads(1)

    lp = r.read(r.OUT / "protocol.json")
    tp = r.read(r.v9.RESULT / "protocol.json")

    official = r.read(Path(
        "experiments/contact_tdmpc/runs/"
        "official_expanded_hrwm_d1_v9_final/"
        "protocol.json"
    ))

    hashes = dict(lp["source_hashes"])
    hashes[str(Path(__file__))] = r.sha(__file__)

    r.verify(hashes)

    seeds = sorted(map(
        int, tp["validation_scenes"]
    ))

    assert not set(seeds) & set(official["seeds"])
    assert not set(seeds) & set(lp["seeds"])

    for train in tp["arms"].values():
        assert not set(seeds) & set(train)

    rng = np.random.default_rng(2026121312)

    seeds = rng.permutation(seeds).tolist()

    OUT.mkdir(parents=True, exist_ok=True)

    protocol = dict(
        seeds=seeds,
        target_eligible_scenes=N,
        renderer="egl",
        source_hashes=hashes,
        training=False,
        official_scenes_used=0,
    )

    path = OUT / "protocol.json"

    if path.exists():
        assert r.read(path) == protocol
    else:
        assert not any(OUT.iterdir())
        save(path, protocol)

    h.wm.load_components()
    original, models = r.load_models()

    all_groups = []
    eligible = 0

    try:

        for seed in seeds:

            path = OUT / f"{seed}.json"

            if path.exists():

                groups = r.read(path)["groups"]

            else:

                # Screen using the unchanged live harness.
                screen = quiet(
                    r.run_one, seed, "nominal",
                    original, models
                )

                if not screen["decisions"]:

                    groups = []

                else:

                    nominal = quiet(h.run, seed, 0, 0)

                    assert (
                        nominal["executed_action_sha256"]
                        == screen["action_sha256"]
                    )

                    groups = []

                    for k in range(
                        min(2, len(nominal["events"]))
                    ):

                        with torch.inference_mode():

                            a = group(
                                seed, nominal, k, models
                            )

                        if a is not None:
                            groups.append(a)

                save(path, dict(
                    seed=seed,
                    groups=groups,
                ))

            if groups:
                eligible += 1
                all_groups.extend(groups)

            print(
                "[SCENE]", seed,
                "groups", len(groups),
                "eligible", eligible, "/", N,
                flush=True,
            )

            report = summary(all_groups)

            save(
                OUT / "summary.json",
                dict(
                    complete=eligible == N,
                    eligible_scenes=eligible,
                    results=report,
                )
            )

            print(
                "[SUMMARY]", json.dumps(report),
                flush=True,
            )

            if eligible == N:
                break

        assert eligible == N

        print("\n========== FINAL OBJECTIVE AUDIT ==========")
        print(json.dumps(report, indent=2))

    finally:
        r.verify(hashes)
        print("[PASS] Inherited artifacts unchanged")


if __name__ == "__main__":
    main()
