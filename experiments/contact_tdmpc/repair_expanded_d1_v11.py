"""Targeted repairs to expanded D1.

No retraining, architecture changes, new controller,
or modifications to inherited artifacts.
"""

import contextlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import expanded_hrwm_live_v9 as research
from . import expanded_hrwm_v9 as v9
from . import collect_balanced_v8 as v8
from . import continuation_hrwm_v10 as v10

from .dataset import scaling, read, sha, verify

live = research.live
h = live.h
p = live.p
v = live.v

ROOT = Path("experiments/contact_tdmpc")
OUT = ROOT / "runs/repair_expanded_d1_v11"

SEED = 2026121311
N_FRESH = 24

ARMS = (
    "nominal",
    "expanded_d1",
    "d1_recovery",
    "d1_progress",
    "d1_both",
)

REPAIRS = ARMS[2:]


def save(path, obj):
    v10.save(path, obj)


def quiet(fn, *args):
    with open(os.devnull, "w") as sink:
        with contextlib.redirect_stdout(sink):
            return fn(*args)


@torch.no_grad()
def forecast(models, belief, candidates):

    values, members = live.ensemble_scores(
        models,
        belief,
        candidates,
        1,
        research.DEVICE,
    )

    x, g = v.encode(belief)

    prefix = int(round(float(
        x[:, 12].sum()
    )))

    assert prefix == len(belief["stable"])

    rich = np.zeros((4, p.R), np.float32)
    extra = np.zeros(p.U, np.float32)

    progress = []
    expected_peak = []
    expected_count = []

    for model in models:

        z = p.predict(
            model, x, g, rich, extra,
            candidates, research.DEVICE,
        )

        w = np.asarray(z["w"])
        count = np.asarray(z["count"])
        peak = np.asarray(z["peak"])

        assert count.shape == (
            len(candidates), model.k, 5
        )

        assert peak.shape == count.shape

        np.testing.assert_allclose(
            w.sum(-1), 1., atol=1e-5
        )

        np.testing.assert_allclose(
            count.sum(-1), 1., atol=1e-5
        )

        np.testing.assert_allclose(
            peak.sum(-1), 1., atol=1e-5
        )

        # Probability of a genuinely larger stable
        # stack at the macro-transition endpoint.
        prob = count[..., prefix+1:].sum(-1)

        progress.append(
            (w * prob).sum(-1)
        )

        expected_peak.append(
            (w * (
                peak @ np.maximum(
                    np.arange(5), prefix
                )
            )).sum(-1)
        )

        expected_count.append(
            (w * (count @ np.arange(5))).sum(-1)
        )

    return dict(
        values=np.asarray(values),
        members=np.asarray(members),
        progress=np.mean(progress, axis=0),
        peak=np.mean(expected_peak, axis=0),
        count=np.mean(expected_count, axis=0),
    )


def select_priority(
    arm, f, stable, previous_stable=None
):

    if arm == "nominal":
        return 0

    values = np.array(
        f["values"], copy=True
    )

    nominal_priority = int(p.pick(values))

    if arm == "expanded_d1":
        return nominal_priority

    recovery_guard = arm in (
        "d1_recovery", "d1_both"
    )

    progress_guard = arm in (
        "d1_progress", "d1_both"
    )

    if recovery_guard and previous_stable is not None:

        # Second intervention requires actual
        # progress in the observation-derived belief.
        # A failed or regressing manipulation is
        # left to the existing recovery controller.
        if not set(previous_stable) < set(stable):
            return 0

    if progress_guard:

        progress = f["progress"]

        admissible = (
            progress >= progress[0] - 1e-6
        )

        admissible[0] = True

        # Retain D1's actual scoring function.
        # Only restrict which alternatives may
        # override its nominal action.
        values[~admissible] = -1e9

    return int(p.pick(values))


def load_archive(seeds, hashes):

    groups = defaultdict(dict)

    sources = (
        scaling.SOURCE / "branch_index.json",
        v8.RESULT / "branch_index.json",
    )

    for source in sources:

        hashes[str(source)] = sha(source)

        for entry in read(source):

            path = Path(entry["file"])

            seed = int(path.stem.split("_")[0])

            if seed not in seeds:
                continue

            assert sha(path) == entry["sha256"]

            row = read(path)

            assert int(row["seed"]) == seed

            key = (
                int(row["root_priority"]),
                int(row["child_priority"]),
            )

            hashes[str(path)] = entry["sha256"]

            if key in groups[seed]:

                assert (
                    row["executed_action_sha256"]
                    == groups[seed][key]
                        ["executed_action_sha256"]
                )

            else:
                groups[seed][key] = row

    assert set(groups) == set(seeds)

    return groups


def check_prefix(a, b, k):

    aa, bb = a["events"][k], b["events"][k]

    for key in (
        "step",
        "belief",
        "candidates",
        "generated_prefix",
        "physics_frame_prefix",
        "rgb_frame_prefix",
    ):
        assert aa[key] == bb[key], (
            a["seed"], k, key
        )


def eligible_candidates(row, k):

    if len(row["events"]) <= k:
        return []

    e = row["events"][k]

    if e["goal"] is None:
        return []

    b = e["belief"]

    if not 1 <= len(b["stable"]) <= 2:
        return []

    candidates = h.choices(
        b, h.ROOT_MIN if k == 0 else h.CHILD_MIN
    )

    if len(candidates) < 2:
        return []

    assert list(candidates) == e["candidates"]

    return list(candidates)


def archive_scene(seed, branches, models):

    nominal = branches[(0, 0)]

    root = nominal["events"][0]
    root_belief = root["belief"]

    candidates = eligible_candidates(nominal, 0)

    assert len(candidates) >= 2

    root_prediction = forecast(
        models, root_belief, candidates
    )

    # Predict child actions from the actually
    # reached archived belief for each root choice.
    child_predictions = {}

    for rp in range(len(candidates)):

        base = branches[(rp, 0)]

        check_prefix(nominal, base, 0)

        assert int(
            base["events"][0]["goal"]["object"]
        ) == candidates[rp]

        cc = eligible_candidates(base, 1)

        if not cc:
            continue

        child = base["events"][1]
        cb = child["belief"]

        for cp in range(len(cc)):

            row = branches[(rp, cp)]

            check_prefix(base, row, 1)

            assert int(
                row["events"][1]["goal"]["object"]
            ) == cc[cp]

        child_predictions[rp] = (
            cb, forecast(models, cb, cc)
        )

    output = {}

    for arm in ARMS:

        rp = select_priority(
            arm,
            root_prediction,
            root_belief["stable"],
        )

        cp = 0

        if rp in child_predictions:

            cb, cf = child_predictions[rp]

            cp = select_priority(
                arm,
                cf,
                cb["stable"],
                root_belief["stable"],
            )

        selected = branches[(rp, cp)]

        result = selected["result"]

        output[arm] = dict(
            peak=int(result["max_placed"]),
            final=int(result["final_count"]),
            root=rp,
            child=cp,
            interventions=int(rp != 0) + int(cp != 0),
            action_sha256=selected[
                "executed_action_sha256"
            ],
        )

    return dict(
        seed=seed,
        arms=output,
    )


def summary(rows, arms):

    outcomes = {
        arm: [
            [
                row["arms"][arm]["peak"],
                row["arms"][arm]["final"],
            ]
            for row in rows
        ]
        for arm in arms
    }

    summaries = {}

    for arm in arms:

        m = v10.summarize(outcomes[arm])

        m.update(
            interventions=sum(
                row["arms"][arm]["interventions"]
                for row in rows
            ),
            intervention_scenes=sum(
                row["arms"][arm]["interventions"] > 0
                for row in rows
            ),
        )

        summaries[arm] = m

    comparisons = {}

    for arm in arms:

        if arm == "nominal":
            continue

        comparisons[arm + "_vs_nominal"] = (
            v10.compare(
                outcomes[arm],
                outcomes["nominal"],
            )
        )

        if arm != "expanded_d1":

            comparisons[arm + "_vs_d1"] = (
                v10.compare(
                    outcomes[arm],
                    outcomes["expanded_d1"],
                )
            )

    return dict(
        scenes=len(rows),
        summaries=summaries,
        comparisons=comparisons,
    )


def original_reference(rows):

    result = read(
        v9.RESULT / "results.json"
    )

    ref = {
        int(r["seed"]): r
        for r in result["decisions"][
            "expanded_220_d1"
        ]
    }

    assert set(ref) == {
        row["seed"] for row in rows
    }

    for row in rows:

        a = row["arms"]["expanded_d1"]
        b = ref[row["seed"]]

        assert a["peak"] == b["peak"]
        assert a["final"] == b["final"]

        assert (
            a["action_sha256"]
            == b["action_sha256"]
        ), row["seed"]

    print(
        "[PASS] Exact archived expanded D1 replay"
    )


def fresh_seeds():

    excluded = set()

    # Exclude every prior protocol's scene IDs
    # conservatively, including training,
    # validation and protected scene partitions.
    for root in (
        ROOT,
        Path("experiments/contactwm_mpc"),
    ):

        for path in sorted(
            root.rglob("protocol.json")
        ):

            if OUT in path.parents:
                continue

            excluded.update(
                v8.scene_ids(read(path))
            )

    pool = np.asarray([
        x for x in range(100000)
        if x not in excluded
    ])

    chosen = np.random.default_rng(SEED).choice(
        pool,
        N_FRESH,
        replace=False,
    ).astype(int).tolist()

    assert not set(chosen) & excluded

    return chosen


def run_live(seed, arm, models):

    if arm in ("nominal", "expanded_d1"):

        mode = (
            "nominal" if arm == "nominal"
            else "compact_d1"
        )

        with torch.inference_mode():
            return quiet(
                live.run,
                seed, mode,
                models, research.DEVICE,
            )

    original = live.ensemble_scores

    previous_stable = None
    calls = []
    elapsed = 0.

    def repaired_scores(
        ensemble, belief, actions, depth, dev
    ):

        nonlocal previous_stable, elapsed

        assert depth == 1

        start = time.perf_counter()

        # forecast uses the unmodified D1 scoring
        # implementation; prevent recursive calls
        # into this temporary wrapper.
        live.ensemble_scores = original

        try:
            f = forecast(
                ensemble, belief, actions
            )
        finally:
            live.ensemble_scores = repaired_scores

        priority = select_priority(
            arm,
            f,
            belief["stable"],
            previous_stable,
        )

        raw = int(p.pick(f["values"]))

        calls.append(dict(
            step=int(belief["step"]),
            stable=list(belief["stable"]),
            raw_priority=raw,
            repaired_priority=priority,
            values=f["values"].tolist(),
            progress=f["progress"].tolist(),
        ))

        previous_stable = list(
            belief["stable"]
        )

        # Force only the selected admissible
        # candidate through the existing executor.
        # No controller or action generation changes.
        scores = np.full_like(
            f["values"], -1e9
        )

        scores[priority] = f["values"][priority]

        elapsed += time.perf_counter() - start

        return scores, f["members"]

    live.ensemble_scores = repaired_scores

    try:

        with torch.inference_mode():

            result = quiet(
                live.run,
                seed,
                "compact_d1",
                models,
                research.DEVICE,
            )

    finally:
        live.ensemble_scores = original

    result["repair"] = arm
    result["repair_calls"] = calls
    result["repair_planning_s"] = elapsed

    return result


def live_evaluation(candidate, seeds, models):

    h.wm.load_components()

    arms = (
        "nominal",
        "expanded_d1",
        candidate,
    )

    directory = OUT / "live"
    directory.mkdir(exist_ok=True)

    rows = []

    for i, seed in enumerate(seeds):

        row = dict(seed=seed, arms={})

        for arm in arms:

            path = directory / f"{seed}_{arm}.json"

            if path.exists():

                result = read(path)

                assert int(result["seed"]) == seed

            else:

                result = run_live(
                    seed, arm, models
                )

                save(path, result)

            row["arms"][arm] = result

            print(
                "[LIVE]",
                i+1, "/", len(seeds),
                seed, arm,
                "peak", result["peak"],
                "final", result["final"],
                "interventions",
                result["interventions"],
                flush=True,
            )

        baseline = row["arms"]["nominal"]

        for arm in arms[1:]:

            result = row["arms"][arm]

            assert bool(
                baseline["decisions"]
            ) == bool(result["decisions"])

            if baseline["decisions"]:

                a = baseline["decisions"][0]
                b = result["decisions"][0]

                for key in (
                    "step", "stable",
                    "belief_sha256",
                    "generated_prefix",
                    "executed_prefix",
                    "candidates",
                ):

                    assert a[key] == b[key]

            if not result["interventions"]:

                assert (
                    result["action_sha256"]
                    == baseline["action_sha256"]
                )

        rows.append(row)

        report = summary(rows, arms)

        save(
            OUT / "live_summary.json",
            dict(
                complete=len(rows) == len(seeds),
                candidate=candidate,
                **report,
            ),
        )

        print(
            "[LIVE PROGRESS]",
            json.dumps(report["summaries"]),
            flush=True,
        )

    print("\n========== INDEPENDENT LIVE RESULTS ==========")

    print(json.dumps(
        report, indent=2
    ))


def main():

    torch.set_num_threads(1)

    tp = read(v9.RESULT / "protocol.json")
    lp = read(research.OUT / "protocol.json")

    seeds = set(map(
        int, tp["validation_scenes"]
    ))

    assert len(seeds) == 40

    assert not seeds & set(lp["seeds"])

    hashes = dict(lp["source_hashes"])

    for path in (
        Path(__file__),
        Path(v10.__file__),
        Path(v8.__file__),
        Path(v9.__file__),
        Path(research.__file__),
        Path(p.__file__),
        Path(v.__file__),
        v9.RESULT / "results.json",
        *sorted(v9.RESULT.glob("fold*.pt")),
    ):

        hashes[str(path)] = sha(path)

    verify(hashes)

    archive = load_archive(seeds, hashes)

    OUT.mkdir(parents=True, exist_ok=True)

    protocol_path = OUT / "protocol.json"

    if protocol_path.exists():

        old = read(protocol_path)

        fresh = old["fresh_seeds"]

    else:

        assert not any(OUT.iterdir())

        fresh = fresh_seeds()

    assert len(fresh) == N_FRESH
    assert not set(fresh) & seeds
    assert max(fresh) < 100000

    protocol = dict(
        development_scenes=sorted(seeds),
        fresh_seeds=fresh,
        arms=list(ARMS),
        training=False,
        renderer_live="egl",
        source_hashes=hashes,
        recovery_rule=(
            "second intervention requires "
            "strict growth of stable object set"
        ),
        progress_rule=(
            "alternative predicted endpoint "
            "growth probability >= nominal"
        ),
        acceptance=dict(
            peak_gain_vs_nominal=.10,
            peak_gain_vs_d1=.05,
            minimum_final_gain_vs_nominal=-.05,
        ),
    )

    if protocol_path.exists():

        assert read(protocol_path) == protocol

    else:

        save(protocol_path, protocol)

    try:

        _, models = research.load_models()

        assert len(models) == 4

        for model in models:
            model.eval().requires_grad_(False)

        print("[PASS] Four unchanged expanded models")
        print("[PASS] No training")

        rows = []

        for seed, branches in sorted(archive.items()):

            row = archive_scene(
                seed, branches, models
            )

            rows.append(row)

            print(
                "[ARCHIVE]", seed,
                {
                    a: [
                        m["peak"], m["final"]
                    ]
                    for a, m in row["arms"].items()
                },
                flush=True,
            )

        original_reference(rows)

        report = summary(rows, ARMS)

        report.update(
            complete=True,
            independent_live=False,
            records=rows,
        )

        save(
            OUT / "archive_results.json",
            report,
        )

        print("\n========== REPAIRED D1 RESULTS ==========")

        print(json.dumps({
            k: v for k, v in report.items()
            if k != "records"
        }, indent=2))

        s = report["summaries"]

        accepted = []

        for arm in REPAIRS:

            peak_gain = (
                s[arm]["peak"]
                - s["nominal"]["peak"]
            )

            d1_gain = (
                s[arm]["peak"]
                - s["expanded_d1"]["peak"]
            )

            final_gain = (
                s[arm]["final"]
                - s["nominal"]["final"]
            )

            passed = (
                peak_gain >= .10 - 1e-9
                and d1_gain >= .05 - 1e-9
                and final_gain >= -.05 - 1e-9
                and s[arm]["interventions"] > 0
            )

            print(
                "[ACCEPTANCE]", arm,
                "PASS" if passed else "FAIL",
                "peak_gain", peak_gain,
                "d1_gain", d1_gain,
                "final_gain", final_gain,
            )

            if passed:
                accepted.append(arm)

        if not accepted:

            save(
                OUT / "selection.json",
                dict(
                    accepted=False,
                    reason="development criteria not met",
                ),
            )

            print(
                "[STOP] No repair qualified "
                "for independent live evaluation"
            )

            return

        candidate = max(
            accepted,
            key=lambda a: (
                s[a]["peak"],
                s[a]["final"],
            ),
        )

        save(
            OUT / "selection.json",
            dict(
                accepted=True,
                candidate=candidate,
                fresh_seeds=fresh,
            ),
        )

        print("[SELECTED REPAIR]", candidate)

        print(
            "\n========== FRESH EGL EVALUATION =========="
        )

        live_evaluation(
            candidate, fresh, models
        )

    finally:

        verify(hashes)

        print("[PASS] Inherited artifacts unchanged")


if __name__ == "__main__":
    main()
