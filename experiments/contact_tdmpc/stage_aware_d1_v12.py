"""Stage-aware repairs of frozen Expanded D1-Recovery.

No training, new simulator runs, or changes to existing
world models, manipulation controller, or source artifacts.
"""

import json
from pathlib import Path

import numpy as np
import torch

from . import repair_expanded_d1_v11 as repair
from . import continuation_hrwm_v10 as v10

from .dataset import read, sha, verify

ROOT = Path("experiments/contact_tdmpc")
OUT = ROOT / "runs/stage_aware_d1_v12"

NEW_ARMS = (
    "d1_defer",
    "d1_rescue",
)

ARMS = (
    "nominal",
    "expanded_d1",
    "d1_recovery",
    *NEW_ARMS,
)

original_select = repair.select_priority


def select_priority(
    arm, f, stable, previous_stable=None
):

    if arm not in NEW_ARMS:

        return original_select(
            arm, f, stable, previous_stable
        )

    # Preserve the validated recovery guard
    # and original D1 utility at later decisions.

    priority = original_select(
        "d1_recovery",
        f,
        stable,
        previous_stable,
    )

    if previous_stable is not None:

        return priority

    # First eligible decision.

    if arm == "d1_defer":

        return 0

    assert arm == "d1_rescue"

    if priority == 0:

        return 0

    progress = np.asarray(f["progress"])

    assert np.isfinite(progress).all()

    assert (
        (progress >= -1e-6).all()
        and (progress <= 1. + 1e-6).all()
    )

    # Do not merely choose the easiest alternative.
    # Require a predicted failure-to-success change
    # relative to the nominal controller.

    if (
        progress[0] <= .5
        and progress[priority] > .5
    ):

        return priority

    return 0


def run_live(seed, arm, models):

    # Reuse the exact V11 deployment wrapper.
    # Provided for future independent evaluation.
    # Not called during archive evaluation.

    original = repair.select_priority

    repair.select_priority = select_priority

    try:

        return repair.run_live(
            seed, arm, models
        )

    finally:

        repair.select_priority = original


def summarize(rows):

    outcomes = {}

    summaries = {}

    for arm in ARMS:

        outcomes[arm] = np.asarray([
            [
                row["arms"][arm]["peak"],
                row["arms"][arm]["final"],
            ]
            for row in rows
        ])

        s = v10.summarize(outcomes[arm])

        s.update(
            interventions=sum(
                row["arms"][arm]["interventions"]
                for row in rows
            ),
            root_interventions=sum(
                row["arms"][arm]["root"] != 0
                for row in rows
            ),
            child_interventions=sum(
                row["arms"][arm]["child"] != 0
                for row in rows
            ),
            intervention_scenes=sum(
                row["arms"][arm]["interventions"] > 0
                for row in rows
            ),
        )

        summaries[arm] = s

    comparisons = {}

    for arm in NEW_ARMS:

        for ref in (
            "nominal",
            "expanded_d1",
            "d1_recovery",
        ):

            comparisons[f"{arm}_vs_{ref}"] = (
                v10.compare(
                    outcomes[arm],
                    outcomes[ref],
                )
            )

    return dict(
        summaries=summaries,
        comparisons=comparisons,
    )


def main():

    torch.set_num_threads(1)

    parent = repair.OUT

    protocol = read(
        parent / "protocol.json"
    )

    previous = read(
        parent / "archive_results.json"
    )

    assert previous["complete"]

    assert not previous["independent_live"]

    selected = read(
        parent / "selection.json"
    )

    assert selected["accepted"]
    assert selected["candidate"] == "d1_recovery"

    seeds = set(map(
        int,
        protocol["development_scenes"]
    ))

    assert len(seeds) == 40
    assert max(seeds) < 100000

    hashes = dict(protocol["source_hashes"])

    for path in (
        Path(__file__),
        Path(repair.__file__),
        parent / "protocol.json",
        parent / "archive_results.json",
        parent / "selection.json",
        parent / "live_summary.json",
    ):

        hashes[str(path)] = sha(path)

    verify(hashes)

    archive = repair.load_archive(
        seeds, hashes
    )

    verify(hashes)

    manifest = dict(
        development_scenes=sorted(seeds),
        arms=list(ARMS),
        training=False,
        simulation=False,
        official_scenes_used=0,
        recovery_guard_unchanged=True,
        first_decision_rules={
            "d1_defer": "nominal",
            "d1_rescue": (
                "nominal growth probability <= .5 "
                "and selected alternative > .5"
            ),
        },
        source_hashes=hashes,
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pp = OUT / "protocol.json"

    if pp.exists():

        assert read(pp) == manifest

    else:

        assert not any(OUT.iterdir())
        v10.save(pp, manifest)

    previous_rows = {
        int(row["seed"]): row
        for row in previous["records"]
    }

    assert set(previous_rows) == seeds

    _, models = repair.research.load_models()

    assert len(models) == 4

    for model in models:

        model.eval()
        model.requires_grad_(False)

    print("[PASS] Frozen expanded HRWM ensemble")
    print("[PASS] No training")

    old_arms = repair.ARMS
    old_selector = repair.select_priority

    rows = []

    try:

        # Process-local changes only.
        # Existing V11 source remains unchanged.

        repair.ARMS = ARMS
        repair.select_priority = select_priority

        for seed, branches in sorted(archive.items()):

            row = repair.archive_scene(
                seed,
                branches,
                models,
            )

            # Require exact reproduction of every
            # inherited reference decision and result.

            for arm in (
                "nominal",
                "expanded_d1",
                "d1_recovery",
            ):

                a = row["arms"][arm]

                b = previous_rows[seed]["arms"][arm]

                for key in (
                    "peak",
                    "final",
                    "root",
                    "child",
                    "action_sha256",
                ):

                    assert a[key] == b[key], (
                        seed, arm, key
                    )

            assert row["arms"]["d1_defer"]["root"] == 0

            rows.append(row)

            print(
                "[ARCHIVE]",
                seed,
                {
                    arm: [
                        row["arms"][arm]["peak"],
                        row["arms"][arm]["final"],
                    ]
                    for arm in ARMS
                },
                flush=True,
            )

        print(
            "[PASS] Exact replay of all 40 "
            "nominal, D1 and D1-Recovery references"
        )

        report = summarize(rows)

        report.update(
            complete=True,
            independent_live=False,
            records=rows,
        )

        v10.save(
            OUT / "archive_results.json",
            report,
        )

        print("\n========== V12 RESULTS ==========")

        print(json.dumps({
            k: v for k, v in report.items()
            if k != "records"
        }, indent=2))

        print("\n========== CHANGED SCENES ==========")

        for arm in NEW_ARMS:

            for row in rows:

                a = row["arms"][arm]
                b = row["arms"]["d1_recovery"]

                if (
                    a["peak"] == b["peak"]
                    and a["final"] == b["final"]
                ):

                    continue

                print(json.dumps(dict(
                    arm=arm,
                    seed=row["seed"],
                    recovery=[b["peak"], b["final"]],
                    repaired=[a["peak"], a["final"]],
                    recovery_choices=[
                        b["root"], b["child"]
                    ],
                    repaired_choices=[
                        a["root"], a["child"]
                    ],
                )))

        print("\n========== ACCEPTANCE ==========")

        s = report["summaries"]

        accepted = []

        for arm in NEW_ARMS:

            peak_gain = (
                s[arm]["peak"]
                - s["d1_recovery"]["peak"]
            )

            final_gain = (
                s[arm]["final"]
                - s["d1_recovery"]["final"]
            )

            passed = (
                peak_gain >= .025 - 1e-9
                and final_gain >= -.05 - 1e-9
                and s[arm]["interventions"] > 0
            )

            print(
                "[ACCEPTANCE]",
                arm,
                "PASS" if passed else "FAIL",
                "peak_gain_vs_recovery",
                peak_gain,
                "final_gain_vs_recovery",
                final_gain,
            )

            if passed:

                accepted.append(arm)

        candidate = max(
            accepted,
            key=lambda arm: (
                s[arm]["peak"],
                s[arm]["final"],
            ),
        ) if accepted else None

        v10.save(
            OUT / "selection.json",
            dict(
                accepted=bool(accepted),
                candidate=candidate,
                independent_live_required=True,
            ),
        )

        print("[SELECTED]", candidate)
        print("[PASS] V12 complete")
        print("[PASS] No simulation")
        print("[PASS] No training")

    finally:

        repair.ARMS = old_arms

        repair.select_priority = old_selector

        verify(hashes)

        print("[PASS] Inherited artifacts unchanged")


if __name__ == "__main__":
    main()
