"""Robust anchor correspondence audit.

Reuse the original interaction-model training loop.
Preserve inaccurate beliefs when object identity is
provisionally recoverable through unique correspondence.

No simulator execution.
No frozen-model modification.
"""

import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.contactwm_mpc import (
    train_transport_interaction_v1 as original,
)

ROOT = original.ROOT
SOURCE = original.SOURCE

OUT = ROOT / "transport_interaction_wm_identity_v2"

AUDIT = ROOT / "transport_interaction_identity_audit_v2.json"

TOLERANCE_M = .04
ASSIGNMENT_MARGIN_M = .04

PERMUTATIONS = np.asarray(
    list(itertools.permutations(range(4)))
)

IDENTITY = np.arange(4)


def correspondence(belief, physical):

    estimated = (
        np.asarray(
            belief["x"],
            dtype=np.float64,
        ) * original.wm.SCALE
    )

    actual = np.asarray(
        physical["object_pose"],
        dtype=np.float64,
    )[:, :3]

    assert estimated.shape == (4, 3)
    assert actual.shape == (4, 3)

    distance = np.linalg.norm(
        estimated[:, None, :]
        - actual[None, :, :],
        axis=-1,
    )

    errors = distance[
        IDENTITY[None],
        PERMUTATIONS,
    ]

    inlier = errors <= TOLERANCE_M

    counts = inlier.sum(axis=-1)

    # First maximize confident matches.
    # Then minimize their total position error.
    inlier_cost = (
        errors * inlier
    ).sum(axis=-1)

    order = np.lexsort((
        inlier_cost,
        -counts,
    ))

    best = int(order[0])

    mapping = PERMUTATIONS[best]
    best_errors = errors[best]

    n = int(counts[best])

    competitors = [
        int(i)
        for i in order[1:]
        if counts[i] == n
    ]

    margin = (
        float(
            inlier_cost[competitors[0]]
            - inlier_cost[best]
        )
        if competitors
        else None
    )

    unique = (
        margin is None
        or margin >= ASSIGNMENT_MARGIN_M
    )

    identity = np.array_equal(
        mapping, IDENTITY
    )

    if n < 3:

        status = "insufficient_matches"

    elif not unique:

        status = "ambiguous_assignment"

    elif not identity:

        status = "nonidentity_mapping"

    elif n == 4:

        status = "four_confident_matches"

    else:

        status = "three_matches_by_elimination"

    accepted = status in (
        "four_confident_matches",
        "three_matches_by_elimination",
    )

    old_best = int(
        errors.sum(axis=-1).argmin()
    )

    return {
        "accepted": bool(accepted),

        "status": status,

        "mapping": mapping.tolist(),

        "original_minimum_distance_mapping":
            PERMUTATIONS[old_best].tolist(),

        "confident_matches": n,

        "assignment_margin_mm":
            None if margin is None
            else 1000. * margin,

        "position_errors_mm":
            (1000. * best_errors).tolist(),

        "outlier_objects":
            np.flatnonzero(
                best_errors > TOLERANCE_M
            ).tolist(),

        "mean_position_error_m":
            float(best_errors.mean()),
    }


def repaired_check(belief, physical):

    result = correspondence(
        belief, physical
    )

    assert result["accepted"], (
        "Uncertain identity",
        result,
    )

    # Preserve the original function's return API.
    # No estimated state or physical label is changed.
    return result["mean_position_error_m"]


def synthetic_test():

    positions = np.asarray([
        [0., 0., .03],
        [.2, 0., .03],
        [0., .2, .03],
        [.2, .2, .03],
    ])

    physical = {
        "object_pose": np.concatenate([
            positions,
            np.zeros((4, 4)),
        ], axis=-1),
    }

    def check(x):
        return correspondence(
            {
                "x": x / original.wm.SCALE
            },
            physical,
        )

    assert check(positions)["status"] == (
        "four_confident_matches"
    )

    displaced = positions.copy()
    displaced[1] += [.15, 0., 0.]

    result = check(displaced)

    assert result["accepted"]
    assert result["confident_matches"] == 3

    swapped = positions[
        [1, 0, 2, 3]
    ]

    result = check(swapped)

    assert not result["accepted"]
    assert result["status"] == (
        "nonidentity_mapping"
    )

    uncertain = positions.copy()

    uncertain[0] += [.5, .5, 0.]
    uncertain[1] += [.5, .5, 0.]

    assert not check(uncertain)["accepted"]

    print("[PASS] Four-object identity")
    print("[PASS] Single localization outlier")
    print("[PASS] Nonidentity mapping rejected")
    print("[PASS] Insufficient correspondence rejected")


def audit_dataset():

    index = original.read(
        SOURCE / "aligned_block_index.json"
    )

    protocol = index["protocol"]

    train = set(protocol["training_seeds"])
    val = set(protocol["validation_seeds"])

    reserved = set(
        original.read(
            ROOT / "hierarchical_transitions96_v1"
            / "protocol.json"
        )["reserved_seeds"]
    )

    assert len(train) == 24
    assert len(val) == 8
    assert not train & val
    assert not (train | val) & reserved

    preflight = original.read(
        original.PREFLIGHT / "summary.json"
    )

    assert original.digest(
        SOURCE / "aligned_block_index.json"
    ) == preflight["index_sha256"]

    files = {}
    records = []

    for entry in index["transitions"]:

        if not entry["matched_first_block"]:
            continue

        seed = int(entry["seed"])

        assert seed in train | val

        name = entry["file"]

        assert Path(name).name == name

        if name not in files:

            path = SOURCE / name

            assert original.digest(path) == (
                preflight["dataset_file_hashes"][name]
            )

            files[name] = original.read(path)

        episode = files[name][entry["option"]]

        assert episode["seed"] == seed

        boundary = episode["boundaries"][
            entry["start_boundary_index"]
        ]

        assert boundary["step"] == entry["start_tick"]

        result = correspondence(
            boundary["belief"],
            boundary["physical_label"],
        )

        target = int(entry["target"])

        result.update({
            "seed": seed,

            "partition": entry["partition"],

            "option": entry["option"],

            "target_object": target,

            "target_position_error_mm":
                result["position_errors_mm"][target],

            "target_is_localization_outlier":
                target in result["outlier_objects"],
        })

        records.append(result)

    assert len(records) == 96

    # Every scene must contain three matched branches.
    # Count independent scenes separately from branches.
    groups = {}

    for row in records:

        groups.setdefault(
            row["seed"], []
        ).append(row)

    assert len(groups) == 32

    for seed, group in groups.items():

        assert len(group) == 3

        assert {
            r["option"] for r in group
        } == {
            "nominal",
            "explore_a",
            "explore_b",
        }

        for row in group[1:]:

            assert row["mapping"] == group[0]["mapping"]
            assert row["status"] == group[0]["status"]

            np.testing.assert_allclose(
                row["position_errors_mm"],
                group[0]["position_errors_mm"],
                atol=1e-6,
                rtol=0,
            )

    unique = [
        group[0]
        for group in groups.values()
    ]

    rejected = [
        row for row in unique
        if not row["accepted"]
    ]

    provisional = [
        row for row in unique
        if row["status"] ==
            "three_matches_by_elimination"
    ]

    report = {
        "checked_anchors": len(records),

        "independent_scenes": len(unique),

        "scene_status_counts": dict(Counter(
            row["status"] for row in unique
        )),

        "training_scene_status_counts": dict(Counter(
            row["status"]
            for row in unique
            if row["partition"] == "train"
        )),

        "validation_scene_status_counts": dict(Counter(
            row["status"]
            for row in unique
            if row["partition"] == "validation"
        )),

        "provisional_identity_scenes":
            len(provisional),

        "provisional_target_outlier_scenes":
            sum(
                row["target_is_localization_outlier"]
                for row in provisional
            ),

        "rejected_scenes": rejected,

        "provisional_scenes": provisional,

        "all_anchors_accepted": not rejected,

        "semantic_identity_verified": False,

        "subsequent_boundary_identity_verified": False,

        "source_script_sha256":
            original.digest(original.__file__),

        "repair_script_sha256":
            original.digest(__file__),

        "reserved_episode_files_opened": 0,

        "records": records,
    }

    print("\n========== ROBUST IDENTITY AUDIT ==========")

    print(json.dumps({
        k: v for k, v in report.items()
        if k != "records"
    }, indent=2))

    original.write(AUDIT, report)

    print("[SAVED]", AUDIT)

    assert not rejected, (
        "Unresolved object correspondence. "
        "Training halted before fitting any weights.",
        [r["seed"] for r in rejected],
    )

    print("[PASS] All matched anchors accepted")
    print("[PASS] No localization outliers discarded")
    print("[PASS] Original belief inputs unchanged")

    return report


def main():

    assert not OUT.exists(), (
        "Output already exists. Preserve previous run.",
        OUT,
    )

    synthetic_test()

    report = audit_dataset()

    # Use the original model, original data loader,
    # original losses and original evaluation.
    #
    # Change ONLY the anchor identity criterion
    # and the destination of new artifacts.

    original.check_initial_identity = repaired_check

    original.OUT = OUT

    print("\n========== START INTERACTION TRAINING ==========")

    original.main()

    original.write(
        OUT / "identity_audit.json",
        report,
    )

    assert original.digest(
        original.__file__
    ) == report["source_script_sha256"]

    print("[PASS] Original training script unchanged")

    print("[PASS] Identity repair recorded")

    print("[SAVED]", OUT)


if __name__ == "__main__":

    main()
