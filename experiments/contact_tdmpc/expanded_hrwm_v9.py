import copy
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import collect_balanced_v8 as v8

from .dataset import (
    scaling, V, read, sha, verify,
)

from experiments.contactwm_mpc import (
    hrwm_expanded_global_live_v1 as gl,
)

ROOT = Path("experiments/contact_tdmpc")
RESULT = ROOT / "runs/expanded_hrwm_v9"

UPDATES = 600
FOLDS = 4
DEVICE = torch.device("cpu")

ARMS = (
    "continued_140",
    "expanded_220",
)

p = scaling.p


def save(path, obj):

    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2)
    )

    os.replace(tmp, path)


def append_v8(old_records, old_seq, old_pairs,
              old_seeds, evaluation, protected):

    report = read(v8.RESULT / "results.json")
    proto = read(v8.RESULT / "protocol.json")
    index = read(v8.RESULT / "branch_index.json")

    assert report["complete"]
    assert report["eligible_scenes"] == 80
    assert len(index) == 463

    verify(proto["source_hashes"])

    reserved = set(
        proto["reserved_live_scenes"]
    )

    records = list(old_records)
    sequences = set(map(tuple, old_seq))
    groups = defaultdict(list)

    keymap = {}
    new_seeds = set()
    source_hashes = {}

    occurrences = 0
    new_edges = set()

    for entry in index:

        path = Path(entry["file"])

        assert sha(path) == entry["sha256"]

        source_hashes[str(path)] = entry["sha256"]

        row = read(path)
        seed = int(row["seed"])

        assert seed not in old_seeds
        assert seed not in evaluation
        assert seed not in protected
        assert seed not in reserved

        new_seeds.add(seed)

        events = {
            int(e["step"]): e
            for e in row["events"]
        }

        ids = []

        for t in row["macro_transitions"]:

            occurrences += 1

            event = events[int(t["start_step"])]

            assert event["belief"] == t["initial"]

            group = (
                seed,
                event["generated_prefix"],
            )

            key = group + (
                int(t["goal"]["object"]),
            )

            rec = dict(
                V.make_record(t),
                seed=seed,
            )

            if key in keymap:

                j = keymap[key]

                for name, value in rec.items():

                    assert np.array_equal(
                        records[j][name],
                        value,
                    ), (seed, name, key)

            else:

                j = len(records)

                keymap[key] = j
                records.append(rec)

                groups[group].append(j)
                new_edges.add(j)

            ids.append(j)

        for i, j in zip(ids, ids[1:]):

            if (
                records[i]["valid"]
                and not records[i]["terminal"]
            ):

                assert np.array_equal(
                    records[i]["y"],
                    records[j]["x"],
                )

                assert np.array_equal(
                    records[i]["z"],
                    records[j]["g"],
                )

                sequences.add((i, j))

    pairs = list(old_pairs)

    new_pairs = [
        ids
        for ids in groups.values()
        if len(ids) > 1
    ]

    for ids in new_pairs:

        ref = records[ids[0]]

        assert len({
            records[i]["a"] for i in ids
        }) == len(ids)

        for i in ids:

            assert np.array_equal(
                ref["x"], records[i]["x"]
            )

            assert np.array_equal(
                ref["g"], records[i]["g"]
            )

    pairs.extend(new_pairs)

    assert len(new_seeds) == 80
    assert occurrences == 1876

    print("\n========== EXPANDED REPLAY ==========")

    print("[NEW SCENES]", len(new_seeds))
    print("[NEW OCCURRENCES]", occurrences)
    print("[NEW UNIQUE TRANSITIONS]", len(new_edges))
    print("[NEW MATCHED GROUPS]", len(new_pairs))

    print(
        "[NEW RECURSIVE PAIRS]",
        len(sequences) - len(old_seq),
    )

    print("[TOTAL RECORDS]", len(records))
    print("[TOTAL MATCHED GROUPS]", len(pairs))
    print("[PASS] All original records preserved")
    print("[PASS] Validation overlap zero")
    print("[PASS] Reserved-scene overlap zero")

    return (
        records,
        sorted(sequences),
        pairs,
        new_seeds,
        reserved,
        source_hashes,
    )


def extra_features(records):

    # Original compact HRWM uses the structured
    # snapshot, not the rich relational side input.

    return {
        "r": torch.zeros(
            len(records), 4, p.R,
            device=DEVICE,
        ),
        "u": torch.zeros(
            len(records), p.U,
            device=DEVICE,
        ),
    }


def fit_one(base, data, fold, arm, updates):

    records, sequences, pairs, train = data

    model = copy.deepcopy(base)

    model.to(DEVICE)
    model.requires_grad_(True)

    extra = extra_features(records)

    return scaling.fit(
        model,
        records,
        extra,
        sequences,
        pairs,
        train,
        updates,
        fold,
        arm,
        DEVICE,
    )


def checkpoint(path, model, arm, fold, digest):

    tmp = path.with_suffix(".pt.tmp")

    torch.save(
        dict(
            model=model.state_dict(),
            arm=arm,
            fold=fold,
            updates=UPDATES,
            protocol_sha256=digest,
        ),
        tmp,
    )

    os.replace(tmp, path)


def load_archive(evaluation):

    entries = read(
        scaling.SOURCE / "branch_index.json"
    )

    archive = defaultdict(dict)

    for e in entries:

        seed = int(e["seed"])

        if seed not in evaluation:
            continue

        path = Path(e["file"])

        assert sha(path) == e["sha256"]

        row = read(path)

        key = (
            int(e["root_priority"]),
            int(e["child_priority"]),
        )

        archive[seed][key] = row

    assert set(archive) == set(evaluation)

    return archive


def choose(models, event, depth):

    actions = event["candidates"]

    if len(actions) <= 1:
        return 0

    scores, per_model = gl.live.ensemble_scores(
        models,
        event["belief"],
        actions,
        depth,
        DEVICE,
    )

    assert np.isfinite(scores).all()

    priority = int(gl.live.p.pick(scores))

    assert 0 <= priority < len(actions)

    return priority


def archive_evaluate(models, archive, depth):

    rows = []

    with torch.inference_mode():

        for seed, tree in sorted(
            archive.items()
        ):

            root = tree[(0, 0)]

            rp = choose(
                models,
                root["events"][0],
                depth,
            )

            row = tree[(rp, 0)]

            cp = 0

            if len(row["events"]) > 1:

                event = row["events"][1]

                if len(event["belief"]["stable"]) in (1, 2):

                    cp = choose(
                        models, event, 1
                    )

            selected = tree[(rp, cp)]

            rows.append(dict(
                seed=seed,
                root=rp,
                child=cp,
                peak=int(
                    selected["result"]["max_placed"]
                ),
                final=int(
                    selected["result"]["final_count"]
                ),
                action_sha256=selected[
                    "executed_action_sha256"
                ],
            ))

    return rows


def summarize(rows):

    peak = np.array([
        r["peak"] for r in rows
    ])

    final = np.array([
        r["final"] for r in rows
    ])

    return dict(
        scenes=len(rows),
        peak=float(peak.mean()),
        final=float(final.mean()),
        four_peak=int((peak == 4).sum()),
        four_final=int((final == 4).sum()),
    )


def paired(a, b):

    assert [r["seed"] for r in a] == [
        r["seed"] for r in b
    ]

    rng = np.random.default_rng(20261213)

    ids = rng.integers(
        0, len(a),
        size=(10000, len(a)),
    )

    out = {}

    for key in ("peak", "final"):

        d = np.array([
            x[key] - y[key]
            for x, y in zip(a, b)
        ])

        out[key] = dict(
            gain=float(d.mean()),
            ci95=np.quantile(
                d[ids].mean(1),
                [.025, .975],
            ).tolist(),
            higher=int((d > 0).sum()),
            lower=int((d < 0).sum()),
            equal=int((d == 0).sum()),
        )

    out["changed_trajectories"] = sum(
        x["action_sha256"] != y["action_sha256"]
        for x, y in zip(a, b)
    )

    return out


def main():

    torch.set_num_threads(2)

    gp = read(gl.SOURCE / "protocol.json")

    dp = read(
        scaling.SOURCE / "protocol.json"
    )

    train = set(map(
        int, gp["expanded_train"]
    ))

    evaluation = set(map(
        int, gp["evaluation"]
    ))

    protected = set(map(
        int, dp["protected_seeds"]
    ))

    assert len(train) == 140
    assert len(evaluation) == 40

    assert not train & evaluation
    assert not train & protected
    assert not evaluation & protected

    records, trees, seq, pairs, old, branchable = (
        scaling.load()
    )

    assert train | evaluation == branchable

    expanded, seq2, pairs2, new, reserved, hashes = (
        append_v8(
            records,
            seq,
            pairs,
            branchable,
            evaluation,
            protected,
        )
    )

    train2 = train | new

    assert len(train2) == 220
    assert not train2 & reserved
    assert not train2 & evaluation

    data = {
        "continued_140": (
            records, seq, pairs, train,
        ),
        "expanded_220": (
            expanded, seq2, pairs2, train2,
        ),
    }

    vp = read(v8.RESULT / "protocol.json")

    hashes.update(vp["source_hashes"])
    hashes.update(gp.get("source_hashes", {}))

    for path in (
        Path(__file__),
        Path(scaling.__file__),
        Path(p.__file__),
        Path(V.__file__),
        Path(gl.__file__),
        Path(gl.live.__file__),
        gl.SOURCE / "protocol.json",
        scaling.SOURCE / "branch_index.json",
        v8.RESULT / "protocol.json",
        v8.RESULT / "results.json",
        v8.RESULT / "branch_index.json",
    ):

        hashes[str(path)] = sha(path)

    for fold in range(FOLDS):

        path = (
            gl.SOURCE
            / f"fold{fold}_expanded.pt"
        )

        hashes[str(path)] = sha(path)

    verify(hashes)

    protocol = dict(
        arms={
            "continued_140": sorted(train),
            "expanded_220": sorted(train2),
        },
        new_training_scenes=sorted(new),
        validation_scenes=sorted(evaluation),
        reserved_live_scenes=sorted(reserved),
        updates_per_member=UPDATES,
        ensemble_members=FOLDS,
        initialization="existing_expanded_hrwm",
        learning_rate=scaling.LR,
        batch_size=scaling.BATCH,
        source_hashes=hashes,
    )

    RESULT.mkdir(parents=True, exist_ok=True)

    pp = RESULT / "protocol.json"

    if pp.exists():

        assert read(pp) == protocol

        print("[RESUME] Protocol verified")

    else:

        assert not any(RESULT.iterdir())

        save(pp, protocol)

    digest = sha(pp)

    try:

        models = gl.load_models(gp)["expanded"]

        assert len(models) == FOLDS

        for model in models:

            model.to(DEVICE)
            model.eval()
            model.requires_grad_(False)

        originals = [
            copy.deepcopy(m.state_dict())
            for m in models
        ]

        print("\n========== ONE-UPDATE PREFLIGHT ==========")

        for arm in ARMS:

            test = fit_one(
                models[0],
                data[arm],
                0, arm, 1,
            )

            assert all(
                torch.isfinite(v).all()
                for v in test.state_dict().values()
            )

            del test

            print("[PASS PREFLIGHT]", arm)

        print("\n========== MATCHED TRAINING ==========")

        trained = {
            arm: [] for arm in ARMS
        }

        for fold in range(FOLDS):

            for arm in ARMS:

                path = RESULT / (
                    f"fold{fold}_{arm}.pt"
                )

                if path.exists():

                    ck = torch.load(
                        path,
                        map_location=DEVICE,
                        weights_only=True,
                    )

                    assert ck["arm"] == arm
                    assert ck["fold"] == fold
                    assert ck["updates"] == UPDATES

                    assert (
                        ck["protocol_sha256"]
                        == digest
                    )

                    model = copy.deepcopy(
                        models[fold]
                    )

                    model.load_state_dict(
                        ck["model"],
                        strict=True,
                    )

                    print("[RESUME]", fold, arm)

                else:

                    print("\n[START]", fold, arm)

                    torch.manual_seed(
                        scaling.SEED + fold
                    )

                    model = fit_one(
                        models[fold],
                        data[arm],
                        fold,
                        arm,
                        UPDATES,
                    )

                    checkpoint(
                        path, model,
                        arm, fold, digest,
                    )

                    print("[SAVED]", path)

                model.eval()
                model.requires_grad_(False)

                trained[arm].append(model)

                for k, v in models[fold].state_dict().items():

                    assert torch.equal(
                        v, originals[fold][k]
                    ), k

        print("[PASS] All eight checkpoints saved")

        save(
            RESULT / "training_complete.json",
            {
                "complete": True,
                "members": 8,
                "protocol_sha256": digest,
            },
        )

        print("\n========== ARCHIVED PLANNING ==========")

        archive = load_archive(evaluation)

        baseline = archive_evaluate(
            models, archive, 2
        )

        reference_path = Path(
            "experiments/contactwm_mpc/runs/"
            "hrwm_reinforced_global_eval_v1/"
            "protocol.json"
        )

        reference = read(reference_path)[
            "archived_baseline"
        ]

        for row in baseline:

            expected = reference[str(row["seed"])]

            for key in (
                "peak",
                "final",
                "action_sha256",
            ):

                assert row[key] == expected[key], (
                    "Archive reconstruction mismatch",
                    row["seed"],
                    key,
                    row[key],
                    expected[key],
                )

        print(
            "[PASS] Exact archived baseline",
            summarize(baseline),
        )

        assert np.isclose(
            summarize(baseline)["peak"], 2.85
        )

        assert np.isclose(
            summarize(baseline)["final"], 2.325
        )

        all_rows = {
            "original_d2": baseline
        }

        all_rows["original_d1"] = (
            archive_evaluate(models, archive, 1)
        )

        for arm in ARMS:

            for depth in (1, 2):

                name = f"{arm}_d{depth}"

                rows = archive_evaluate(
                    trained[arm],
                    archive,
                    depth,
                )

                all_rows[name] = rows

                print(
                    "[RESULT]",
                    name,
                    json.dumps(summarize(rows)),
                )

        summaries = {
            k: summarize(rows)
            for k, rows in all_rows.items()
        }

        comparisons = {}

        for depth in (1, 2):

            control = f"continued_140_d{depth}"
            expanded = f"expanded_220_d{depth}"

            comparisons[
                f"data_effect_d{depth}"
            ] = paired(
                all_rows[expanded],
                all_rows[control],
            )

            comparisons[
                f"expanded_vs_original_d{depth}"
            ] = paired(
                all_rows[expanded],
                all_rows[f"original_d{depth}"],
            )

        for arm in (
            "original",
            "continued_140",
            "expanded_220",
        ):

            comparisons[
                f"{arm}_lookahead_effect"
            ] = paired(
                all_rows[f"{arm}_d2"],
                all_rows[f"{arm}_d1"],
            )

        result = dict(
            complete=True,
            summaries=summaries,
            paired=comparisons,
            decisions=all_rows,
            independent_live=False,
        )

        save(RESULT / "results.json", result)

        print("\n========== FINAL TABLE ==========")

        print(json.dumps(
            summaries, indent=2
        ))

        print("\n========== PAIRED COMPARISONS ==========")

        print(json.dumps(
            comparisons, indent=2
        ))

    finally:

        verify(hashes)

        print("[PASS] Inherited artifacts unchanged")


if __name__ == "__main__":
    main()
