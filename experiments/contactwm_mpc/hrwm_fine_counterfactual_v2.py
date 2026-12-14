"""Frozen, scene-cross-fitted counterfactual diagnostic.

No training, simulator execution or new trajectories.
Alternative realized motor sequences start from verified
identical action prefixes, observations and physical snapshots.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch

from . import hrwm_cross_scale_train_v1 as c
from . import hrwm_fine_repair_v1 as f

v = c.v

DATA = v.ROOT / "hrwm_cross_scale_bridge46_v1"
MODELS = v.ROOT / "hrwm_fine_repair_v1"

HORIZONS = (1, 8, 16)

OBS_FIELDS = (
    "history", "visible", "ages",
    "filter_x", "filter_p", "filter_v",
    "filter_size", "filter_q"
)

OFF = ~np.eye(4, dtype=bool)


def digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.dtype.str.encode())
    h.update(a.tobytes())
    return h.hexdigest()


def inventory():

    print("\n========== EXISTING DATA INVENTORY ==========")

    results = []

    for directory in sorted(v.ROOT.iterdir()):

        if not directory.is_dir():
            continue

        name = directory.name.lower()

        if not any(k in name for k in (
            "transport", "perturb", "counterfactual",
            "recovery", "hierarchical", "foundation",
            "hrwm", "tower_preserving"
        )):
            continue

        archives = list(directory.rglob("*.npz"))

        if not archives:
            continue

        rec = dict(
            directory=str(directory),
            npz_count=len(archives),
            protocol_exists=(directory/"protocol.json").exists(),
            example_filename=str(archives[0])
        )

        results.append(rec)

        print(
            "[INVENTORY]", directory.name,
            "archives", len(archives),
            "protocol", rec["protocol_exists"],
            flush=True
        )

    # Other archives are inventoried by path only.
    # No unverified validation/reserved trajectories are opened.

    return results


def load_archive(entry):

    path = Path(entry["archive"])

    assert path.parent in (
        DATA,
        v.ROOT/"hrwm_cross_scale_bridge8_v3"
    )

    assert v.sha(path) == entry["npz_sha256"]
    assert v.sha(entry["metadata"]) == entry["metadata_sha256"]

    source = entry["entry"]

    assert v.sha(source["file"]) == source["sha256"]

    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}

    a["_ot"] = {
        int(t): i for i, t in enumerate(a["obs_tick"])
    }

    a["_pt"] = {
        int(t): i for i, t in enumerate(a["physical_tick"])
    }

    a["_key"] = (
        int(source["root_priority"]),
        int(source["child_priority"])
    )

    assert len(a["executed_actions"]) == entry["steps"]

    assert np.array_equal(
        a["core_tick_before"], a["obs_tick"]
    )

    assert np.array_equal(
        a["core_tick_after"], a["obs_tick"]+5
    )

    return a


def load_model(fold, mode):

    cp = MODELS/f"fold{fold}_{mode}.pt"
    rp = MODELS/f"fold{fold}_{mode}.json"

    result = v.read(rp)

    assert result["checkpoint_sha256"] == v.sha(cp)

    # Constructor statistics are overwritten by the
    # verified checkpoint's actual training-fold buffers.
    dummy = {
        "x": torch.zeros(2, 4, v.D),
        "g": torch.zeros(2, v.G),
        "z": torch.zeros(2, v.G),
        "motor": torch.zeros(2, 125)
    }

    m = f.Fine(
        dummy,
        torch.arange(2),
        masked=(mode == "masked")
    )

    m.load_state_dict(
        torch.load(
            cp, map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    return m.eval(), v.sha(cp)


def same_start(a, b, t):

    if t not in a["_ot"] or t not in b["_ot"]:
        return False, "missing_start_observation"

    if t not in a["_pt"] or t not in b["_pt"]:
        return False, "missing_start_physical"

    ia, ib = a["_ot"][t], b["_ot"][t]
    pa, pb = a["_pt"][t], b["_pt"][t]

    for k in OBS_FIELDS:
        if not np.array_equal(a[k][ia], b[k][ib]):
            return False, "observation_mismatch_"+k

    for k in a:
        if k.startswith("physical_object_"):
            if not np.array_equal(a[k][pa], b[k][pb]):
                return False, "physical_mismatch_"+k

    return True, None


def start_identity(a, t, x):

    pose = a["physical_object_pose"][a["_pt"][t]]

    pos = pose[:, :3]/.1

    costs = np.linalg.norm(
        x[None, :, :3] - pos[c.PERMS],
        axis=-1
    )

    order = np.argsort(costs.sum(1))

    best = costs[order[0]]
    margin = (
        costs[order[1]].sum()-best.sum()
    )

    # Same thresholds as the training loader.
    good = (
        best.max() <= .6
        and margin >= .2
    )

    # Stricter sensitivity subset: maximum 30 mm.
    strict = good and best.max() <= .3

    return (
        c.PERMS[order[0]],
        bool(good),
        bool(strict),
        float(best.max()*100),
        float(margin*100)
    )


def physical_endpoint(a, t, perm):

    i = a["_pt"][t]

    pos = (
        a["physical_object_pose"][i, perm, :3]
        .astype(np.float64)*1000
    )

    edge = (
        a["physical_object_support"][i]
        [perm][:, perm] > 0
    ).astype(np.float64)

    contacts = []

    for k in (
        "object_table_support",
        "object_hand_contacts",
        "object_ground_contacts"
    ):

        z = a["physical_"+k][i]

        z = (z.reshape(4, -1) > 0).any(1)

        contacts.append(z[perm])

    contacts = np.stack(contacts, -1)

    return pos, edge, contacts.astype(np.float64)


@torch.inference_mode()
def batched_new_rollout(model, x, g, motors):

    xx = torch.as_tensor(
        np.repeat(x[None], 2, axis=0),
        dtype=torch.float32
    )

    gg = torch.as_tensor(
        np.repeat(g[None], 2, axis=0),
        dtype=torch.float32
    )

    aa = torch.as_tensor(
        motors.reshape(2, -1, 125),
        dtype=torch.float32
    )

    for j in range(aa.shape[1]):

        o = model(xx, gg, aa[:, j])

        xx, gg = o["y"], o["z"]

    return dict(
        belief=(
            o["y"][:, :, :3].numpy()*100
        ),
        physical=o["physical"].numpy()*100,
        edge=o["edge"].sigmoid().numpy(),
        contacts=o["contacts"].sigmoid().numpy()
    )


@torch.inference_mode()
def new_rollout(model, x, g, motors):
    """Evaluate both branches through identical
    single-sample computational paths."""

    motors = np.asarray(motors, dtype=np.float32)

    assert motors.ndim == 4
    assert motors.shape[0] == 2
    assert motors.shape[2:] == (5, 25)
    assert np.isfinite(motors).all()

    # Diagnose the original batched discrepancy.
    if model.masked:
        batched = batched_new_rollout(
            model, x, g, motors
        )

        diffs = {
            k: float(
                np.max(np.abs(z[0] - z[1]))
            )
            for k, z in batched.items()
        }

        worst = max(diffs.values())

        if worst > 1e-6:
            count = getattr(
                new_rollout, "batch_mismatches", 0
            ) + 1

            new_rollout.batch_mismatches = count

            if count <= 5:
                print(
                    "[BATCH NUMERICAL AUDIT]",
                    json.dumps(diffs),
                    flush=True
                )

    outputs = []

    for branch in range(2):

        xx = torch.as_tensor(
            np.array(x, copy=True)[None],
            dtype=torch.float32
        )

        gg = torch.as_tensor(
            np.array(g, copy=True)[None],
            dtype=torch.float32
        )

        actions = torch.as_tensor(
            np.ascontiguousarray(
                motors[branch].reshape(-1, 125)
            ),
            dtype=torch.float32
        )

        for j in range(actions.shape[0]):

            o = model(
                xx, gg, actions[j:j+1]
            )

            xx, gg = o["y"], o["z"]

        outputs.append(dict(
            belief=(
                o["y"][0, :, :3].numpy()*100
            ),
            physical=(
                o["physical"][0].numpy()*100
            ),
            edge=o["edge"][0].sigmoid().numpy(),
            contacts=(
                o["contacts"][0].sigmoid().numpy()
            )
        ))

    result = {
        k: np.stack([
            outputs[0][k], outputs[1][k]
        ])
        for k in outputs[0]
    }

    assert all(
        np.isfinite(z).all()
        for z in result.values()
    )

    # Stronger than the original tolerance check:
    # require exact equality for the masked model.
    if model.masked:

        differences = {
            k: float(
                np.max(np.abs(z[0] - z[1]))
            )
            for k, z in result.items()
        }

        assert all(
            np.array_equal(z[0], z[1])
            for z in result.values()
        ), (
            "Masked model differs under independent "
            "single-sample inference",
            differences
        )

        if not getattr(
            new_rollout, "exact_check_reported", False
        ):
            print(
                "[PASS] Exact masked-action invariance "
                "under independent inference",
                flush=True
            )

            new_rollout.exact_check_reported = True

    return result



def original_rollout(wm, a, t, motors):

    i = a["_ot"][t]

    def repeat(k):

        return np.repeat(
            np.asarray(a[k][i])[None],
            2, axis=0
        ).copy()

    x = repeat("filter_x").astype(np.float32)
    p = repeat("filter_p").astype(np.float32)
    vel = repeat("filter_v").astype(np.float32)
    size = repeat("filter_size").astype(np.float32)
    q = repeat("filter_q").astype(np.float32)

    history = repeat("history").astype(np.float32)
    ages = repeat("ages")

    rigid = x.copy()

    # Mode 1 is the held-object mode.
    # Keep its initial probability fixed.
    held = p[:, :, 1:2].copy()

    assert float(wm.SCALE) == .1

    with torch.inference_mode():

        for j in range(motors.shape[1]):

            block = motors[:, j].astype(np.float32)

            nq = np.stack([
                wm.command_update(q[k], block[k])
                for k in range(2)
            ])

            delta = (
                (nq[:, :3]-q[:, :3])/wm.SCALE
            ).astype(np.float32)

            rigid += held*delta[:, None, :]

            nx, np_ = wm.transition(
                "temporal_action_blind_2031",
                x, p, vel, size, q,
                block, delta, history
            )

            nx = np.asarray(nx, dtype=np.float32)
            np_ = np.asarray(np_, dtype=np.float32)

            assert nx.shape == (2, 4, 3)
            assert np_.shape == (2, 4, 3)

            nv = nx-x
            ages = ages+1

            local = np.concatenate([
                nx, np_, nv, size,
                np.zeros((2, 4, 1), np.float32),
                np.minimum(ages[..., None], 40)/40.
            ], axis=-1)

            glob = np.concatenate([
                nq, block.reshape(2, 125)
            ], axis=-1)

            token = np.concatenate([
                local,
                np.repeat(glob[:, None], 4, axis=1)
            ], axis=-1).astype(np.float32)

            assert token.shape == (2, 4, 164)

            history = np.concatenate([
                history[:, 1:], token[:, None]
            ], axis=1)

            x, p, vel, q = nx, np_, nv, nq

    return x*100, rigid*100


def effect_metrics(pred, actual):

    pred = np.asarray(pred, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)

    assert pred.shape == actual.shape == (4, 3)

    assert np.isfinite(pred).all()
    assert np.isfinite(actual).all()

    mag = np.linalg.norm(actual, axis=-1)
    pmag = np.linalg.norm(pred, axis=-1)

    err = np.linalg.norm(pred-actual, axis=-1)

    active = mag > 5

    result = dict(
        error_mm=float(err.mean()),
        actual_effect_mm=float(mag.mean()),
        predicted_effect_mm=float(pmag.mean()),
        active_objects=int(active.sum())
    )

    if active.any():

        cosine = (
            (pred*actual).sum(-1)
            / np.maximum(pmag*mag, 1e-8)
        )

        result.update(
            active_error_mm=float(err[active].mean()),
            active_cosine=float(
                cosine[active].clip(-1, 1).mean()
            ),
            active_actual_mm=float(
                mag[active].mean()
            )
        )

    if (~active).any():

        result["inactive_error_mm"] = float(
            err[~active].mean()
        )

    return result


def contact_metrics(pred, actual_edge, actual_contacts):

    de = pred["edge"][1]-pred["edge"][0]
    dc = pred["contacts"][1]-pred["contacts"][0]

    changed = np.concatenate([
        actual_edge[OFF],
        actual_contacts.reshape(-1)
    ])

    forecast = np.concatenate([
        de[OFF], dc.reshape(-1)
    ])

    result = dict(
        contact_effect_mse=float(
            np.mean((forecast-changed)**2)
        ),
        contact_zero_mse=float(
            np.mean(changed**2)
        ),
        contact_changes=int(
            np.count_nonzero(changed)
        )
    )

    active = changed != 0

    if active.any():

        result["changed_contact_mse"] = float(
            np.mean(
                (forecast[active]-changed[active])**2
            )
        )

        result["changed_contact_direction"] = float(
            np.mean(
                np.sign(forecast[active])
                == np.sign(changed[active])
            )
        )

    return result


def mean_dict(rows):

    keys = sorted(set().union(
        *(r.keys() for r in rows)
    ))

    return {
        k: float(np.mean([
            r[k] for r in rows if k in r
        ]))
        for k in keys
    }


def paired(a, b):

    common = sorted(set(a)&set(b))

    if not common:
        return None

    d = np.array([
        a[s]-b[s] for s in common
    ])

    rng = np.random.default_rng(v.SEED)

    ix = rng.integers(
        len(d), size=(10000, len(d))
    )

    return dict(
        delta=float(d.mean()),
        ci95=np.percentile(
            d[ix].mean(1), [2.5, 97.5]
        ).tolist(),
        scenes=len(d)
    )


def summarize(rows, strict=False):

    result = {}

    for h in HORIZONS:

        selected = [
            r for r in rows
            if r["h"] == h
            and (not strict or r["strict_identity"])
        ]

        if not selected:
            continue

        by = defaultdict(list)

        for r in selected:

            for method, metrics in r["metrics"].items():

                by[r["seed"], method].append(metrics)

        means = defaultdict(dict)

        for (seed, method), metrics in by.items():

            means[method][seed] = mean_dict(metrics)

        rec = dict(
            pairs=len(selected),
            scenes=len({r["seed"] for r in selected}),
            informative_pairs=sum(
                r["metrics"]["zero"]["active_objects"] > 0
                for r in selected
            ),
            contact_change_pairs=sum(
                r["metrics"]["action"]["contact_changes"] > 0
                for r in selected
            ),
            means={},
            paired={}
        )

        for method, scenes in means.items():

            rec["means"][method] = mean_dict(
                list(scenes.values())
            )

        def extract(method, metric):

            return {
                s: r[metric]
                for s, r in means[method].items()
                if metric in r
            }

        for baseline in (
            "zero", "masked", "original", "rigid"
        ):

            if baseline not in means:
                continue

            for metric in (
                "error_mm",
                "active_error_mm",
                "inactive_error_mm"
            ):

                rec["paired"][
                    "action_vs_"+baseline+"_"+metric
                ] = paired(
                    extract("action", metric),
                    extract(baseline, metric)
                )

        rec["paired"]["contact_action_vs_zero"] = paired(
            extract("action", "contact_effect_mse"),
            extract("action", "contact_zero_mse")
        )

        result[str(h)] = rec

    return result


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()

    torch.set_num_threads(2)

    assert args.out.resolve().is_relative_to(
        v.ROOT.resolve()
    )

    print("========== FROZEN MODEL AUDIT ==========")

    available = inventory()

    protocol = v.read(MODELS/"protocol.json")
    summary = v.read(MODELS/"summary.json")

    assert protocol["script_sha256"] == v.sha(f.__file__)
    assert protocol["loader_sha256"] == v.sha(c.__file__)

    assert (
        protocol["bridge_index_sha256"]
        == c.BRIDGE_SHA
        == v.sha(DATA/"bridge_index.json")
    )

    assert summary["scenes"] == 46
    assert summary["unique_fine"] == 58228
    assert summary["reserved_opened"] == 0

    idx = v.read(DATA/"bridge_index.json")
    folds = protocol["folds"]

    cfg = v.read(v.CFG)
    original_protocol = v.read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        | set(original_protocol["reserved_seeds"])
    )

    fold_of = {
        int(s): k
        for k, fold in enumerate(folds)
        for s in fold
    }

    assert len(fold_of) == 46
    assert sum(map(len, folds)) == 46
    assert len(idx) == 286

    groups = defaultdict(list)

    for entry in idx:

        s = int(entry["entry"]["seed"])

        assert s in fold_of
        assert s not in forbidden

        groups[s].append(entry)

    assert set(groups) == set(fold_of)

    checkpoints = {}

    for fold in range(len(folds)):

        for mode in ("action", "masked"):

            model, sha = load_model(fold, mode)

            # Verify this checkpoint was evaluated on
            # exactly the scene IDs assigned to its fold.
            rp = v.read(MODELS/f"fold{fold}_{mode}.json")

            assert {
                r["seed"] for r in rp["rows"]
            } == set(folds[fold])

            checkpoints[fold, mode] = model

            print(
                "[CHECKPOINT]", fold, mode, sha,
                flush=True
            )

    # Original baseline uses the unchanged released
    # implementation. No environment is constructed.

    wm = None
    original_status = "available"

    try:

        from assignment.training.planning import (
            structured_agent as original
        )

        original.load_components()

        assert callable(original.transition)
        assert callable(original.command_update)

        wm = original

    except Exception as ex:

        original_status = (
            type(ex).__name__+": "+str(ex)
        )

        print(
            "[BASELINE UNAVAILABLE]",
            original_status,
            flush=True
        )

    args.out.mkdir(parents=True, exist_ok=True)

    counters = Counter()
    rows = []

    print("\n========== MATCHED COUNTERFACTUALS ==========")

    for k, seed in enumerate(sorted(groups)):

        fold = fold_of[seed]

        action_model = checkpoints[fold, "action"]
        masked_model = checkpoints[fold, "masked"]

        arcs = [
            load_archive(e)
            for e in groups[seed]
        ]

        seen = set()

        before = len(rows)

        for a, b in itertools.combinations(arcs, 2):

            counters["branch_pairs"] += 1

            aa = a["executed_actions"]
            bb = b["executed_actions"]

            n = min(len(aa), len(bb))

            different = np.flatnonzero(
                np.any(aa[:n] != bb[:n], axis=1)
            )

            if not len(different):

                counters["no_motor_difference"] += 1
                continue

            divergence = int(different[0])

            # Last camera boundary at or before
            # the first differing motor command.
            t = divergence-divergence%5

            assert np.array_equal(aa[:t], bb[:t])

            ok, reason = same_start(a, b, t)

            if not ok:

                counters[reason] += 1
                continue

            x, g = c.observed(a, a["_ot"][t])

            perm, good, strict, match, margin = (
                start_identity(a, t, x)
            )

            if not good:

                counters["ambiguous_start_identity"] += 1
                continue

            counters["verified_start_pairs"] += 1

            for h in HORIZONS:

                end = t+5*h

                if end > n:

                    counters[
                        f"h{h}_insufficient_length"
                    ] += 1

                    continue

                if (
                    end not in a["_pt"]
                    or end not in b["_pt"]
                ):

                    counters[
                        f"h{h}_missing_endpoint"
                    ] += 1

                    continue

                motor = np.stack([
                    aa[t:end],
                    bb[t:end]
                ]).reshape(
                    2, h, 5, 25
                ).astype(np.float32)

                assert not np.array_equal(
                    motor[0], motor[1]
                )

                key = (
                    t,
                    digest(aa[:t]),
                    tuple(sorted((
                        digest(motor[0]),
                        digest(motor[1])
                    )))
                )

                # Duplicate prefixes/leaves cannot
                # contribute repeated identical pairs.
                if key in seen:

                    counters[
                        f"h{h}_duplicate"
                    ] += 1

                    continue

                seen.add(key)

                xa, ea, ca = physical_endpoint(
                    a, end, perm
                )

                xb, eb, cb = physical_endpoint(
                    b, end, perm
                )

                truth = xb-xa
                truth_edge = eb-ea
                truth_contact = cb-ca

                pa = new_rollout(
                    action_model, x, g, motor
                )

                pm = new_rollout(
                    masked_model, x, g, motor
                )

                assert all(
                    np.allclose(
                        z[0], z[1],
                        atol=1e-6, rtol=0
                    )
                    for z in pm.values()
                ), "Masked model depends on action"

                metrics = dict(
                    zero=effect_metrics(
                        np.zeros_like(truth), truth
                    ),
                    action=effect_metrics(
                        pa["physical"][1]
                        - pa["physical"][0],
                        truth
                    ),
                    masked=effect_metrics(
                        pm["physical"][1]
                        - pm["physical"][0],
                        truth
                    ),
                    action_belief_head=effect_metrics(
                        pa["belief"][1]
                        - pa["belief"][0],
                        truth
                    )
                )

                metrics["action"].update(
                    contact_metrics(
                        pa, truth_edge, truth_contact
                    )
                )

                if wm is not None:

                    orig, rigid = original_rollout(
                        wm, a, t, motor
                    )

                    metrics["original"] = effect_metrics(
                        orig[1]-orig[0], truth
                    )

                    metrics["rigid"] = effect_metrics(
                        rigid[1]-rigid[0], truth
                    )

                # Compare to future observed beliefs
                # separately from actual physical labels.
                if (
                    end in a["_ot"]
                    and end in b["_ot"]
                ):

                    obs_truth = (
                        b["filter_x"][b["_ot"][end]]
                        - a["filter_x"][a["_ot"][end]]
                    )*100

                    metrics["observed_action"] = (
                        effect_metrics(
                            pa["belief"][1]
                            - pa["belief"][0],
                            obs_truth
                        )
                    )

                    metrics["observed_zero"] = (
                        effect_metrics(
                            np.zeros_like(obs_truth),
                            obs_truth
                        )
                    )

                rows.append(dict(
                    seed=seed,
                    fold=fold,
                    branches=[a["_key"], b["_key"]],
                    t=t,
                    divergence=divergence,
                    h=h,
                    strict_identity=strict,
                    start_max_match_mm=match,
                    start_assignment_margin_mm=margin,
                    metrics=metrics
                ))

        print(
            "[SCENE]", k+1, "/", len(groups),
            seed,
            "eligible comparisons", len(rows)-before,
            flush=True
        )

    assert rows, (
        "No compatible matched counterfactuals. "
        "Do not interpret this as model failure."
    )

    report = dict(
        evaluation="frozen_model_recorded_action_counterfactual",
        primary="h1 physical effect error vs zero",
        secondary="h8/h16 conditional sequence effects",
        scenes_total=len(groups),
        counters=dict(counters),
        results=summarize(rows),
        strict_identity_results=summarize(
            rows, strict=True
        ),
        original_baseline_status=original_status,
        inventory=available,
        training=False,
        new_simulations=0,
        reserved_trajectories_opened=0,
        original_validation_trajectories_opened=0,
        identity_note=(
            "Start geometry matching with fixed "
            "identity assignment throughout pair. "
            "Assumes simulator object array order "
            "persists across branches and time. "
            "Not independently certified."
        ),
        limitation=(
            "Repeated development population. "
            "Recorded alternative motor sequences "
            "may incorporate feedback after divergence. "
            "No unrestricted action optimization tested."
        )
    )

    c.atomic(args.out/"rows.json", rows)
    c.atomic(args.out/"summary.json", report)

    print("\n========== COVERAGE ==========")

    print(json.dumps(dict(counters), indent=2))

    print("\n========== COUNTERFACTUAL RESULTS ==========")

    print(json.dumps(
        report["results"], indent=2
    ))

    print("\n========== STRICT IDENTITY SUBSET ==========")

    print(json.dumps(
        report["strict_identity_results"],
        indent=2
    ))

    print("\n[PASS] Models retrained: 0")
    print("[PASS] New simulations: 0")
    print("[PASS] Reserved trajectories opened: 0")

    print(
        "[BASELINE STATUS]", original_status
    )

    print("[SAVED]", args.out/"summary.json")


if __name__ == "__main__":
    main()
