"""Frozen counterfactual evaluation of expanded local ContactWM.

No simulation, training, or collection.
Evaluate existing isolated motor intervention archives.
Compare learned effects against analytical controls.
"""

import hashlib
import itertools
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import hrwm_expanded_fine_v1 as expanded
from . import hrwm_fine_repair_v1 as f
from . import hrwm_cross_scale_train_v1 as c

from assignment.training.planning import structured_agent as wm

v = c.v

ROOT = Path("experiments/contactwm_mpc/runs")

TRAINED = ROOT / "hrwm_expanded_fine_v1"
OLD = ROOT / "hrwm_fine_repair_v1"
SOURCE = ROOT / "hrwm_single_intervention_v1"
OUT = ROOT / "hrwm_expanded_fine_cf_v1"

ARMS = (
    "frozen",
    "continued",
    "expanded",
    "expanded_exact_q",
)

METHODS = (
    "nominal",
    "explore_a",
    "explore_b",
)

HORIZONS = (5, 20, 40, 80)

OBS_FIELDS = (
    "history",
    "visible",
    "ages",
    "filter_x",
    "filter_p",
    "filter_v",
    "filter_size",
    "filter_q",
)

PHYSICAL = (
    "object_pose",
    "object_velocity",
    "object_bounds",
    "object_support",
    "object_table_support",
    "object_hand_contacts",
    "object_ground_contacts",
    "object_hand_normal_force",
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def sha(p):
    return v.sha(p)


def read(p):
    return v.read(p)


def save(p, value):
    c.atomic(p, value)


def release_check():
    subprocess.run(
        [
            "sha256sum", "--quiet", "-c",
            "releases/structured-wm-2.82/SHA256SUMS"
        ],
        check=True
    )


def inventory():

    summary = read(TRAINED / "summary.json")
    protocol = read(TRAINED / "protocol.json")

    assert summary["complete"]
    assert summary["trained_models"] == 12
    assert summary["unique_transitions"] == 164732

    train = set(protocol["expanded_train"])
    valid = set(protocol["local_validation"])

    protected = set(read(
        ROOT / "hrwm_development200_v1/protocol.json"
    )["protected_seeds"])

    global_eval = set(read(
        ROOT / "hrwm_global_scaling_v1/protocol.json"
    )["evaluation"])

    forbidden = (
        train | valid | protected | global_eval
    )

    paths = sorted(
        (SOURCE / "development").glob(
            "*/verified_group.json"
        )
    )

    assert len(paths) == 22, (
        "Unexpected source group inventory",
        len(paths)
    )

    eligible = []
    excluded = []

    for p in paths:

        seed = int(p.parent.name)

        if seed in forbidden:
            excluded.append(seed)
            continue

        record = read(p)

        assert record["verified"]
        assert int(record["seed"]) == seed

        assert len(record["episodes"]) == 3

        eligible.append((p, record))

    assert eligible

    print("[SOURCE GROUPS]", len(paths))
    print("[ELIGIBLE GROUPS]", len(eligible))
    print("[EXCLUDED OVERLAP]", excluded)

    return eligible, protocol


def load_models():

    models = {}
    hashes = {}

    dummy = {
        "x": torch.zeros(2, 4, v.D),
        "g": torch.zeros(2, v.G),
        "z": torch.zeros(2, v.G),
        "motor": torch.zeros(2, 125),
    }

    for arm in ARMS:

        members = []

        for fold in range(4):

            if arm == "frozen":

                cp = OLD / f"fold{fold}_action.pt"
                rp = OLD / f"fold{fold}_action.json"

            else:

                cp = TRAINED / f"fold{fold}_{arm}.pt"
                rp = TRAINED / f"fold{fold}_{arm}.json"

            meta = read(rp)

            digest = sha(cp)

            assert digest == meta["checkpoint_sha256"]

            m = f.Fine(
                dummy,
                torch.arange(2),
                masked=False,
            ).to(DEVICE)

            m.load_state_dict(
                torch.load(
                    cp,
                    map_location=DEVICE,
                    weights_only=True,
                ),
                strict=True,
            )

            m.eval()

            members.append(m)

            hashes[str(cp)] = digest
            hashes[str(rp)] = sha(rp)

        models[arm] = members

        print("[LOADED]", arm, len(members))

    return models, hashes


def load_episode(directory, row):

    method = row["method"]

    path = directory / f"{method}.npz"
    meta_path = directory / f"{method}.json"

    assert sha(path) == row["npz_sha256"]

    meta = read(meta_path)

    assert meta["executed_actions_verified"]
    assert meta["official_episode_score_verified"]

    with np.load(path, allow_pickle=False) as z:
        raw = {k:z[k] for k in z.files}

    tick = raw["tick"].astype(np.int64)

    actions = raw["executed_actions"]

    assert actions.shape == (
        int(meta["executed_ticks"]), 25
    )

    assert np.all(np.diff(tick) == 5)

    assert np.array_equal(
        raw["action_block"],
        actions[tick[:, None] + np.arange(5)],
    )

    assert np.allclose(
        raw["command_q_next"][:-1],
        raw["obs_q"][1:],
        atol=1e-6,
        rtol=0,
    )

    assert raw["obs_history"].shape == (
        len(tick), 8, 4, 164
    )

    assert int(
        raw["official_placed_ticks"].max()
    ) == int(meta["peak"])

    assert int(
        raw["official_count_ticks"][-1]
    ) == int(meta["final"])

    a = dict(
        obs_tick=tick,
        physical_tick=tick,
        history=raw["obs_history"],
        visible=raw["obs_visible"],
        ages=raw["obs_ages"],
        executed_actions=actions,
        frame_hash=raw["frame_hash"],
        action_prefix_hash=raw["action_prefix_hash"],
        modified_ticks=raw["modified_ticks"],
        meta=meta,
        _ot={
            int(t):i for i,t in enumerate(tick)
        },
    )

    for k in ("x","p","v","size","q"):
        a["filter_"+k] = raw["obs_"+k]

    for k in PHYSICAL:
        a["physical_"+k] = raw["label_"+k]

    for k in OBS_FIELDS:
        assert len(a[k]) == len(tick)

    return a


def verify_start(a, b, t):

    ia, ib = a["_ot"][t], b["_ot"][t]

    np.testing.assert_array_equal(
        a["executed_actions"][:t],
        b["executed_actions"][:t],
    )

    for k in (
        "frame_hash",
        "action_prefix_hash",
    ) + OBS_FIELDS:

        np.testing.assert_array_equal(
            a[k][ia], b[k][ib],
            err_msg=k,
        )

    for k in PHYSICAL:

        np.testing.assert_array_equal(
            a["physical_"+k][ia],
            b["physical_"+k][ib],
            err_msg=k,
        )

    x, g = c.observed(a, ia)
    xb, gb = c.observed(b, ib)

    np.testing.assert_array_equal(x, xb)
    np.testing.assert_array_equal(g, gb)

    return x, g


def initial_identity(a, t, x):

    pose = a["physical_object_pose"][
        a["_ot"][t]
    ]

    pos = pose[:, :3] / .1

    costs = np.linalg.norm(
        x[None, :, :3] - pos[c.PERMS],
        axis=-1,
    )

    order = np.argsort(costs.sum(1))

    best = costs[order[0]]

    margin = (
        costs[order[1]].sum() - best.sum()
    )

    good = bool(
        best.max() <= .6
        and margin >= .2
    )

    strict = bool(
        good and best.max() <= .3
    )

    return (
        c.PERMS[order[0]],
        good,
        strict,
    )


def endpoint(a, tick, perm):

    i = a["_ot"][tick]

    position = (
        a["physical_object_pose"][i, perm, :3]
        .astype(np.float64) * 1000
    )

    edge = (
        a["physical_object_support"][i]
        [perm][:, perm] > 0
    ).astype(np.float64)

    contacts = []

    for k in (
        "object_table_support",
        "object_hand_contacts",
        "object_ground_contacts",
    ):

        z = a["physical_"+k][i]

        z = (
            z.reshape(4, -1) > 0
        ).any(1)

        contacts.append(z[perm])

    return dict(
        position=position,
        edge=edge,
        contacts=np.stack(
            contacts, -1
        ).astype(np.float64),
    )


def tensor(x):
    return torch.as_tensor(
        x,
        dtype=torch.float32,
        device=DEVICE,
    )


@torch.inference_mode()
def rollout(models, x, g, motors, exact=False):

    predictions = []

    for model in models:

        xx = tensor(x)[None]
        gg = tensor(g)[None]

        q = g[:25].astype(
            np.float64
        ).copy()

        for block in motors:

            o = model(
                xx, gg,
                tensor(block.reshape(1,125)),
            )

            xx, gg = o["y"], o["z"]

            if exact:

                # Crucially, no archived future q
                # enters this prediction.

                q = wm.command_update(q, block)

                gg = torch.cat([
                    tensor(q)[None],
                    gg[:,25:]
                ], dim=-1)

        predictions.append({
            "position":
                o["physical"][0].cpu().numpy()*100,
            "edge":
                o["edge"][0].sigmoid().cpu().numpy(),
            "contacts":
                o["contacts"][0].sigmoid().cpu().numpy(),
        })

    return {
        k: np.mean(
            [p[k] for p in predictions],
            axis=0
        )
        for k in predictions[0]
    }


def rigid_effect(x, g, ma, mb):

    def final_q(motors):

        q = g[:25].astype(
            np.float64
        ).copy()

        for block in motors:
            q = wm.command_update(q, block)

        return q

    qa = final_q(ma)
    qb = final_q(mb)

    delta = (
        qa[:3]-qb[:3]
    )*1000

    held = x[:,7:8].astype(
        np.float64
    )

    return held*delta[None,:]


def effects(pred, actual):

    p = pred.reshape(-1,3)
    a = actual.reshape(-1,3)

    error = np.linalg.norm(
        p-a, axis=-1
    )

    magnitude = np.linalg.norm(
        a, axis=-1
    )

    active = magnitude > 1.

    result = {
        "effect_error_mm":float(
            error.mean()
        ),
        "actual_effect_mm":float(
            magnitude.mean()
        ),
        "predicted_effect_mm":float(
            np.linalg.norm(
                p, axis=-1
            ).mean()
        ),
    }

    if active.any():

        result["active_effect_error_mm"] = float(
            error[active].mean()
        )

        pa = p[active]
        aa = a[active]

        dot = np.sum(pa*aa, axis=-1)

        den = (
            np.linalg.norm(pa, axis=-1)
            * np.linalg.norm(aa, axis=-1)
        )

        cosine = np.divide(
            dot,
            den,
            out=np.zeros_like(dot),
            where=den>1e-9,
        )

        result["active_direction_cosine"] = float(
            cosine.mean()
        )

    return result


def mean_records(records):

    acc = defaultdict(list)

    for r in records:

        for k,z in r.items():

            if z is not None:
                acc[k].append(float(z))

    return {
        k:float(np.mean(z))
        for k,z in acc.items()
        if z
    }


def summarize(rows):

    result = {}

    for subset in ("all","strict"):

        result[subset] = {}

        for h in HORIZONS:

            eligible = [
                r for r in rows
                if r["horizon"] == h
                and (
                    subset == "all"
                    or r["strict_identity"]
                )
            ]

            if not eligible:
                continue

            scene_rows = defaultdict(list)

            for r in eligible:
                scene_rows[r["seed"]].append(r)

            result[subset][str(h)] = {
                "pairs":len(eligible),
                "scenes":len(scene_rows),
                "means":{},
                "paired":{},
            }

            out = result[subset][str(h)]

            scene_metrics = {}

            for arm in (
                "zero",
                "rigid",
            ) + ARMS:

                scene_metrics[arm] = {
                    seed:mean_records([
                        r["metrics"][arm]
                        for r in group
                    ])
                    for seed,group in scene_rows.items()
                }

                out["means"][arm] = mean_records(
                    list(scene_metrics[arm].values())
                )

            comparisons = (
                ("expanded", "frozen"),
                ("expanded", "continued"),
                ("expanded_exact_q", "expanded"),
                ("expanded_exact_q", "frozen"),
                ("expanded", "zero"),
                ("expanded", "rigid"),
                ("expanded_exact_q", "zero"),
                ("expanded_exact_q", "rigid"),
            )

            for a,b in comparisons:

                key = a+"_vs_"+b

                out["paired"][key] = {}

                seeds = sorted(scene_rows)

                for metric in (
                    "effect_error_mm",
                    "active_effect_error_mm",
                    "active_direction_cosine",
                    "contact_effect_mse",
                    "hand_effect_mse",
                    "support_effect_mse",
                ):

                    aa = [
                        scene_metrics[a][s].get(metric)
                        for s in seeds
                    ]

                    bb = [
                        scene_metrics[b][s].get(metric)
                        for s in seeds
                    ]

                    z = f.paired(aa,bb)

                    if z is not None:
                        out["paired"][key][metric] = z

    return result


def main():

    release_check()

    torch.set_num_threads(2)

    print("[DEVICE]", DEVICE)

    groups, training_protocol = inventory()

    models, hashes = load_models()

    wm.load_components()

    assert all(
        hasattr(wm,k)
        for k in ("scale","low","high")
    )

    for path in (
        Path(__file__),
        Path(wm.__file__),
        Path(c.__file__),
        Path(f.__file__),
        TRAINED/"protocol.json",
        TRAINED/"summary.json",
    ):
        hashes[str(path)] = sha(path)

    for path, group in groups:

        hashes[str(path)] = sha(path)

        for row in group["episodes"]:

            p = path.parent / (
                row["method"]+".npz"
            )

            assert sha(p) == row["npz_sha256"]

            hashes[str(p)] = sha(p)

            mp = p.with_suffix(".json")
            hashes[str(mp)] = sha(mp)

    manifest = {
        "source_hashes":hashes,
        "seeds":[
            int(g["seed"])
            for p,g in groups
        ],
        "arms":list(ARMS),
        "horizons":list(HORIZONS),
        "device":str(DEVICE),
        "new_training":False,
        "new_simulations":0,
        "new_collection":0,
        "identity_threshold_mm":60,
        "strict_identity_threshold_mm":30,
        "identity_margin_mm":20,
        "active_effect_threshold_mm":1,
        "evaluation_type":
            "reused counterfactual development cohort",
    }

    OUT.mkdir(parents=True,exist_ok=True)

    pp = OUT/"protocol.json"

    if pp.exists():
        assert read(pp)==manifest
    else:
        assert not any(OUT.iterdir())
        save(pp,manifest)

    rows = []
    exclusions = defaultdict(int)

    for i,(path,group) in enumerate(groups,1):

        seed = int(group["seed"])
        phase = group["phase"]

        print(
            "\n========== SCENE",
            i,"/",len(groups),seed,phase,
            "==========",
            flush=True
        )

        episodes = {
            row["method"]:
                load_episode(path.parent,row)
            for row in group["episodes"]
        }

        assert set(episodes)==set(METHODS)

        t = int(
            episodes["nominal"]["meta"]["anchor_tick"]
        )

        for method,a in episodes.items():

            assert int(
                a["meta"]["anchor_tick"]
            ) == t

            modified = a["modified_ticks"]

            assert np.all(
                (modified>=t)&(modified<t+5)
            )

            if method=="nominal":
                assert len(modified)==0

        for ma,mb in itertools.combinations(
            METHODS,2
        ):

            a,b = episodes[ma],episodes[mb]

            x,g = verify_start(a,b,t)

            perm,good,strict = initial_identity(
                a,t,x
            )

            if not good:

                exclusions["ambiguous_identity"]+=1
                continue

            if np.array_equal(
                a["executed_actions"][t:t+5],
                b["executed_actions"][t:t+5],
            ):

                exclusions["identical_actions"]+=1
                continue

            for h in HORIZONS:

                end=t+h

                if not (
                    end in a["_ot"]
                    and end in b["_ot"]
                ):

                    exclusions[
                        f"unavailable_h{h}"
                    ]+=1

                    continue

                motors_a = a["executed_actions"][
                    t:end
                ].reshape(-1,5,25)

                motors_b = b["executed_actions"][
                    t:end
                ].reshape(-1,5,25)

                ea = endpoint(a,end,perm)
                eb = endpoint(b,end,perm)

                actual = {
                    k:ea[k]-eb[k]
                    for k in ea
                }

                result = {
                    "zero":effects(
                        np.zeros((4,3)),
                        actual["position"],
                    ),
                    "rigid":effects(
                        rigid_effect(
                            x,g,motors_a,motors_b
                        ),
                        actual["position"],
                    ),
                }

                # A no-change baseline for contact
                # and support effects.

                off = ~np.eye(4,dtype=bool)

                result["zero"].update({
                    "contact_effect_mse":
                        float(np.mean(
                            actual["contacts"]**2
                        )),
                    "hand_effect_mse":
                        float(np.mean(
                            actual["contacts"][:,1]**2
                        )),
                    "support_effect_mse":
                        float(np.mean(
                            actual["edge"][off]**2
                        )),
                })

                for arm in ARMS:

                    pa = rollout(
                        models[arm],x,g,motors_a,
                        exact=(
                            arm=="expanded_exact_q"
                        ),
                    )

                    pb = rollout(
                        models[arm],x,g,motors_b,
                        exact=(
                            arm=="expanded_exact_q"
                        ),
                    )

                    pred = {
                        k:pa[k]-pb[k]
                        for k in pa
                    }

                    r = effects(
                        pred["position"],
                        actual["position"],
                    )

                    contact_error = (
                        pred["contacts"]
                        -actual["contacts"]
                    )**2

                    edge_error = (
                        pred["edge"]
                        -actual["edge"]
                    )**2

                    r.update({
                        "contact_effect_mse":
                            float(contact_error.mean()),
                        "hand_effect_mse":
                            float(
                                contact_error[:,1].mean()
                            ),
                        "support_effect_mse":
                            float(edge_error[off].mean()),
                    })

                    result[arm] = r

                rows.append({
                    "seed":seed,
                    "phase":phase,
                    "pair":[ma,mb],
                    "anchor_tick":t,
                    "horizon":h,
                    "strict_identity":strict,
                    "metrics":result,
                })

        save(OUT/"partial_rows.json",rows)

        print(
            "[PROGRESS]",
            "scene",seed,
            "matched horizon pairs",len(rows),
            "exclusions",dict(exclusions),
            flush=True,
        )

    assert rows

    report = summarize(rows)

    report.update({
        "complete":True,
        "eligible_source_scenes":len(groups),
        "evaluated_scenes":len({
            r["seed"] for r in rows
        }),
        "matched_horizon_pairs":len(rows),
        "exclusions":dict(exclusions),
        "training":False,
        "new_simulations":0,
        "closed_loop_tested":False,
        "limitations":[
            "Reused development intervention cohort.",
            "Identity matched conservatively at anchor.",
            "Physical indexing assumed persistent.",
            "Later horizons use recorded feedback actions.",
            "No future actions are available to live MPC.",
            "Historical exposure of every inherited "
            "component is not certified.",
        ],
    })

    for path,digest in hashes.items():
        assert sha(path)==digest,path

    release_check()

    save(OUT/"rows.json",rows)
    save(OUT/"summary.json",report)

    print("\n========== KEY RESULTS ==========")

    for subset in ("all","strict"):

        print("\n[IDENTITY SUBSET]",subset)

        for horizon,r in report[subset].items():

            print(
                "\n[HORIZON]",horizon,
                "scenes",r["scenes"],
                "pairs",r["pairs"],
            )

            for arm,z in r["means"].items():

                print(
                    "[MODEL]",arm,
                    json.dumps({
                        k:round(value,7)
                        for k,value in z.items()
                    }),
                )

            for arm,z in r["paired"].items():

                if "effect_error_mm" in z:

                    print(
                        "[PAIRED]",arm,
                        json.dumps(
                            z["effect_error_mm"]
                        ),
                    )

    print(
        "\n[EXCLUSIONS]",
        json.dumps(dict(exclusions))
    )

    print("[PASS] All model hashes unchanged")
    print("[PASS] Matched visual and physical prefixes")
    print("[PASS] Existing intervention archives unchanged")
    print("[PASS] No additional training")
    print("[PASS] No additional simulations")
    print("[PASS] Frozen 2.82 release intact")


if __name__=="__main__":

    try:
        main()
    finally:
        release_check()
