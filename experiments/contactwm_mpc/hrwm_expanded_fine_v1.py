"""Expanded local ContactWM training.

No simulation or additional collection.
Inherited Fine architecture.
Scene-separated local development validation.
Matched optimizer budgets.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import hrwm_fine_repair_v1 as f
from . import hrwm_cross_scale_train_v1 as c

from assignment.training.planning import structured_agent as wm

v = c.v
ROOT = Path("experiments/contactwm_mpc/runs")

BRANCH = ROOT / "hrwm_local_expansion_v1"
NOMINAL = ROOT / "hrwm_local_nominal20_v1"
OLD = ROOT / "hrwm_fine_repair_v1"

HORIZONS = (1, 4, 8, 16)
EVAL_HORIZONS = (1, 8, 16)

KEYS = (
    "x", "g", "y", "z", "motor",
    "physical", "edge", "contacts", "good"
)

ARMS = (
    "continued",
    "expanded",
    "expanded_exact_q"
)

SEED = 2026121219


def sha(path):
    return v.sha(path)


def read(path):
    return v.read(path)


def save(path, obj):
    c.atomic(path, obj)


def verify_record(e, nominal=False):

    path = Path(e["archive"])
    meta = Path(e["metadata"])

    assert path.is_file()
    assert meta.is_file()

    assert sha(path) == e["npz_sha256"]
    assert sha(meta) == e["metadata_sha256"]

    if not nominal:
        source = e["entry"]

        assert sha(source["file"]) == source["sha256"]

    return path


def inventory():

    bs = read(BRANCH / "summary.json")
    ns = read(NOMINAL / "summary.json")

    assert bs["complete"]
    assert bs["exact_replay"]
    assert bs["episodes"] == 782
    assert bs["scenes"] == 140

    assert ns["complete"]
    assert ns["exact_nominal_replay"]
    assert ns["episodes"] == 20
    assert ns["combined_local_episodes"] == 802

    for s in (bs, ns):
        assert s["evaluation_trajectories_opened"] == 0
        assert s["protected_trajectories_opened"] == 0

    bp = BRANCH / "bridge_index.json"
    np_ = NOMINAL / "nominal_index.json"

    assert sha(bp) == bs["bridge_index_sha256"]
    assert sha(np_) == ns["nominal_index_sha256"]

    branch = read(bp)
    nominal = read(np_)

    assert len(branch) == 782
    assert len(nominal) == 20

    branch_seeds = {
        int(e["entry"]["seed"])
        for e in branch
    }

    nominal_seeds = {
        int(e["seed"]) for e in nominal
    }

    assert len(branch_seeds) == 140
    assert len(nominal_seeds) == 20
    assert not branch_seeds & nominal_seeds

    cfg = read(
        ROOT / "hrwm_multiscale_v2/configuration.json"
    )

    protected = (
        set(cfg["reserved"])
        | set(cfg["macro_validation"])
    )

    assert not (
        (branch_seeds | nominal_seeds) & protected
    )

    # Existing global evaluation cohort.
    # Hard-coded from the completed fixed evaluation
    # protocol, not selected using local outcomes.

    global_eval = {
        107, 3415, 7760, 8628, 8928, 9409,
        15502, 16656, 24553, 25653, 27711,
        28452, 32458, 32537, 32701, 35707,
        38162, 39551, 43011, 44005, 49234,
        56420, 58271, 58545, 60267, 60562,
        61473, 64599, 65626, 67660, 69673,
        70978, 71497, 73715, 73956, 78594,
        93668, 94110, 96778, 97616
    }

    assert len(global_eval) == 40

    assert not (
        (branch_seeds | nominal_seeds)
        & global_eval
    )

    return branch, nominal, branch_seeds, nominal_seeds


def original_data():

    _, _, _, _, seeds, fine, chains, bridges = c.load()

    assert len(seeds) == 46
    assert len(fine) == 58228
    assert len(bridges) == 10009

    paths = {
        1: [(i,) for i in range(len(fine))],
        4: [tuple(p) for p in chains],
        8: [
            tuple(b["ids"]) for b in bridges
            if len(b["ids"]) == 8
        ],
        16: [
            tuple(b["ids"]) for b in bridges
            if len(b["ids"]) == 16
        ]
    }

    rows = [
        dict(seed=int(r["seed"]),
             **{k: r[k] for k in KEYS})
        for r in fine
    ]

    return rows, paths, set(map(int, seeds))


def load_additional(branch, nominal, original,
                    rows, paths):

    fmap = {}
    path_sets = {
        h: set() for h in HORIZONS
    }

    raw = 0
    observed = 0

    todo = [
        (e, False) for e in branch
        if int(e["entry"]["seed"]) not in original
    ]

    todo += [(e, True) for e in nominal]

    assert len(todo) == 516

    def add_path(ids):

        ids = tuple(ids)
        h = len(ids)

        if ids not in path_sets[h]:
            path_sets[h].add(ids)
            paths[h].append(ids)

    for n, (e, is_nominal) in enumerate(todo):

        seed = int(
            e["seed"] if is_nominal
            else e["entry"]["seed"]
        )

        path = verify_record(e, is_nominal)

        with np.load(path, allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}

        ot = {
            int(t): i
            for i, t in enumerate(a["obs_tick"])
        }

        pt = {
            int(t): i
            for i, t in enumerate(a["physical_tick"])
        }

        actions = a["executed_actions"]

        assert actions.shape == (e["steps"], 25)
        assert np.isfinite(actions).all()

        assert len(ot) == e["observed_frames"]
        assert np.all(np.diff(a["obs_tick"]) > 0)

        assert np.array_equal(
            a["core_tick_before"], a["obs_tick"]
        )

        assert np.array_equal(
            a["core_tick_after"], a["obs_tick"] + 5
        )

        observed += len(ot)

        prefix = [hashlib.sha256().digest()]
        hh = hashlib.sha256()

        for action in actions:
            hh.update(
                np.ascontiguousarray(action).tobytes()
            )
            prefix.append(hh.digest())

        xs = {
            t: c.observed(a, i)
            for t, i in ot.items()
        }

        if is_nominal:

            # Difficult nominal-only episodes have no
            # certified macro boundaries.
            # Use contiguous observed motor transitions.

            intervals = [[
                t for t in sorted(ot)
                if t+5 in ot
                and t in pt
                and t+5 in pt
                and t+5 <= len(actions)
            ]]

            assert len(intervals[0]) == (
                e["observed_transition_blocks"]
            )

        else:

            # Preserve the original fine-scale training
            # contract for branchable episodes.

            intervals = [
                m["observed_transition_blocks"]
                for m in e["macro_intervals"]
            ]

            assert sum(map(len, intervals)) == (
                e["observed_transition_blocks"]
            )

        for ticks in intervals:

            ticks = list(map(int, ticks))
            ids = []

            for t in ticks:

                assert t in ot and t+5 in ot
                assert t in pt and t+5 in pt

                x, g = xs[t]
                y, z = xs[t+5]

                motor = actions[t:t+5].astype(
                    np.float32
                )

                assert motor.shape == (5, 25)

                fields = {
                    k[9:]: value[pt[t+5]]
                    for k, value in a.items()
                    if k.startswith("physical_object_")
                }

                physical = c.physical(
                    fields, y[:, :3]
                )

                rr = dict(
                    seed=seed,
                    x=x, g=g,
                    y=y, z=z,
                    motor=motor.reshape(125),
                    **{
                        k: physical[k]
                        for k in (
                            "physical",
                            "edge",
                            "contacts",
                            "good"
                        )
                    }
                )

                key = (
                    seed,
                    t,
                    prefix[t+5],
                    c.digest_state(x, g)
                )

                raw += 1

                if key in fmap:

                    i = fmap[key]

                    for k in KEYS:
                        np.testing.assert_array_equal(
                            rows[i][k], rr[k]
                        )

                else:

                    i = len(rows)
                    fmap[key] = i
                    rows.append(rr)
                    add_path((i,))

                ids.append(i)

            # Same recursive path construction
            # as the existing Fine trainer.

            for j in range(len(ticks)-3):
                if ticks[j+3]-ticks[j] == 15:
                    add_path(ids[j:j+4])

            for h in (8, 16):

                for j in range(
                    0, len(ticks)-h+1, h
                ):

                    if (
                        ticks[j+h-1]-ticks[j]
                        != 5*(h-1)
                    ):
                        continue

                    add_path(ids[j:j+h])

        if (n+1) % 25 == 0 or n+1 == len(todo):

            print(
                "[LOAD]", n+1, "/", len(todo),
                "unique", len(rows),
                "new raw", raw,
                flush=True
            )

    print(
        "[ADDITIONAL DATA]",
        json.dumps({
            "archives": len(todo),
            "raw_transitions": raw,
            "unique_new_transitions": len(fmap),
            "observations": observed
        }),
        flush=True
    )

    return rows, paths


def verify_command_dynamics(data):

    # These are deterministic commanded targets,
    # not measured physical robot configurations.
    #
    # Verify that recorded successor q is exactly
    # obtainable from current q and executed actions.
    # This permits using the verified deterministic
    # q sequence during offline training without
    # teacher-forcing uncertain object dynamics.

    g = data["g"][:, :25].cpu().numpy()
    z = data["z"][:, :25].cpu().numpy()

    motor = (
        data["motor"].cpu().numpy()
        .reshape(-1, 5, 25)
    )

    max_error = 0.
    errors = []

    for i in range(len(g)):

        expected = np.asarray(
            wm.command_update(
                g[i].astype(np.float64),
                motor[i]
            ),
            dtype=np.float32
        )

        assert expected.shape == (25,)
        assert np.isfinite(expected).all()

        err = float(
            np.max(np.abs(expected-z[i]))
        )

        max_error = max(max_error, err)

        if err > 2e-6:

            errors.append((i, err))

            if len(errors) >= 10:
                break

        if (i+1) % 25000 == 0:
            print(
                "[COMMAND AUDIT]", i+1,
                "/", len(g),
                "max error", max_error,
                flush=True
            )

    assert not errors, (
        "Command dynamics mismatch",
        errors
    )

    print(
        "[PASS] Deterministic command dynamics",
        "transitions", len(g),
        "max error", max_error,
        flush=True
    )

    return max_error


def rollout(m, data, paths,
            exact_q=False, train=False):

    x = data["x"][paths[:, 0]]
    g = data["g"][paths[:, 0]]

    losses = []

    for j in range(paths.shape[1]):

        b = f.take(data, paths[:, j])

        o = m(x, g, b["motor"])

        x = o["y"]
        g = o["z"]

        if exact_q:

            # Offline equivalent of exact command
            # integration, verified independently.
            # No object positions, contacts or other
            # uncertain successor features are injected.

            g = torch.cat([
                b["z"][:, :25],
                g[:, 25:]
            ], dim=-1)

            o = dict(o, z=g)

        if train:

            L = f.loss(o, b)

            if not exact_q:

                robot = F.smooth_l1_loss(
                    (
                        g[:, :25]-b["z"][:, :25]
                    ) / m.dqscale,
                    torch.zeros_like(g[:, :25])
                )

                L = L + .1*robot

            losses.append(L)

    return (
        o,
        torch.stack(losses).mean()
        if train else None
    )


def inherited_model(data, ids, fold, dev):

    cp = OLD / f"fold{fold}_action.pt"
    rp = OLD / f"fold{fold}_action.json"

    assert read(rp)["checkpoint_sha256"] == sha(cp)

    # Preserve the inherited normalization buffers.
    # Do not reinterpret the learned weights using
    # incompatible normalization statistics.

    m = f.Fine(
        data,
        torch.as_tensor(
            ids[:2], device=dev
        ),
        masked=False
    ).to(dev)

    m.load_state_dict(
        torch.load(
            cp,
            map_location=dev,
            weights_only=True
        ),
        strict=True
    )

    return m


def fit(m, data, pools, fold, arm, steps, dev):

    rng = np.random.default_rng(SEED+fold)

    opt = torch.optim.AdamW(
        m.parameters(),
        lr=2e-4,
        weight_decay=1e-3
    )

    exact = arm == "expanded_exact_q"

    m.train()
    logs = []

    for step in range(steps):

        h = HORIZONS[step % len(HORIZONS)]

        pool = pools[h]
        one_pool = pools[1]

        p = torch.as_tensor(
            pool[
                rng.integers(len(pool), size=32)
            ],
            device=dev
        )

        p1 = torch.as_tensor(
            one_pool[
                rng.integers(len(one_pool), size=64)
            ],
            device=dev
        )

        _, one = rollout(
            m, data, p1,
            exact_q=exact, train=True
        )

        _, multi = rollout(
            m, data, p,
            exact_q=exact, train=True
        )

        L = one + multi

        assert torch.isfinite(L)

        opt.zero_grad(set_to_none=True)
        L.backward()

        norm = nn.utils.clip_grad_norm_(
            m.parameters(), 5
        )

        assert torch.isfinite(norm)

        opt.step()

        logs.append(float(L.detach()))

        if step == 0 or (step+1) % 100 == 0:

            print(
                "[TRAIN]", fold, arm,
                step+1, "/", steps,
                "loss",
                round(float(np.mean(logs)), 6),
                flush=True
            )

            logs = []


@torch.no_grad()
def evaluate(m, data, paths, exact_q=False):

    m.eval()

    output = {}

    for h, ps in paths.items():

        accum = defaultdict(list)

        def add(k, value):
            accum[k].extend(
                value.detach().cpu()
                .reshape(-1).tolist()
            )

        for p in ps.split(128):

            o, _ = rollout(
                m, data, p,
                exact_q=exact_q
            )

            start = data["x"][p[:, 0], :, :3]
            b = f.take(data, p[:, -1])
            end = b["y"][:, :, :3]

            err = torch.linalg.vector_norm(
                o["y"][:, :, :3]-end,
                dim=-1
            ) * 100

            persistence = torch.linalg.vector_norm(
                start-end, dim=-1
            ) * 100

            moving = persistence > 5

            add("position_mm", err)
            add("persistence_mm", persistence)

            add("moving_mm", err[moving])
            add(
                "moving_persistence_mm",
                persistence[moving]
            )

            add("static_mm", err[~moving])

            for k, xyz in (
                ("physical_set_mm", o["physical"]),
                ("physical_persistence_mm", start)
            ):

                dist = torch.cdist(
                    xyz, b["physical"]
                )

                add(
                    k,
                    (
                        dist.min(1).values.mean(1)
                        + dist.min(2).values.mean(1)
                    ) * 50
                )

            good = b["good"].bool()

            if good.any():

                off = ~torch.eye(
                    4,
                    dtype=torch.bool,
                    device=end.device
                )

                add(
                    "support_brier",
                    (
                        o["edge"][good][:, off].sigmoid()
                        - b["edge"][good][:, off]
                    ).square()
                )

                add(
                    "contact_brier",
                    (
                        o["contacts"][good].sigmoid()
                        - b["contacts"][good]
                    ).square()
                )

            add(
                "held_probability_brier",
                (
                    o["y"][:, :, 7]
                    - b["y"][:, :, 7]
                ).square()
            )

        for k, values in accum.items():

            output[f"h{h}_{k}"] = (
                float(np.mean(values))
                if values else None
            )

    return output


def subset_paths(paths, scene_ids, selected):

    return {
        h: p[
            np.isin(
                scene_ids[p[:, 0]],
                list(selected)
            )
        ]
        for h, p in paths.items()
    }


def summarize(rows):

    arms = ("frozen",) + ARMS

    means = {}
    comparisons = {}

    for arm in arms:

        keys = sorted(
            set.union(*[
                set(r[arm]) for r in rows
            ])
        )

        means[arm] = {}

        for k in keys:

            values = [
                r[arm].get(k) for r in rows
                if r[arm].get(k) is not None
            ]

            if values:
                means[arm][k] = float(
                    np.mean(values)
                )

    for a, b in (
        ("continued", "frozen"),
        ("expanded", "continued"),
        ("expanded", "frozen"),
        ("expanded_exact_q", "expanded"),
        ("expanded_exact_q", "frozen")
    ):

        tag = a+"_vs_"+b
        comparisons[tag] = {}

        for k in sorted(
            set(means[a]) & set(means[b])
        ):

            if "persistence" in k:
                continue

            result = f.paired(
                [r[a].get(k) for r in rows],
                [r[b].get(k) for r in rows]
            )

            if result is not None:
                comparisons[tag][k] = result

    return dict(
        means=means,
        paired=comparisons,
        scenes=len(rows)
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--out", type=Path, required=True
    )

    ap.add_argument(
        "--device",
        default=(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )
    )

    ap.add_argument(
        "--steps", type=int, default=1200
    )

    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.set_num_threads(2)

    assert args.out.resolve().is_relative_to(
        ROOT.resolve()
    )

    print("[DEVICE]", dev, flush=True)

    if dev.type == "cuda":
        print(
            "[GPU]",
            torch.cuda.get_device_name(dev),
            flush=True
        )

    branch, nominal, branch_seeds, nominal_seeds = (
        inventory()
    )

    print(
        "[LOAD ORIGINAL DATA]",
        flush=True
    )

    rows, paths, original = original_data()

    original_count = len(rows)

    assert original <= branch_seeds

    fresh = sorted(branch_seeds-original)
    assert len(fresh) == 94

    rng = np.random.default_rng(SEED)

    held = set(map(
        int,
        rng.choice(
            fresh, size=24, replace=False
        )
    ))

    train = (
        branch_seeds | nominal_seeds
    ) - held

    assert len(train) == 136
    assert len(held) == 24
    assert original <= train
    assert not train & held

    folds = read(
        OLD/"protocol.json"
    )["folds"]

    assert set(sum(folds, [])) == original
    assert len(folds) == 4

    protected = {}

    for p in (
        OLD/"protocol.json",
        BRANCH/"summary.json",
        BRANCH/"bridge_index.json",
        NOMINAL/"summary.json",
        NOMINAL/"nominal_index.json",
        Path(f.__file__),
        Path(c.__file__),
        Path(wm.__file__)
    ):

        protected[str(p)] = sha(p)

    for fold in range(4):

        for suffix in ("pt", "json"):

            p = OLD/f"fold{fold}_action.{suffix}"
            protected[str(p)] = sha(p)

    protocol = dict(
        script_sha256=sha(__file__),
        seed=SEED,
        original_scenes=sorted(original),
        expanded_train=sorted(train),
        local_validation=sorted(held),
        horizons=list(HORIZONS),
        steps=args.steps,
        batch_one=64,
        batch_recursive=32,
        learning_rate=2e-4,
        arms=list(ARMS),
        device=str(dev),
        inherited_checkpoints=4,
        protected_manifest=protected,
        simulations=0,
        additional_collection=0
    )

    args.out.mkdir(
        parents=True, exist_ok=True
    )

    pp = args.out/"protocol.json"

    if pp.exists():

        assert read(pp) == protocol, (
            "Resume protocol differs"
        )

    else:

        assert not any(args.out.iterdir())
        save(pp, protocol)

    print("\n========== SPLIT ==========")
    print("[ORIGINAL]", len(original))
    print("[EXPANDED TRAIN]", len(train))
    print("[LOCAL VALIDATION]", len(held))
    print("[VALIDATION SEEDS]", sorted(held))
    print("[GLOBAL EVALUATION OVERLAP] 0")
    print("[PROTECTED OVERLAP] 0")

    rows, paths = load_additional(
        branch, nominal, original, rows, paths
    )

    scene_ids = np.array([
        r["seed"] for r in rows
    ])

    assert set(scene_ids) == (
        branch_seeds | nominal_seeds
    )

    paths = {
        h: np.asarray(p, dtype=np.int64)
        .reshape(-1, h)
        for h, p in paths.items()
    }

    for h, p in paths.items():

        assert np.all(
            scene_ids[p]
            == scene_ids[p[:, :1]]
        )

        print(
            "[PATHS]", h,
            "total", len(p),
            flush=True
        )

    data = {}

    for k in KEYS:

        data[k] = torch.as_tensor(
            np.stack([r[k] for r in rows]),
            dtype=torch.float32
        )

    del rows

    # Verify all recursive paths are internally
    # consistent, including their commanded q.

    for h, p in paths.items():

        if h == 1:
            continue

        for chunk in np.array_split(
            p, max(1, len(p)//2048)
        ):

            if not len(chunk):
                continue

            left = data["z"][
                chunk[:, :-1], :25
            ]

            right = data["g"][
                chunk[:, 1:], :25
            ]

            assert torch.equal(left, right)

            del left, right

    wm.load_components()
    print("[PASS] ContactWM command parameters initialized", flush=True)
    command_error = verify_command_dynamics(data)

    data = {
        k: a.to(dev)
        for k, a in data.items()
    }

    old_pools = subset_paths(
        paths, scene_ids, original
    )

    expanded_pools = subset_paths(
        paths, scene_ids, train
    )

    old_ids = np.flatnonzero(
        np.isin(scene_ids, list(original))
    )

    train_ids = np.flatnonzero(
        np.isin(scene_ids, list(train))
    )

    assert len(old_ids) == original_count

    for h in HORIZONS:

        assert len(old_pools[h])
        assert len(expanded_pools[h])

        print(
            "[TRAIN POOL]", h,
            "old", len(old_pools[h]),
            "expanded", len(expanded_pools[h]),
            flush=True
        )

    eval_paths = {}

    for s in sorted(held):

        eval_paths[s] = {
            h: torch.as_tensor(
                p[
                    scene_ids[p[:, 0]] == s
                ],
                device=dev
            )
            for h, p in paths.items()
            if h in EVAL_HORIZONS
            and np.any(
                scene_ids[p[:, 0]] == s
            )
        }

        assert 1 in eval_paths[s]

    save(
        args.out/"dataset_summary.json",
        dict(
            original_unique=int(original_count),
            combined_unique=int(len(scene_ids)),
            training_unique=int(len(train_ids)),
            validation_unique=int(
                np.isin(
                    scene_ids, list(held)
                ).sum()
            ),
            paths={
                str(h): len(p)
                for h, p in paths.items()
            },
            old_pool={
                str(h): len(p)
                for h, p in old_pools.items()
            },
            expanded_pool={
                str(h): len(p)
                for h, p in expanded_pools.items()
            },
            command_max_error=command_error
        )
    )

    per_fold = []

    for fold in range(4):

        for arm in ("frozen",)+ARMS:

            cp = args.out/f"fold{fold}_{arm}.pt"
            rp = args.out/f"fold{fold}_{arm}.json"

            if rp.exists():

                saved = read(rp)

                if arm != "frozen":
                    assert sha(cp) == (
                        saved["checkpoint_sha256"]
                    )

                per_fold.append(saved)

                print(
                    "[RESUME]", fold, arm,
                    flush=True
                )

                continue

            torch.manual_seed(SEED+fold)

            m = inherited_model(
                data, old_ids, fold, dev
            )

            if arm != "frozen":

                if cp.exists():

                    # Checkpoint was atomically saved
                    # before evaluation was interrupted.

                    m.load_state_dict(
                        torch.load(
                            cp,
                            map_location=dev,
                            weights_only=True
                        ),
                        strict=True
                    )

                else:

                    pools = (
                        old_pools
                        if arm == "continued"
                        else expanded_pools
                    )

                    fit(
                        m, data, pools,
                        fold, arm,
                        args.steps, dev
                    )

                    tmp = cp.with_suffix(".tmp.pt")

                    torch.save(
                        m.state_dict(), tmp
                    )

                    tmp.replace(cp)

            exact = arm == "expanded_exact_q"

            rr = []

            for s in sorted(held):

                metrics = evaluate(
                    m, data,
                    eval_paths[s],
                    exact_q=exact
                )

                rr.append(
                    dict(seed=s, metrics=metrics)
                )

            result = dict(
                fold=fold,
                arm=arm,
                checkpoint_sha256=sha(
                    cp if arm != "frozen"
                    else OLD/f"fold{fold}_action.pt"
                ),
                rows=rr
            )

            save(rp, result)

            per_fold.append(result)

            print(
                "[PASS ARM]", fold, arm,
                "validation scenes", len(rr),
                flush=True
            )

            del m

    # Average metrics across initializations within
    # each scene. Statistical unit remains the scene,
    # not an individual trajectory or model fold.

    combined = []

    for s in sorted(held):

        row = {"seed": s}

        for arm in ("frozen",)+ARMS:

            values = [
                rr["metrics"]
                for model in per_fold
                if model["arm"] == arm
                for rr in model["rows"]
                if rr["seed"] == s
            ]

            assert len(values) == 4

            keys = set.union(*[
                set(z) for z in values
            ])

            row[arm] = {}

            for k in keys:

                z = [
                    a[k] for a in values
                    if a.get(k) is not None
                ]

                row[arm][k] = (
                    float(np.mean(z)) if z else None
                )

        combined.append(row)

    report = summarize(combined)

    report.update(dict(
        complete=True,
        original_training_scenes=46,
        expanded_training_scenes=136,
        validation_scenes=24,
        unique_transitions=int(len(scene_ids)),
        optimizer_steps_per_trained_model=args.steps,
        trained_models=12,
        frozen_models=4,
        new_simulations=0,
        closed_loop_tested=False,
        counterfactual_tested=False,
        global_evaluation_overlap=0,
        protected_overlap=0,
        limitation=(
            "Natural trajectory prediction only. "
            "Matched motor counterfactual validation "
            "is required before local MPC deployment. "
            "Reported prediction metrics average "
            "individual model errors across four "
            "initializations."
        )
    ))

    for p, digest in protected.items():
        assert sha(p) == digest, p

    save(args.out/"rows.json", combined)
    save(args.out/"summary.json", report)

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(report, indent=2))

    print("\n========== KEY METRICS ==========")

    for arm, metrics in report["means"].items():

        print(
            "[MODEL]", arm,
            json.dumps({
                k: round(z, 6)
                for k, z in metrics.items()
                if k in (
                    "h1_position_mm",
                    "h8_position_mm",
                    "h16_position_mm",
                    "h16_moving_mm",
                    "h16_physical_set_mm",
                    "h16_support_brier",
                    "h16_contact_brier",
                    "h16_held_probability_brier"
                )
            }),
            flush=True
        )

    print("[PASS] Original checkpoints unchanged")
    print("[PASS] Source index hashes unchanged")
    print("[PASS] Matched optimizer budgets")
    print("[PASS] Scene-wise local validation separation")
    print("[PASS] No additional simulations")
    print("[PASS] Global evaluation excluded")
    print("[PASS] Protected evaluation excluded")


if __name__ == "__main__":
    main()
