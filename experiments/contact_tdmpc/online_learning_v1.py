import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import train as tr
from . import planner as pl
from . import train_imagination_v2 as v2
from . import paired_value_v4 as v4
from . import live_paired_v1 as lp
from . import collect_online_v1 as collection

from .dataset import (
    OUT, V, scaling,
    read, dump, sha, verify,
)

RESULT = Path(
    "experiments/contact_tdmpc/runs/online_learning_v1"
)

SEED = 20261213
UPDATES = 800
BATCH = 64
NEW_BATCH = 8
PAIR_BATCH = 32
LR = 1e-4
TAU = .01

FIELDS = (
    "x", "g", "a", "y", "z",
    "peak", "count", "duration",
    "dynamics_valid",
)

MODES = (
    "joint_d0",
    "joint_d1",
    "masked_d1",
    "matched_predicted",
    "matched_masked",
    "matched_observed",
)


def suffix_return(row, transition):

    start = int(transition["start_step"])

    trace = row["score_trace"]

    assert 0 <= start < len(trace)

    peak = max(
        int(p) for p, c in trace[start:]
    )

    final = int(
        row["result"]["final_count"]
    )

    assert final == int(trace[-1][1])
    assert 0 <= final <= peak <= 4

    return peak, final


def return_key(pair):

    p, f = pair

    return p + .25 * f, p, f


def old_returns(d, trees):

    train_seeds = set(
        d["seeds"][d["train_ids"]].tolist()
    )

    values = {}

    index = read(
        scaling.SOURCE / "branch_index.json"
    )

    for entry in index:

        path = Path(entry["file"])
        row = read(path)

        seed = int(row["seed"])

        if seed not in train_seeds:
            continue

        assert sha(path) == entry["sha256"]

        branch = trees[seed][
            int(row["root_priority"]),
            int(row["child_priority"]),
        ]

        ts = row["macro_transitions"]

        assert len(branch["ids"]) == len(ts)

        for i, t in zip(branch["ids"], ts):

            i = int(i)

            assert seed == int(d["seeds"][i])

            value = suffix_return(row, t)

            if (
                i not in values
                or return_key(value)
                    > return_key(values[i])
            ):
                values[i] = value

    assert set(values) == set(
        d["train_ids"].tolist()
    )

    out = torch.full(
        (len(d["x"]), 2),
        -1,
        dtype=torch.long,
    )

    for i, value in values.items():
        out[i] = torch.tensor(value)

    print(
        "[OLD OBSERVED RETURN TARGETS]",
        len(values)
    )

    return out


def new_records(d):

    cp = read(
        collection.RESULT / "protocol.json"
    )

    summary = read(
        collection.RESULT / "summary.json"
    )

    assert summary["complete"]
    assert summary["episodes"] == 36

    seeds = set(map(int, cp["scenes"]))

    assert len(seeds) == 12

    assert not seeds & set(
        d["seeds"].tolist()
    )

    dp = read(
        scaling.SOURCE / "protocol.json"
    )

    assert not seeds & set(
        dp["protected_seeds"]
    )

    seen_episodes = set()
    samples = {}
    raw_count = 0
    unique_episode_count = 0

    for seed in sorted(seeds):

        for mode in cp["modes"]:

            row = read(
                collection.RESULT /
                f"{seed}_{mode}.json"
            )

            collection.validate(row)

            assert row["seed"] == seed
            assert row["mode"] == mode

            ts = row["macro_transitions"]

            raw_count += len(ts)

            identity = (
                seed,
                row["executed_action_sha256"],
            )

            if identity in seen_episodes:
                continue

            seen_episodes.add(identity)
            unique_episode_count += 1

            for t in ts:

                r = V.make_record(t)

                valid = (
                    t["endpoint_reason"] == "selection"
                    and bool(r["valid"])
                    and not bool(r["terminal"])
                )

                x = np.asarray(
                    r["x"], dtype=np.float32
                )

                g = np.asarray(
                    r["g"], dtype=np.float32
                )

                if valid:
                    y = np.asarray(
                        r["y"], dtype=np.float32
                    )

                    z = np.asarray(
                        r["z"], dtype=np.float32
                    )

                else:
                    y = np.zeros_like(x)
                    z = np.zeros_like(g)

                item = dict(
                    x=x,
                    g=g,
                    a=int(r["a"]),
                    y=y,
                    z=z,
                    peak=int(t["local_peak"]),
                    count=int(t["endpoint_count"]),
                    duration=(
                        int(t["duration_ticks"])
                        / float(V.H)
                    ),
                    dynamics_valid=valid,
                )

                assert x.shape == (4, 20)
                assert g.shape == (28,)

                for key, value in item.items():
                    assert np.isfinite(value).all(), key

                # Deduplicate identical recorded
                # transitions, not merely scenes.
                event = next(
                    e for e in row["events"]
                    if e["step"] == t["start_step"]
                    and e["goal"] is not None
                )

                key = (
                    seed,
                    event["generated_prefix"],
                    event["actual"]["executed_prefix"],
                    json.dumps(
                        t["initial"],
                        sort_keys=True,
                    ),
                    item["a"],
                    item["peak"],
                    item["count"],
                    item["duration"],
                    item["dynamics_valid"],
                    y.tobytes(),
                    z.tobytes(),
                )

                value = suffix_return(row, t)

                if key not in samples:
                    samples[key] = (item, value)

                elif return_key(value) > return_key(
                    samples[key][1]
                ):
                    samples[key] = (item, value)

    assert raw_count == summary["total_transitions"]

    rows = list(samples.values())

    assert rows

    new = {}

    for key in FIELDS:

        array = np.stack([
            r[0][key] for r in rows
        ])

        new[key] = torch.as_tensor(
            array,
            dtype=d[key].dtype,
        )

    new["mc"] = torch.tensor([
        r[1] for r in rows
    ], dtype=torch.long)

    report = dict(
        raw_episodes=36,
        distinct_executed_trajectories=(
            unique_episode_count
        ),
        raw_transitions=raw_count,
        distinct_transitions=len(rows),
        observed_successors=int(
            new["dynamics_valid"].sum()
        ),
        protected_overlap=0,
    )

    print("\n========== NEW REPLAY AUDIT ==========")
    print(json.dumps(report, indent=2))

    return new, report


def mixed_replay(d, old_mc, new):

    result = {}

    for key in FIELDS:

        result[key] = torch.cat([
            d[key], new[key]
        ], dim=0)

    result["mc"] = torch.cat([
        old_mc, new["mc"]
    ], dim=0)

    return result


def pair_loss(model, d, groups, rng):

    pairs = []

    for _ in range(PAIR_BATCH):

        group = groups[
            int(rng.integers(len(groups)))
        ]

        pairs.append(
            group["pairs"][
                int(rng.integers(
                    len(group["pairs"])
                ))
            ]
        )

    i = torch.tensor([
        p[0] for p in pairs
    ], dtype=torch.long)

    j = torch.tensor([
        p[1] for p in pairs
    ], dtype=torch.long)

    delta = torch.tensor([
        p[2] for p in pairs
    ], dtype=torch.float32)

    zi = model.encode(
        d["x"][i], d["g"][i]
    )

    zj = model.encode(
        d["x"][j], d["g"][j]
    )

    ui = v4.utility(
        model, zi, d["a"][i]
    )

    uj = v4.utility(
        model, zj, d["a"][j]
    )

    return F.smooth_l1_loss(
        uj - ui,
        delta,
        beta=.25,
    )


def update(
    model, target, optimizer,
    d, mixed, ids, common,
    groups, pair_rng,
):

    x = mixed["x"][ids]
    g = mixed["g"][ids]
    a = mixed["a"][ids]

    z = model.encode(x, g)

    q = model.q(z, a)

    mc = mixed["mc"][ids]

    assert (mc >= 0).all()

    mc_target = F.one_hot(
        mc, 5
    ).float()

    mc_loss = tr.cross_entropy_soft(
        q,
        mc_target[:, None].expand_as(q),
    )

    # Both arms retain identical exposure
    # to terminal-grounded offline TD targets.
    zc = model.encode(
        d["x"][common],
        d["g"][common],
    )

    td = v2.critic_loss(
        model,
        zc,
        d["a"][common],
        target,
        d,
        common,
    )

    reward = v2.reward_loss(
        model, z, a, mixed, ids
    )

    paired = pair_loss(
        model, d, groups, pair_rng
    )

    zero = z.sum() * 0

    consistency = zero
    physical = zero

    mask = mixed["dynamics_valid"][ids]

    if mask.any():

        selected = ids[mask]

        predicted = model.transition(
            z[mask], a[mask]
        )

        with torch.no_grad():

            observed = target.encode(
                mixed["y"][selected],
                mixed["z"][selected],
            )

        consistency = F.mse_loss(
            predicted, observed
        )

        physical = tr.physical_loss(
            model,
            predicted,
            mixed["y"][selected],
            mixed["z"][selected],
        )

    loss = (
        mc_loss
        + .5 * td
        + paired
        + reward
        + consistency
        + .5 * physical
    )

    assert torch.isfinite(loss)

    optimizer.zero_grad(
        set_to_none=True
    )

    loss.backward()

    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 5.
    )

    assert torch.isfinite(norm)

    optimizer.step()

    with torch.no_grad():

        for p, t in zip(
            model.parameters(),
            target.parameters(),
        ):
            t.lerp_(p, TAU)

    return {
        k: float(v.detach())
        for k, v in dict(
            total=loss,
            mc=mc_loss,
            td=td,
            paired=paired,
            reward=reward,
            consistency=consistency,
            physical=physical,
        ).items()
    }


def train_arm(
    name, base, d,
    mixed, groups,
):

    torch.manual_seed(SEED)

    common_rng = np.random.default_rng(SEED)

    extra_rng = np.random.default_rng(
        SEED + 1
    )

    pair_rng = np.random.default_rng(
        SEED + 2
    )

    model = copy.deepcopy(base)

    model.train().requires_grad_(True)

    target = copy.deepcopy(model)

    target.eval().requires_grad_(False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4,
    )

    train = d["train_ids"]

    old_n = len(d["x"])
    total_n = len(mixed["x"])

    if name == "offline":

        pool = train.numpy()

    elif name == "experience_expanded":

        pool = np.arange(
            old_n, total_n
        )

    else:
        raise ValueError(name)

    history = []

    for step in range(1, UPDATES + 1):

        common = train[
            torch.as_tensor(
                common_rng.choice(
                    len(train),
                    BATCH - NEW_BATCH,
                    replace=False,
                ),
                dtype=torch.long,
            )
        ]

        if name == "offline":

            candidates = np.setdiff1d(
                pool,
                common.numpy(),
            )

        else:
            candidates = pool

        extra = torch.as_tensor(
            extra_rng.choice(
                candidates,
                NEW_BATCH,
                replace=(
                    len(candidates) < NEW_BATCH
                ),
            ),
            dtype=torch.long,
        )

        ids = torch.cat([
            common, extra
        ])

        assert len(ids) == BATCH

        if name == "offline":
            assert (ids < old_n).all()

        else:
            assert int(
                (ids >= old_n).sum()
            ) == NEW_BATCH

        logs = update(
            model, target, optimizer,
            d, mixed, ids, common,
            groups, pair_rng,
        )

        history.append(logs)

        if step % 100 == 0:

            mean = {
                k: float(np.mean([
                    r[k]
                    for r in history[-100:]
                ]))
                for k in logs
            }

            print(
                "[TRAIN]",
                name, step,
                json.dumps(mean),
            )

    model.eval().requires_grad_(False)

    return model, target


def evaluate(
    name, model, critic, head,
    d, support, supported,
    val_groups,
):

    latents = pl.encode_all(model, d)

    ranking = v4.pair_metrics(
        model, d, latents, val_groups
    )

    print(
        "[RANKING]", name,
        json.dumps(ranking),
    )

    planner = v2.MatchedPlanner(
        model, critic, head,
        d, support, supported,
    )

    methods = {}

    for mode in MODES:

        result = pl.evaluate(
            planner, mode
        )

        methods[mode] = result

        print(
            "[EVAL]", name, mode,
            json.dumps({
                k: v
                for k, v in result.items()
                if k != "decisions"
            }),
        )

    return dict(
        ranking=ranking,
        methods=methods,
    )


def main():

    torch.set_num_threads(2)

    assert not RESULT.exists()

    cp = read(
        collection.RESULT / "protocol.json"
    )

    hashes = dict(
        cp["source_hashes"]
    )

    hashes.update(
        read(
            v4.RESULT / "protocol.json"
        )["source_hashes"]
    )

    # Preserve all previous TD-MPC experiments.
    root = Path(
        "experiments/contact_tdmpc/runs"
    )

    for folder in sorted(root.iterdir()):

        if folder.is_dir():

            for p in folder.rglob("*"):

                if p.is_file():
                    hashes[str(p)] = sha(p)

    for p in Path(__file__).parent.glob("*.py"):
        hashes[str(p)] = sha(p)

    verify(hashes)

    try:

        d = pl.load_data()

        v2.close_replay_graph(d)

        labels, support, supported = (
            pl.prepare_support(d)
        )

        (
            records,
            trees,
            sequences,
            pairs,
            old_seeds,
            branchable,
        ) = scaling.load()

        assert len(records) == len(d["x"])

        for i, r in enumerate(records):

            assert np.array_equal(
                r["x"], d["x"][i].numpy()
            )

            assert np.array_equal(
                r["g"], d["g"][i].numpy()
            )

            assert int(r["a"]) == int(d["a"][i])

        train_seeds = set(
            d["seeds"][
                d["train_ids"]
            ].tolist()
        )

        val_seeds = set(
            d["seeds"][
                d["val_ids"]
            ].tolist()
        )

        assert not train_seeds & val_seeds

        _, groups, train_report = (
            v4.build_groups(
                d, trees, train_seeds
            )
        )

        val_groups, _, val_report = (
            v4.build_groups(
                d, trees, val_seeds
            )
        )

        old_mc = old_returns(d, trees)

        new, replay_report = new_records(d)

        mixed = mixed_replay(
            d, old_mc, new
        )

        base = lp.load_paired()

        critic = pl.load_model(
            "critic_only"
        )

        base_head = pl.ContinuationHead()

        base_head.load_state_dict(
            torch.load(
                v2.RESULT /
                    "corrected_td_head.pt",
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )

        base_head.eval().requires_grad_(False)

        RESULT.mkdir(
            parents=True,
            exist_ok=False,
        )

        dump(
            RESULT / "protocol.json",
            dict(
                seed=SEED,
                updates=UPDATES,
                batch=BATCH,
                new_batch=NEW_BATCH,
                new_fraction=(
                    NEW_BATCH / BATCH
                ),
                pair_batch=PAIR_BATCH,
                lr=LR,
                ema=TAU,
                initialization="V4 paired",
                observed_suffix_returns=True,
                common_offline_td=True,
                common_offline_pairs=True,
                continuation_head_data=(
                    "original training archive"
                ),
                simulation=False,
                protected_overlap=0,
                source_hashes=hashes,
            )
        )

        results = dict(
            complete=False,
            replay=replay_report,
            train_groups=train_report,
            validation_groups=val_report,
            arms={},
        )

        frozen = evaluate(
            "frozen_v4",
            base, critic, base_head,
            d, support, supported,
            val_groups,
        )

        old = read(
            v4.RESULT / "results.json"
        )["arms"]["paired"]["methods"]

        for mode in MODES:

            for k in ("peak", "final"):

                assert np.isclose(
                    frozen["methods"][mode][k],
                    old[mode][k],
                ), (mode, k)

        print("[PASS] Frozen V4 reproduced")

        results["arms"]["frozen_v4"] = frozen

        dump(
            RESULT / "results.json",
            results,
        )

        for name in (
            "offline",
            "experience_expanded",
        ):

            print(
                "\n========== TRAIN",
                name,
                "==========",
            )

            model, target = train_arm(
                name, base, d,
                mixed, groups,
            )

            torch.save(
                dict(
                    model=model.state_dict(),
                    target=target.state_dict(),
                    arm=name,
                    protocol_sha256=sha(
                        RESULT / "protocol.json"
                    ),
                ),
                RESULT / f"{name}.pt",
            )

            prediction = tr.validate(
                model, target, d, "joint"
            )

            imagined = v2.imagined_validation(
                model, target, d
            )

            # Refit using identical offline support
            # labels, because encoder weights changed.
            latents = pl.encode_all(model, d)

            head, head_metrics = pl.fit_head(
                d, latents, labels, support
            )

            torch.save(
                head.state_dict(),
                RESULT / f"{name}_head.pt",
            )

            arm = evaluate(
                name,
                model, critic, head,
                d, support, supported,
                val_groups,
            )

            arm["prediction"] = prediction
            arm["imagined"] = imagined
            arm["head_metrics"] = head_metrics

            results["arms"][name] = arm

            dump(
                RESULT / "results.json",
                results,
            )

        arms = results["arms"]

        comparisons = {}

        for a, b in (
            ("experience_expanded", "offline"),
            ("experience_expanded", "frozen_v4"),
            ("offline", "frozen_v4"),
        ):

            key = f"{a}_vs_{b}"

            comparisons[key] = {}

            for mode in MODES:

                result = pl.compare(
                    arms[a]["methods"][mode],
                    arms[b]["methods"][mode],
                )

                comparisons[key][mode] = result

                print(
                    "[PAIRED]", key, mode,
                    json.dumps(result),
                )

        results["comparisons"] = comparisons

        results["complete"] = True

        dump(
            RESULT / "results.json",
            results,
        )

        print("\n========== FINAL TABLE ==========")

        for name, arm in arms.items():

            print(
                "[RANKING]", name,
                json.dumps(arm["ranking"]),
            )

            for mode, m in arm["methods"].items():

                print(
                    "[SUMMARY]", name, mode,
                    "peak", m["peak"],
                    "final", m["final"],
                    "four_peak", m["four_peak"],
                    "four_final", m["four_final"],
                )

            if "imagined" in arm:

                print(
                    "[VALUE GAP]", name,
                    json.dumps(arm["imagined"]),
                )

        print("[PASS] First learning iteration complete")
        print("[PASS] Equal optimizer budgets")
        print("[PASS] No additional simulation")
        print("[PASS] Separate checkpoints")

    finally:

        verify(hashes)

        print("[PASS] Previous results unchanged")
        print("[PASS] Existing datasets unchanged")
        print("[PASS] Existing checkpoints unchanged")


if __name__ == "__main__":
    main()
