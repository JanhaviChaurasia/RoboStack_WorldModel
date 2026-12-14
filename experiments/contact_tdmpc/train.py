import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .dataset import (
    OUT, read, dump, sha, verify
)

from .model import ContactTDModel

UPDATES = 1200
BATCH = 64
LR = 3e-4
TAU = 0.01

SEED = 20261213

ARMS = (
    "critic_only",
    "joint",
)

DEVICE = torch.device("cpu")


def expected(prob):
    v = torch.arange(
        5, dtype=prob.dtype,
        device=prob.device,
    )
    return prob @ v


def cross_entropy_soft(logits, target):
    return -(
        target * logits.log_softmax(-1)
    ).sum(-1).mean()


@torch.no_grad()
def td_targets(target, d, ids):
    local_peak = d["peak"][ids]

    next_ids = d["next_ids"][ids]
    support = next_ids >= 0

    safe_ids = next_ids.clamp_min(0)

    b, k = safe_ids.shape

    flat = safe_ids.flatten()

    next_z = target.encode(
        d["x"][flat],
        d["g"][flat],
    )

    q = target.q(
        next_z,
        d["a"][flat],
    ).softmax(-1)

    # Average the target critics.
    q = q.mean(dim=1).reshape(
        b, k, 2, 5
    )

    # Distributional max-return backup:
    # map each future peak value j to max(local,j).
    peak_indices = torch.maximum(
        torch.arange(5, device=DEVICE)
            .view(1, 1, 5),
        local_peak.view(-1, 1, 1),
    ).expand(b, k, 5)

    peak_dist = torch.zeros_like(
        q[:, :, 0]
    )

    peak_dist.scatter_add_(
        -1,
        peak_indices,
        q[:, :, 0],
    )

    final_dist = q[:, :, 1]

    value = (
        expected(peak_dist)
        + .25 * expected(final_dist)
    )

    # Only select actions with a verified recorded
    # transition from this actual successor state.
    value = value.masked_fill(
        ~support, -1e9
    )

    chosen = value.argmax(1)

    rows = torch.arange(
        b, device=DEVICE
    )

    peak = peak_dist[rows, chosen]
    final = final_dist[rows, chosen]

    terminal = d["terminal"][ids]

    peak[terminal] = F.one_hot(
        local_peak[terminal], 5
    ).float()

    final[terminal] = F.one_hot(
        d["terminal_final"][ids][terminal],
        5,
    ).float()

    result = torch.stack([
        peak, final
    ], dim=1)

    # Censored targets are never used in TD loss.
    valid = d["td_valid"][ids]

    assert torch.allclose(
        result[valid].sum(-1),
        torch.ones_like(
            result[valid].sum(-1)
        ),
        atol=1e-5,
    )

    return result, valid


def physical_loss(model, z, x, g):
    px, pg = model.decode(z)

    position = F.smooth_l1_loss(
        px[..., :3],
        x[..., :3],
        beta=.1,
    )

    size = F.smooth_l1_loss(
        px[..., 3:6],
        x[..., 3:6],
        beta=.1,
    )

    contact = cross_entropy_soft(
        px[..., 6:9],
        x[..., 6:9],
    )

    velocity = F.smooth_l1_loss(
        px[..., 9:12],
        x[..., 9:12],
        beta=.05,
    )

    stable = F.binary_cross_entropy_with_logits(
        px[..., 12],
        x[..., 12],
    )

    other = F.smooth_l1_loss(
        px[..., 13:],
        x[..., 13:],
    )

    global_loss = F.smooth_l1_loss(
        pg, g, beta=.1
    )

    return (
        2 * position
        + .2 * size
        + .25 * contact
        + velocity
        + .3 * stable
        + .2 * other
        + .25 * global_loss
    )


def update(model, target, optimizer, d, ids, arm):
    x = d["x"][ids]
    g = d["g"][ids]
    a = d["a"][ids]

    z = model.encode(x, g)

    q = model.q(z, a)

    yt, valid = td_targets(
        target, d, ids
    )

    if valid.any():
        td = cross_entropy_soft(
            q[valid],
            yt[valid, None].expand_as(
                q[valid]
            ),
        )
    else:
        td = q.sum() * 0

    loss = td

    logs = dict(td=float(td.detach()))

    if arm == "joint":
        r = model.immediate(z, a)

        reward = (
            F.cross_entropy(
                r["peak"], d["peak"][ids]
            )
            + F.cross_entropy(
                r["count"], d["count"][ids]
            )
            + 2 * F.smooth_l1_loss(
                r["duration"],
                d["duration"][ids],
                beta=.02,
            )
        )

        mask = d["dynamics_valid"][ids]

        consistency = z.sum() * 0
        physical = z.sum() * 0

        if mask.any():
            predicted = model.transition(
                z[mask], a[mask]
            )

            with torch.no_grad():
                observed = target.encode(
                    d["y"][ids][mask],
                    d["z"][ids][mask],
                )

            consistency = F.mse_loss(
                predicted, observed
            )

            physical = physical_loss(
                model,
                predicted,
                d["y"][ids][mask],
                d["z"][ids][mask],
            )

        loss = (
            td
            + reward
            + consistency
            + .5 * physical
        )

        logs.update(
            reward=float(reward.detach()),
            consistency=float(
                consistency.detach()
            ),
            physical=float(physical.detach()),
        )

    assert torch.isfinite(loss)

    optimizer.zero_grad(
        set_to_none=True
    )

    loss.backward()

    nn_grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 5.
    )

    assert torch.isfinite(nn_grad)

    optimizer.step()

    with torch.no_grad():
        for p, t in zip(
            model.parameters(),
            target.parameters(),
        ):
            t.lerp_(p, TAU)

    logs["total"] = float(loss.detach())

    return logs


@torch.no_grad()
def predict_all(model, d):
    out = []

    for start in range(0, len(d["x"]), 256):
        ids = slice(start, start + 256)

        z = model.encode(
            d["x"][ids], d["g"][ids]
        )

        q = model.q(
            z, d["a"][ids]
        ).softmax(-1).mean(1)

        out.append(
            expected(q).cpu().numpy()
        )

    return np.concatenate(out)


def paired_ci(values):
    values = np.asarray(
        values, dtype=np.float64
    )

    rng = np.random.default_rng(SEED)

    b = values[rng.integers(
        0, len(values),
        size=(10000, len(values))
    )].mean(1)

    return dict(
        gain=float(values.mean()),
        ci95=np.quantile(
            b, [.025, .975]
        ).tolist(),
    )


def direct_archive_eval(model, d):
    q = predict_all(model, d)

    utility = q[:, 0] + .25 * q[:, 1]

    trees = read(
        OUT / "evaluation_trees.json"
    )

    decisions = []

    for seed, branches in trees.items():
        roots = sorted({
            b["root"] for b in branches
        })

        root_rows = {}

        for rp in roots:
            row = next(
                b for b in branches
                if b["root"] == rp
                and b["child"] == 0
            )

            assert len(row["ids"]) >= 1

            root_rows[rp] = row

        # Direct critic, no imagined rollout.
        selected_root = max(
            roots,
            key=lambda rp: utility[
                root_rows[rp]["ids"][0]
            ],
        )

        choices = sorted([
            b for b in branches
            if b["root"] == selected_root
        ], key=lambda b: b["child"])

        if len(choices) > 1:
            assert all(
                len(b["ids"]) >= 2
                for b in choices
            )

            chosen = max(
                choices,
                key=lambda b: utility[
                    b["ids"][1]
                ],
            )
        else:
            chosen = choices[0]

        nominal = root_rows[0]

        oracle = max(
            branches,
            key=lambda b: (
                b["peak"], b["final"]
            ),
        )

        decisions.append(dict(
            seed=int(seed),
            root=chosen["root"],
            child=chosen["child"],
            peak=chosen["peak"],
            final=chosen["final"],
            nominal_peak=nominal["peak"],
            nominal_final=nominal["final"],
            oracle_peak=oracle["peak"],
            oracle_final=oracle["final"],
        ))

    def arr(key):
        return np.asarray([
            r[key] for r in decisions
        ])

    return dict(
        scenes=len(decisions),
        peak=float(arr("peak").mean()),
        final=float(arr("final").mean()),
        nominal_peak=float(
            arr("nominal_peak").mean()
        ),
        nominal_final=float(
            arr("nominal_final").mean()
        ),
        peak_gain=paired_ci(
            arr("peak") - arr("nominal_peak")
        ),
        final_gain=paired_ci(
            arr("final") - arr("nominal_final")
        ),
        oracle_peak=float(
            arr("oracle_peak").mean()
        ),
        oracle_final=float(
            arr("oracle_final").mean()
        ),
        decisions=decisions,
    )


@torch.no_grad()
def validate(model, target, d, arm):
    ids = d["val_ids"]

    z = model.encode(
        d["x"][ids], d["g"][ids]
    )

    q = model.q(
        z, d["a"][ids]
    ).softmax(-1).mean(1)

    terminal = d["terminal"][ids]

    metrics = {}

    if terminal.any():
        metrics["terminal_peak_mae"] = float(
            (
                expected(q[terminal, 0])
                - d["peak"][ids][terminal]
            ).abs().mean()
        )

        metrics["terminal_final_mae"] = float(
            (
                expected(q[terminal, 1])
                - d["terminal_final"][ids][terminal]
            ).abs().mean()
        )

    if arm == "joint":
        r = model.immediate(
            z, d["a"][ids]
        )

        metrics["local_peak_mae"] = float(
            (
                expected(r["peak"].softmax(-1))
                - d["peak"][ids]
            ).abs().mean()
        )

        metrics["endpoint_count_mae"] = float(
            (
                expected(r["count"].softmax(-1))
                - d["count"][ids]
            ).abs().mean()
        )

        metrics["duration_mae_ticks"] = float(
            (
                r["duration"]
                - d["duration"][ids]
            ).abs().mean() * 1800
        )

        mask = d["dynamics_valid"][ids]

        zp = model.transition(
            z[mask],
            d["a"][ids][mask],
        )

        zo = target.encode(
            d["y"][ids][mask],
            d["z"][ids][mask],
        )

        px, pg = model.decode(zp)

        actual = d["y"][ids][mask]

        metrics["latent_mse"] = float(
            F.mse_loss(zp, zo)
        )

        metrics["successor_position_mm"] = float(
            torch.linalg.vector_norm(
                px[..., :3] - actual[..., :3],
                dim=-1,
            ).mean() * 100
        )

        metrics["contact_brier"] = float(
            (
                px[..., 6:9].softmax(-1)
                - actual[..., 6:9]
            ).square().sum(-1).mean()
        )

    metrics["direct_archive"] = (
        direct_archive_eval(model, d)
    )

    return metrics


def main():
    torch.set_num_threads(2)

    assert not (
        OUT / "training_protocol.json"
    ).exists()

    hashes = read(
        OUT / "source_hashes.json"
    )

    for path in (
        OUT / "replay.npz",
        OUT / "evaluation_trees.json",
        OUT / "dataset_summary.json",
        Path(__file__),
        Path(__file__).with_name("model.py"),
        Path(__file__).with_name("dataset.py"),
    ):
        hashes[str(path)] = sha(path)

    verify(hashes)

    with np.load(
        OUT / "replay.npz",
        allow_pickle=False
    ) as archive:

        d = {
            k: torch.as_tensor(
                archive[k],
                device=DEVICE,
            )
            for k in archive.files
        }

    train = d["train_ids"]

    dump(
        OUT / "training_protocol.json",
        dict(
            arms=ARMS,
            seed=SEED,
            updates=UPDATES,
            batch_size=BATCH,
            lr=LR,
            ema=TAU,
            device=str(DEVICE),
            utility="peak + 0.25 * final",
            source_hashes=hashes,
        )
    )

    results = {}

    try:
        for arm in ARMS:
            torch.manual_seed(SEED)

            rng = np.random.default_rng(SEED)

            model = ContactTDModel().to(DEVICE)

            target = copy.deepcopy(model)

            target.requires_grad_(False)
            target.eval()

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=LR,
                weight_decay=1e-4,
            )

            print("\n========== TRAIN", arm, "==========")

            history = []

            for step in range(1, UPDATES + 1):
                ids = train[
                    torch.as_tensor(
                        rng.choice(
                            len(train),
                            size=BATCH,
                            replace=False,
                        ),
                        dtype=torch.long,
                    )
                ]

                logs = update(
                    model,
                    target,
                    optimizer,
                    d,
                    ids,
                    arm,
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
                        "[TRAIN]", arm,
                        step, json.dumps(mean),
                        flush=True,
                    )

            model.eval()

            ck = OUT / f"{arm}.pt"

            assert not ck.exists()

            torch.save(dict(
                model=model.state_dict(),
                target=target.state_dict(),
                arm=arm,
                protocol_sha256=sha(
                    OUT / "training_protocol.json"
                ),
            ), ck)

            metrics = validate(
                model, target, d, arm
            )

            results[arm] = metrics

            dump(
                OUT / "results.json",
                results
            )

            short = copy.deepcopy(metrics)

            short["direct_archive"].pop(
                "decisions"
            )

            print("\n========== VALIDATION", arm, "==========")
            print(json.dumps(short, indent=2))

            print("[SAVED]", ck)

        results["complete"] = True

        dump(
            OUT / "results.json",
            results
        )

        print("\n========== FINAL COMPARISON ==========")

        for arm in ARMS:
            r = results[arm]["direct_archive"]

            print("[COMPARISON]", arm, json.dumps({
                k: v
                for k, v in r.items()
                if k != "decisions"
            }))

        print("[PASS] Training complete")
        print("[PASS] No simulation")
        print("[PASS] Independent Contact-TD-MPC checkpoints")

    finally:
        verify(hashes)

        print("[PASS] Existing archives unchanged")
        print("[PASS] Existing checkpoints unchanged")


if __name__ == "__main__":
    main()
