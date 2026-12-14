import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import hrwm_expanded_global_live_v1 as gl
from . import hrwm_probabilistic_v1 as p


ROOT = Path("experiments/contactwm_mpc/runs")
DATA = ROOT / "hrwm_strategy_belief_dataset_v1"
OUT = ROOT / "hrwm_strategy_world_model_v1"

STRATEGIES = (
    "nominal",
    "controlled_transport",
    "reinforced_grasp",
    "gentle_placement",
    "gentle_release",
)

TRAIN = [
    33060, 69623, 71180, 26054, 20162, 7363,
    51175, 77529, 78257, 32783, 80047, 46527,
    63678, 80456, 56440, 96064, 54755, 28044,
    16398, 12414, 4320, 18855, 26637, 3330,
    4447, 241, 5742, 37242, 40357, 89930,
    42569, 40615, 20137, 21909, 73895, 97639,
]

VAL = [
    77109, 24046, 85355, 43842, 11793, 4408,
    42383, 82861, 65156, 59180, 87809, 86713,
]

ARMS = ("masked", "conditioned", "effect")
MEMBERS = 4
UPDATES = 600
BATCH_GROUPS = 8
LR = 3e-4
WEIGHT_DECAY = 1e-3
SEED = 20261213
EFFECT_WEIGHT = 0.5
DEVICE = torch.device("cpu")

V = gl.scaling.v
H = float(V.H)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def dump(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def tensor(x):
    return torch.as_tensor(
        np.asarray(x),
        dtype=torch.float32,
        device=DEVICE,
    )


def verify(hashes):
    for path, digest in hashes.items():
        assert sha(path) == digest, path


def encode(b):
    x, g = V.encode(b)

    assert x.shape == (4, 20)
    assert g.shape == (28,)
    assert np.isfinite(x).all()
    assert np.isfinite(g).all()

    return x, g


def load_dataset():
    summary = read(DATA / "summary.json")

    assert summary["complete"]
    assert summary["episodes"] == 240
    assert summary["valid_successors"] == 240
    assert summary["pilot_exact_replays"] == 60

    assert len(TRAIN) == 36
    assert len(VAL) == 12
    assert not set(TRAIN) & set(VAL)

    groups = []

    for seed in TRAIN + VAL:
        group = []
        reference = None

        for i, strategy in enumerate(STRATEGIES):
            path = DATA / f"{seed}_{strategy}.json"
            row = read(path)
            t = row["transition"]

            assert row["seed"] == seed
            assert row["strategy"] == strategy
            assert t["strategy_index"] == i
            assert t["successor_valid"]

            if reference is None:
                reference = t
            else:
                for key in (
                    "initial",
                    "pre_selection",
                    "target",
                    "start_tick",
                ):
                    assert t[key] == reference[key], (
                        seed, strategy, key
                    )

            # Use the pre-selection state because
            # that is the inherited macro interface.
            x, g = encode(t["pre_selection"])

            # Account for the selected object's
            # possibly reordered controller queue.
            xi, gi = encode(t["initial"])

            y, z = encode(t["successor"])

            a = int(t["target"])
            assert 0 <= a < 4

            duration = t["duration_ticks"] / H

            assert 0 < duration <= 1

            assert (
                t["end_tick"] - t["start_tick"]
                == t["duration_ticks"]
            )

            stable = np.zeros(4, np.float32)
            stable[
                list(t["successor"]["stable"])
            ] = 1.

            count = int(
                t["estimated_successor_count"]
            )

            assert 0 <= count <= 4
            assert 0 <= row["peak"] <= 4
            assert 0 <= row["final"] <= row["peak"]

            group.append(dict(
                x=x,
                g=g,
                xi=xi,
                gi=gi,
                a=a,
                s=i,
                y=y,
                z=z,
                stable=stable,
                duration=duration,
                count=count,
                peak=int(row["peak"]),
                final=int(row["final"]),
            ))

        groups.append(group)

    fields = {}

    for key in groups[0][0]:
        arr = np.asarray([
            [r[key] for r in group]
            for group in groups
        ])

        if key in ("a", "s", "count", "peak", "final"):
            fields[key] = torch.as_tensor(
                arr, dtype=torch.long, device=DEVICE
            )
        else:
            fields[key] = tensor(arr)

    assert fields["x"].shape == (48, 5, 4, 20)
    assert fields["y"].shape == (48, 5, 4, 20)
    assert fields["g"].shape == (48, 5, 28)

    for key, value in fields.items():
        assert torch.isfinite(value).all(), key

    print("[PASS] 48 matched strategy groups")
    print("[PASS] 240 valid successor beliefs")

    return fields


@torch.no_grad()
def frozen_prediction(models, x, g, a):
    """
    Inherited ensemble predictive mean.

    No simulator state, labels, seeds or archive
    information enter this prediction interface.
    """
    n = len(x)

    r = x.new_zeros(n, 4, p.R)
    u = x.new_zeros(n, p.U)

    # The inherited model consumes object indices.
    # One-hot conversion happens inside its forward.
    preds = []

    for model in models:
        o = model(x, g, r, u, a)

        w = o["logw"].exp()

        def average(value):
            shape = (
                w.shape
                + (1,) * (value.ndim - 2)
            )
            return (
                value * w.reshape(shape)
            ).sum(dim=1)

        preds.append(dict(
            y=average(o["y"]),
            z=average(o["z"]),
            duration=average(o["duration"]),
            count=average(
                o["count"].softmax(-1)
            ),
            peak=average(
                o["peak"].softmax(-1)
            ),
        ))

    return {
        key: torch.stack([
            q[key] for q in preds
        ]).mean(0)
        for key in preds[0]
    }


def flatten(x):
    return x.reshape(len(x), -1)


def mlp(din, width, dout):
    return nn.Sequential(
        nn.Linear(din, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, dout),
    )


class StrategyAdapter(nn.Module):

    def __init__(self, masked=False):
        super().__init__()

        self.masked = masked

        # Initial object/global state
        # + selected object
        # + inherited successor prediction
        # + strategy one-hot.
        self.trunk = mlp(
            80 + 28 + 4 + 80 + 28 + 5,
            64,
            48,
        )

        # Position, contact logits and stable logits.
        self.node = nn.Linear(48, 4 * 7)

        # Robot configuration and duration correction.
        self.robot = nn.Linear(48, 26)

        # Estimated immediate successor count.
        self.local_count = nn.Linear(48, 5)

        # Predict downstream task outcomes separately
        # from the local manipulation dynamics.
        self.value = mlp(
            48 + 12 + 12 + 4 + 1 + 5,
            48,
            10,
        )

        for layer in (
            self.node,
            self.robot,
            self.local_count,
        ):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, g, a, s, base):
        action = F.one_hot(a, 4).float()
        strategy = F.one_hot(s, 5).float()

        if self.masked:
            strategy = torch.zeros_like(strategy)

        h = self.trunk(torch.cat([
            flatten(x),
            g,
            action,
            flatten(base["y"]),
            base["z"],
            strategy,
        ], dim=-1))

        d = self.node(h).reshape(-1, 4, 7)
        dr = self.robot(h)

        pos = base["y"][..., :3] + d[..., :3]

        contact_logits = (
            base["y"][..., 6:9]
            .clamp_min(1e-6)
            .log()
            + d[..., 3:6]
        )

        contact = contact_logits.softmax(-1)

        stable_base = (
            base["y"][..., 12]
            .clamp(1e-5, 1 - 1e-5)
        )

        stable_logits = (
            torch.logit(stable_base)
            + d[..., 6]
        )

        stable = stable_logits.sigmoid()

        q = base["z"][..., :25] + dr[..., :25]

        duration = (
            torch.logit(
                base["duration"].clamp(
                    1e-5, 1 - 1e-5
                )
            ) + dr[..., 25]
        ).sigmoid()

        count_logits = (
            base["count"].clamp_min(1e-6).log()
            + self.local_count(h)
        )

        count = count_logits.softmax(-1)

        # Outcome prediction explicitly receives
        # the imagined successor representation.
        value_input = torch.cat([
            h,
            flatten(pos),
            flatten(contact),
            stable,
            duration[:, None],
            count,
        ], dim=-1)

        values = self.value(value_input)

        return dict(
            pos=pos,
            contact=contact,
            stable=stable,
            stable_logits=stable_logits,
            q=q,
            duration=duration,
            count=count_logits,
            peak=values[:, :5],
            final=values[:, 5:],
        )


def expected(logits):
    values = torch.arange(
        5, dtype=logits.dtype,
        device=logits.device,
    )
    return logits.softmax(-1) @ values


def group_batch(data, ids):
    out = {}

    for key, value in data.items():
        selected = value[ids]
        out[key] = selected.flatten(0, 1)

    return out


def loss_fn(out, b, arm):
    target_contact = b["y"][..., 6:9]

    pos = F.smooth_l1_loss(
        out["pos"],
        b["y"][..., :3],
        beta=.1,
    )

    contact = F.kl_div(
        out["contact"].clamp_min(1e-7).log(),
        target_contact,
        reduction="none",
    ).sum(-1).mean()

    stable = F.binary_cross_entropy_with_logits(
        out["stable_logits"],
        b["stable"],
    )

    robot = F.smooth_l1_loss(
        out["q"],
        b["z"][..., :25],
        beta=.1,
    )

    duration = F.smooth_l1_loss(
        out["duration"],
        b["duration"],
        beta=.02,
    )

    count = F.cross_entropy(
        out["count"], b["count"]
    )

    peak = F.cross_entropy(
        out["peak"], b["peak"]
    )

    final = F.cross_entropy(
        out["final"], b["final"]
    )

    loss = (
        2.0 * pos
        + .25 * contact
        + .4 * stable
        + .2 * robot
        + 2.0 * duration
        + .4 * count
        + .5 * peak
        + final
    )

    if arm == "effect":

        def difference(z):
            z = z.reshape(
                -1, 5, *z.shape[1:]
            )
            return z[:, 1:] - z[:, :1]

        def effect(pred, target):
            return F.smooth_l1_loss(
                difference(pred),
                difference(target),
                beta=.1,
            )

        effects = (
            2.0 * effect(
                out["pos"], b["y"][..., :3]
            )
            + effect(
                out["contact"], target_contact
            )
            + effect(
                out["stable"], b["stable"]
            )
            + effect(
                out["duration"], b["duration"]
            )
            + .5 * effect(
                expected(out["peak"]),
                b["peak"].float(),
            )
            + effect(
                expected(out["final"]),
                b["final"].float(),
            )
        )

        loss = loss + EFFECT_WEIGHT * effects

    assert torch.isfinite(loss)

    return loss


def predict(model, b, base):
    return model(
        b["x"], b["g"],
        b["a"], b["s"],
        base,
    )


@torch.no_grad()
def ensemble_prediction(models, b, base):
    outs = [
        predict(model, b, base)
        for model in models
    ]

    result = {}

    for key in (
        "pos", "contact", "stable",
        "q", "duration",
    ):
        result[key] = torch.stack([
            o[key] for o in outs
        ]).mean(0)

    for key in ("count", "peak", "final"):
        result[key] = torch.stack([
            o[key].softmax(-1)
            for o in outs
        ]).mean(0)

    return result


def mae(x, y):
    return float(
        (x - y).abs().mean().item()
    )


def dynamics_metrics(out, b):
    pos_error = torch.linalg.vector_norm(
        out["pos"] - b["y"][..., :3],
        dim=-1,
    ) * 100.

    active_error = pos_error.gather(
        1, b["a"][:, None]
    )

    def effect_error(pred, target):
        pred = pred.reshape(
            -1, 5, *pred.shape[1:]
        )
        target = target.reshape(
            -1, 5, *target.shape[1:]
        )
        e = (
            pred[:, 1:] - pred[:, :1]
            - target[:, 1:] + target[:, :1]
        )
        return e

    ep = effect_error(
        out["pos"],
        b["y"][..., :3],
    )

    return dict(
        successor_position_mm=float(
            pos_error.mean()
        ),
        target_position_mm=float(
            active_error.mean()
        ),
        position_effect_mm=float(
            torch.linalg.vector_norm(
                ep, dim=-1
            ).mean() * 100
        ),
        contact_brier=float(
            (
                out["contact"]
                - b["y"][..., 6:9]
            ).square().sum(-1).mean()
        ),
        stable_brier=float(
            (
                out["stable"]
                - b["stable"]
            ).square().mean()
        ),
        commanded_q_mae=mae(
            out["q"],
            b["z"][..., :25]
        ),
        duration_mae_ticks=(
            mae(
                out["duration"],
                b["duration"],
            ) * H
        ),
    )


def paired_ci(delta, seed=SEED):
    d = np.asarray(delta, np.float64)

    rng = np.random.default_rng(seed)

    ids = rng.integers(
        0, len(d),
        size=(10000, len(d)),
    )

    samples = d[ids].mean(1)

    return dict(
        gain=float(d.mean()),
        ci95=np.quantile(
            samples, [.025, .975]
        ).tolist(),
        higher=int((d > 0).sum()),
        lower=int((d < 0).sum()),
        equal=int((d == 0).sum()),
    )


def ranking_accuracy(values, actual):
    correct = wrong = ties = 0

    for v, y in zip(values, actual):
        for i, j in itertools.combinations(
            range(5), 2
        ):
            d = y[i] - y[j]

            if d == 0:
                continue

            pred = v[i] - v[j]

            if abs(pred) < 1e-6:
                ties += 1
            elif pred * d > 0:
                correct += 1
            else:
                wrong += 1

    n = correct + wrong + ties

    return dict(
        correct=correct,
        wrong=wrong,
        predicted_ties=ties,
        accuracy=(
            (correct + .5 * ties) / n
            if n else None
        ),
    )


def choose(scores):
    # Prefer nominal in exact numerical ties.
    maximum = scores.max(axis=1, keepdims=True)
    return (
        scores >= maximum - 1e-6
    ).argmax(axis=1)


def outcome_metrics(choices, peak, final):
    i = np.arange(len(peak))
    pp = peak[i, choices]
    ff = final[i, choices]

    return dict(
        mean_peak=float(pp.mean()),
        mean_final=float(ff.mean()),
        four_peak=int((pp == 4).sum()),
        four_final=int((ff == 4).sum()),
        peak_vs_nominal=paired_ci(
            pp - peak[:, 0]
        ),
        final_vs_nominal=paired_ci(
            ff - final[:, 0]
        ),
        peak_regret=float(
            (peak.max(1) - pp).mean()
        ),
        final_regret=float(
            (final.max(1) - ff).mean()
        ),
        choices={
            name: int((choices == j).sum())
            for j, name in enumerate(STRATEGIES)
        },
        selected_indices=choices.tolist(),
    )


def evaluate(models, b, base):
    out = ensemble_prediction(
        models, b, base
    )

    metrics = dynamics_metrics(out, b)

    vals = torch.arange(
        5, dtype=torch.float32
    )

    peak_pred = (
        out["peak"] @ vals
    ).reshape(-1, 5).numpy()

    final_pred = (
        out["final"] @ vals
    ).reshape(-1, 5).numpy()

    peak = b["peak"].reshape(-1, 5).numpy()
    final = b["final"].reshape(-1, 5).numpy()

    # Fixed before training, peak-primary utility.
    scores = peak_pred + .25 * final_pred

    choices = choose(scores)

    if models[0].masked:
        assert np.ptp(
            scores, axis=1
        ).max() < 1e-5

    metrics.update(
        peak_mae=float(
            np.abs(peak_pred - peak).mean()
        ),
        final_mae=float(
            np.abs(final_pred - final).mean()
        ),
        peak_ranking=ranking_accuracy(
            peak_pred, peak
        ),
        final_ranking=ranking_accuracy(
            final_pred, final
        ),
        selected=outcome_metrics(
            choices, peak, final
        ),
        predicted_peak=peak_pred.tolist(),
        predicted_final=final_pred.tolist(),
        scores=scores.tolist(),
    )

    return metrics


def main():
    torch.set_num_threads(2)

    assert not OUT.exists(), (
        "Output exists; refusing overwrite"
    )

    gp = read(gl.SOURCE / "protocol.json")
    dp = read(
        ROOT / "hrwm_development200_v1"
        / "protocol.json"
    )

    seeds = set(TRAIN + VAL)

    assert seeds <= set(gp["expanded_train"])
    assert not seeds & set(gp["evaluation"])
    assert not seeds & set(dp["protected_seeds"])

    hashes = {
        str(path): sha(path)
        for path in DATA.glob("*.json")
    }

    hashes.update(gp["source_hashes"])

    for path in (
        Path(__file__),
        Path(gl.__file__),
        Path(gl.scaling.__file__),
        Path(p.__file__),
        Path(V.__file__),
        gl.SOURCE / "protocol.json",
    ):
        hashes[str(path)] = sha(path)

    for member in range(4):
        path = (
            gl.SOURCE
            / f"fold{member}_expanded.pt"
        )
        hashes[str(path)] = sha(path)

    verify(hashes)

    OUT.mkdir(parents=True)

    protocol = dict(
        train_seeds=TRAIN,
        validation_seeds=VAL,
        strategies=STRATEGIES,
        arms=ARMS,
        members=MEMBERS,
        updates=UPDATES,
        batch_groups=BATCH_GROUPS,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        effect_weight=EFFECT_WEIGHT,
        seed=SEED,
        device=str(DEVICE),
        selection_utility="peak + 0.25 * final",
        source_hashes=hashes,
    )

    dump(OUT / "protocol.json", protocol)

    try:
        data = load_dataset()

        inherited = gl.load_models(gp)["expanded"]

        for m in inherited:
            m.to(DEVICE)
            m.eval()
            m.requires_grad_(False)

        all_ids = torch.arange(48)

        all_b = group_batch(data, all_ids)

        frozen = frozen_prediction(
            inherited,
            all_b["x"],
            all_b["g"],
            all_b["a"],
        )

        frozen = {
            k: v.reshape(48, 5, *v.shape[1:])
            for k, v in frozen.items()
        }

        # Same initial belief + selected object
        # must imply same frozen predictions.
        for k, v in frozen.items():
            assert torch.allclose(
                v, v[:, :1].expand_as(v),
                atol=1e-5,
                rtol=1e-5,
            ), k

        print(
            "[PASS] Frozen predictions "
            "identical across strategies"
        )

        tr_ids = torch.arange(36)
        va_ids = torch.arange(36, 48)

        tr_b = group_batch(data, tr_ids)
        va_b = group_batch(data, va_ids)
        va_base = group_batch(frozen, va_ids)

        frozen_out = dict(
            pos=va_base["y"][..., :3],
            contact=va_base["y"][..., 6:9],
            stable=va_base["y"][..., 12],
            q=va_base["z"][..., :25],
            duration=va_base["duration"],
        )

        results = dict(
            frozen_dynamics=dynamics_metrics(
                frozen_out, va_b
            )
        )

        train_peak = data["peak"][:36].numpy()
        train_final = data["final"][:36].numpy()

        val_peak = data["peak"][36:].numpy()
        val_final = data["final"][36:].numpy()

        # Select fixed strategy using training
        # outcomes only, not validation outcomes.
        fixed_scores = (
            train_peak + .25 * train_final
        ).mean(0)

        fixed = int(fixed_scores.argmax())

        results["validation_controls"] = dict(
            nominal=outcome_metrics(
                np.zeros(12, dtype=int),
                val_peak, val_final,
            ),
            train_selected_fixed=dict(
                strategy=STRATEGIES[fixed],
                metrics=outcome_metrics(
                    np.full(12, fixed),
                    val_peak, val_final,
                ),
            ),
            oracle=outcome_metrics(
                choose(
                    val_peak + .25 * val_final
                ),
                val_peak, val_final,
            ),
            all_fixed={
                name: outcome_metrics(
                    np.full(12, j),
                    val_peak, val_final,
                )
                for j, name in enumerate(
                    STRATEGIES
                )
            },
        )

        print("\n========== FROZEN BASELINE ==========")
        print(json.dumps(
            results["frozen_dynamics"], indent=2
        ))

        for arm in ARMS:
            ensemble = []

            print(
                "\n========== TRAINING",
                arm,
                "==========",
                flush=True,
            )

            for member in range(MEMBERS):
                init_seed = SEED + member

                torch.manual_seed(init_seed)

                rng = np.random.default_rng(
                    init_seed
                )

                model = StrategyAdapter(
                    masked=(arm == "masked")
                ).to(DEVICE)

                opt = torch.optim.AdamW(
                    model.parameters(),
                    lr=LR,
                    weight_decay=WEIGHT_DECAY,
                )

                model.train()

                history = []

                for step in range(1, UPDATES + 1):
                    ids = torch.as_tensor(
                        rng.choice(
                            36,
                            BATCH_GROUPS,
                            replace=False,
                        ),
                        dtype=torch.long,
                    )

                    b = group_batch(data, ids)
                    base = group_batch(
                        frozen, ids
                    )

                    out = predict(model, b, base)

                    loss = loss_fn(out, b, arm)

                    opt.zero_grad(
                        set_to_none=True
                    )

                    loss.backward()

                    nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0
                    )

                    opt.step()

                    history.append(float(loss))

                    if step % 100 == 0:
                        print(
                            "[TRAIN]",
                            arm,
                            "member", member,
                            "step", step,
                            "loss",
                            round(
                                np.mean(
                                    history[-100:]
                                ), 6
                            ),
                            flush=True,
                        )

                model.eval()
                ensemble.append(model)

                path = (
                    OUT /
                    f"{arm}_member{member}.pt"
                )

                torch.save(dict(
                    state_dict=model.state_dict(),
                    arm=arm,
                    member=member,
                    masked=model.masked,
                    train_seeds=TRAIN,
                    validation_seeds=VAL,
                    protocol_sha256=sha(
                        OUT / "protocol.json"
                    ),
                    loss_history=history,
                ), path)

                print("[SAVED]", path)

            results[arm] = evaluate(
                ensemble, va_b, va_base
            )

            dump(OUT / "results.json", results)

            print(
                "\n========== VALIDATION",
                arm,
                "==========",
            )

            small = {
                k: v
                for k, v in results[arm].items()
                if k not in (
                    "predicted_peak",
                    "predicted_final",
                    "scores",
                )
            }

            print(json.dumps(small, indent=2))

        print("\n========== FINAL COMPARISON ==========")

        for arm in ARMS:
            r = results[arm]
            selected = r["selected"]

            print(
                "[COMPARISON]", arm,
                json.dumps(dict(
                    position_mm=r[
                        "successor_position_mm"
                    ],
                    position_effect_mm=r[
                        "position_effect_mm"
                    ],
                    duration_mae_ticks=r[
                        "duration_mae_ticks"
                    ],
                    peak_rank=r[
                        "peak_ranking"
                    ]["accuracy"],
                    final_rank=r[
                        "final_ranking"
                    ]["accuracy"],
                    selected_peak=selected[
                        "mean_peak"
                    ],
                    selected_final=selected[
                        "mean_final"
                    ],
                    peak_regret=selected[
                        "peak_regret"
                    ],
                    final_regret=selected[
                        "final_regret"
                    ],
                    choices=selected["choices"],
                ))
            )

        print("\n========== VALIDATION CONTROLS ==========")

        print(json.dumps(
            results["validation_controls"],
            indent=2,
        ))

        print("\n========== PER-SCENE DECISIONS ==========")

        for i, seed in enumerate(VAL):
            row = dict(
                seed=seed,
                actual={
                    s: [
                        int(val_peak[i, j]),
                        int(val_final[i, j]),
                    ]
                    for j, s in enumerate(
                        STRATEGIES
                    )
                },
            )

            for arm in ARMS:
                j = results[arm]["selected"][
                    "selected_indices"
                ][i]

                row[arm] = dict(
                    strategy=STRATEGIES[j],
                    peak=int(val_peak[i, j]),
                    final=int(val_final[i, j]),
                    scores=results[arm][
                        "scores"
                    ][i],
                )

            print("[SCENE]", json.dumps(row))

        results["complete"] = True
        dump(OUT / "results.json", results)

        print("[PASS] Training complete")
        print("[PASS] Validation complete")
        print("[PASS] No simulation")
        print("[PASS] No protected evaluation scenes")

    finally:
        verify(hashes)

        print("[PASS] Source and dataset hashes unchanged")
        print("[PASS] Inherited checkpoints unchanged")


if __name__ == "__main__":
    main()
