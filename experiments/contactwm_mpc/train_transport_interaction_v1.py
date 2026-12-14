"""ContactWM interaction-sensitive mixture correction.

Frozen:
    observation model
    contact dynamics backbone
    temporal residual
    motion experts
    official controller

Learned:
    small correction to predicted held-mode probability

Physical labels are supervision and evaluation only.
No policy deployment or simulator execution.
"""

import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from assignment.training.planning import structured_agent as wm

ROOT = Path("experiments/contactwm_mpc/runs")
SOURCE = ROOT / "transport_block_exploration32_v1"
PREFLIGHT = ROOT / "transport_dynamics_preflight_v1"
OUT = ROOT / "transport_interaction_wm_v1"

SEED = 20261210
EPOCHS = 80
BATCH = 64
WIDTH = 32

EPS = 1e-5
ACTION_DIM = 18

CF_WEIGHT = .5
MOTION_WEIGHT = 2.
MAX_LOGIT_CORRECTION = 4.

VARIANTS = (
    "action_masked",
    "action_conditioned",
)

PERMUTATIONS = np.asarray(
    list(itertools.permutations(range(4)))
)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def write(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2)
    )


def tensor(a):
    return torch.as_tensor(
        a, dtype=torch.float32
    )


def contact(label, obj):

    values = np.asarray(
        label["object_hand_contacts"]
    )

    return float(
        np.any(values[obj] > 0)
    )


def check_initial_identity(belief, physical):

    estimated = (
        np.asarray(belief["x"]) * wm.SCALE
    )

    actual = np.asarray(
        physical["object_pose"]
    )[:, :3]

    distance = np.linalg.norm(
        estimated[:, None, :]
        - actual[None, :, :],
        axis=-1,
    )

    costs = distance[
        np.arange(4)[None],
        PERMUTATIONS
    ].sum(axis=-1)

    order = np.argsort(costs)

    mapping = PERMUTATIONS[order[0]]

    error = distance[
        np.arange(4), mapping
    ]

    margin = (
        costs[order[1]] - costs[order[0]]
    )

    assert np.array_equal(
        mapping, np.arange(4)
    ), ("Unexpected object mapping", mapping)

    assert error.max() <= .04, (
        "Uncertain anchor correspondence", error
    )

    assert margin >= .04, (
        "Ambiguous anchor correspondence", margin
    )

    return float(error.mean())


def load_rows():

    index = read(
        SOURCE / "aligned_block_index.json"
    )

    preflight = read(
        PREFLIGHT / "summary.json"
    )

    protocol = index["protocol"]

    train = set(protocol["training_seeds"])
    val = set(protocol["validation_seeds"])

    assert len(train) == 24
    assert len(val) == 8
    assert not train & val

    reserved = set(
        read(
            ROOT / "hierarchical_transitions96_v1"
            / "protocol.json"
        )["reserved_seeds"]
    )

    assert not (train | val) & reserved

    assert preflight["index_sha256"] == digest(
        SOURCE / "aligned_block_index.json"
    )

    assert preflight["contactwm_sha256"] == digest(
        Path(wm.__file__)
    )

    hashes = preflight["dataset_file_hashes"]

    for name, value in hashes.items():

        assert digest(
            SOURCE / name
        ) == value

    files = {}
    records = []

    identity_errors = []

    action_scales = np.asarray(wm.scale)
    low = np.asarray(wm.low)
    high = np.asarray(wm.high)

    assert action_scales.shape == (25,)

    for entry in index["transitions"]:

        seed = int(entry["seed"])

        assert seed in train | val

        assert (
            entry["partition"] == "train"
        ) == (seed in train)

        name = entry["file"]

        if name not in files:
            files[name] = read(SOURCE / name)

        episode = files[name][entry["option"]]

        b0 = episode["boundaries"][
            entry["start_boundary_index"]
        ]

        b1 = episode["boundaries"][
            entry["end_boundary_index"]
        ]

        belief = b0["belief"]

        physical0 = b0["physical_label"]
        physical1 = b1["physical_label"]

        obj = int(entry["target"])
        t = int(entry["start_tick"])

        assert b0["step"] == t
        assert b1["step"] == t + 5

        assert b0["executed_ticks"] == t
        assert b1["executed_ticks"] == t + 5

        if entry["matched_first_block"]:

            identity_errors.append(
                check_initial_identity(
                    belief, physical0
                )
            )

        actions = {
            int(r["step"]): r
            for r in episode["intervention"]
        }

        block = np.asarray([
            actions[k]["executed_candidate"]
            for k in range(t, t+5)
        ], dtype=np.float32)

        assert block.shape == (5, 25)

        q = np.asarray(
            belief["q"], dtype=np.float64
        )

        q_next = wm.command_update(q, block)

        np.testing.assert_allclose(
            q_next,
            b1["belief"]["q"],
            atol=1e-6,
            rtol=0,
        )

        delta = (
            (q_next[:3] - q[:3])
            / wm.SCALE
        ).astype(np.float32)

        x = np.asarray(
            belief["x"], dtype=np.float32
        )

        p = np.asarray(
            belief["p"], dtype=np.float32
        )

        v = np.asarray(
            belief["v"], dtype=np.float32
        )

        size = np.asarray(
            belief["size"], dtype=np.float32
        )

        history = np.asarray(
            belief["history"], dtype=np.float32
        )

        ages = np.asarray(belief["ages"])
        visible = np.asarray(belief["visible"])

        assert history.shape == (8, 4, 164)

        np.testing.assert_allclose(
            p.sum(-1), 1.,
            atol=1e-5,
            rtol=0,
        )

        # Small observation-derived feature vector.
        # Preserve temporal physical/contact history.
        #
        # Do not provide future beliefs, physical
        # positions, contact labels or scene seed.

        state_features = np.concatenate([
            x[obj],
            p[obj],
            v[obj],
            size[obj],

            [
                min(float(ages[obj]), 40.) / 40.,
                float(visible[obj]),
            ],

            2. * (q-low) / (high-low) - 1.,

            history[:, obj, :14].reshape(-1),
        ]).astype(np.float32)

        action_features = np.concatenate([
            block[:, :3].reshape(-1),
            delta,
        ]).astype(np.float32)

        assert action_features.shape == (
            ACTION_DIM,
        )

        features = np.concatenate([
            state_features,
            action_features,
        ])

        pos0 = np.asarray(
            physical0["object_pose"]
        )[obj, :3]

        pos1 = np.asarray(
            physical1["object_pose"]
        )[obj, :3]

        # Learn displacement, not a correction
        # to privileged absolute object position.

        physical_dx = (
            (pos1-pos0) / wm.SCALE
        ).astype(np.float32)

        records.append({
            "seed": seed,
            "partition": entry["partition"],
            "option": entry["option"],
            "first": entry["matched_first_block"],

            "target": obj,
            "tick": t,
            "gain": float(entry["gain"]),

            "x": x,
            "p": p,
            "v": v,
            "size": size,
            "q": q,
            "history": history,
            "block": block,
            "delta": delta,

            "features": features,

            "physical_dx": physical_dx,

            "contact0":
                contact(physical0, obj),

            "contact1":
                contact(physical1, obj),
        })

    assert len(records) == 1333
    assert len(identity_errors) == 96

    print("\n========== DATA AUDIT ==========")

    print("Transitions:", len(records))
    print("Train scenes:", len(train))
    print("Validation scenes:", len(val))

    print(
        "Anchor identity checks:",
        len(identity_errors),
    )

    print(
        "Mean anchor position error mm:",
        1000. * np.mean(identity_errors),
    )

    print(
        "[PASS] Command updates reproduce successor q"
    )

    print("[PASS] Authoritative reserved split excluded")

    return records, hashes


@torch.no_grad()
def frozen_predictions(rows):

    """Invoke the EXACT deployed transition.

    Capture the frozen motion experts before the
    temporal correction mixes them.
    """

    all_dx = []
    all_p = []
    all_experts = []

    for start in range(0, len(rows), 64):

        batch = rows[start:start+64]

        def stack(key):
            return np.stack([
                r[key] for r in batch
            ])

        captured = []

        def hook(module, inputs, output):

            captured.append(
                output[2].detach()
                .cpu().numpy().copy()
            )

        handle = wm.model.register_forward_hook(hook)

        try:

            nx, np_ = wm.transition(
                "temporal_action_blind_2031",

                stack("x"),
                stack("p"),
                stack("v"),
                stack("size"),
                stack("q"),

                stack("block"),
                stack("delta"),
                stack("history"),
            )

        finally:

            handle.remove()

        assert len(captured) == 1

        experts = captured[0]

        assert experts.shape == (
            len(batch), 4, 3, 3
        )

        reconstructed = (
            np_[..., None] * experts
        ).sum(axis=2)

        np.testing.assert_allclose(
            reconstructed, nx,
            atol=2e-5,
            rtol=0,
        )

        ids = np.arange(len(batch))

        target = np.asarray([
            r["target"] for r in batch
        ])

        initial = stack("x")[ids, target]

        all_dx.append(
            nx[ids, target] - initial
        )

        all_p.append(
            np_[ids, target]
        )

        all_experts.append(
            experts[ids, target]
            - initial[:, None, :]
        )

    print(
        "[PASS] Frozen dynamics and expert mixture verified"
    )

    return (
        tensor(np.concatenate(all_dx)),
        tensor(np.concatenate(all_p)),
        tensor(np.concatenate(all_experts)),
    )


class InteractionCorrection(nn.Module):

    def __init__(self, dim, action_conditioned):

        super().__init__()

        self.action_conditioned = action_conditioned

        self.net = nn.Sequential(
            nn.Linear(dim, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, 1),
        )

        # Start exactly at the frozen probability.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, base_p, experts):

        features = features.clone()

        if not self.action_conditioned:

            features[:, -ACTION_DIM:] = 0.

        correction = (
            MAX_LOGIT_CORRECTION
            * torch.tanh(
                self.net(features).squeeze(-1)
            )
        )

        base_held = base_p[:, 1].clamp(
            EPS, 1.-EPS
        )

        held = (
            torch.logit(base_held)
            + correction
        ).sigmoid()

        # Preserve the relative probabilities
        # of the two non-held modes.

        nonheld = base_p[:, [0, 2]].clamp_min(0.)

        total = nonheld.sum(
            dim=-1, keepdim=True
        )

        nonheld = torch.where(
            total > EPS,
            nonheld / total.clamp_min(EPS),
            torch.full_like(nonheld, .5),
        )

        probability = torch.stack([
            (1.-held) * nonheld[:, 0],
            held,
            (1.-held) * nonheld[:, 1],
        ], dim=-1)

        displacement = (
            probability[..., None] * experts
        ).sum(dim=1)

        return displacement, held, correction


def build_data(rows):

    frozen_dx, base_p, experts = (
        frozen_predictions(rows)
    )

    features = tensor(np.stack([
        r["features"] for r in rows
    ]))

    y = tensor(np.stack([
        r["physical_dx"] for r in rows
    ]))

    delta = tensor(np.stack([
        r["delta"] for r in rows
    ]))

    contact0 = tensor([
        r["contact0"] for r in rows
    ])

    contact1 = tensor([
        r["contact1"] for r in rows
    ])

    initial_held = tensor([
        r["p"][r["target"], 1]
        for r in rows
    ])

    train = np.asarray([
        i for i, r in enumerate(rows)
        if r["partition"] == "train"
    ])

    val = np.asarray([
        i for i, r in enumerate(rows)
        if r["partition"] == "validation"
    ])

    assert len(train) == 968
    assert len(val) == 365

    mu = features[train].mean(dim=0)

    sigma = features[train].std(
        dim=0, unbiased=False
    ).clamp_min(.05)

    features = (
        (features-mu) / sigma
    ).clamp(-10., 10.)

    assert torch.isfinite(features).all()

    return {
        "features": features,

        "base_p": base_p,
        "experts": experts,
        "frozen_dx": frozen_dx,

        "y": y,
        "delta": delta,

        "contact0": contact0,
        "contact1": contact1,
        "initial_held": initial_held,

        "train": train,
        "val": val,

        "mu": mu,
        "sigma": sigma,
    }


def matched_groups(rows, indices):

    groups = defaultdict(list)

    for i in indices:

        if rows[i]["first"]:
            groups[rows[i]["seed"]].append(i)

    result = []

    options = (
        "nominal", "explore_a", "explore_b"
    )

    for seed, ids in sorted(groups.items()):

        assert len(ids) == 3

        ids = sorted(
            ids,
            key=lambda i: options.index(
                rows[i]["option"]
            ),
        )

        result.append(ids)

    return np.asarray(result)


def train_model(rows, data, variant):

    torch.manual_seed(SEED)

    model = InteractionCorrection(
        data["features"].shape[-1],

        action_conditioned=(
            variant == "action_conditioned"
        ),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-2,
    )

    train = data["train"]

    groups = matched_groups(rows, train)

    assert groups.shape == (24, 3)

    # Each training scene receives equal total
    # weight rather than each trajectory length.
    count = defaultdict(int)

    for i in train:
        count[rows[i]["seed"]] += 1

    weights = tensor([
        1. / count[rows[i]["seed"]]
        for i in train
    ])

    weights /= weights.mean()

    def predict(ids):

        return model(
            data["features"][ids],
            data["base_p"][ids],
            data["experts"][ids],
        )

    for epoch in range(EPOCHS):

        model.train()
        losses = []

        for batch in torch.randperm(
            len(train)
        ).split(BATCH):

            ids = train[batch.numpy()]
            weight = weights[batch]

            dx, held, correction = predict(ids)

            # Hand-contact presence is an auxiliary
            # proxy, NOT exact held-mode ground truth.
            contact_loss = F.binary_cross_entropy(
                held.clamp(EPS, 1.-EPS),
                data["contact1"][ids],
                reduction="none",
            )

            motion_loss = F.smooth_l1_loss(
                dx,
                data["y"][ids],

                beta=.05,

                reduction="none",
            ).mean(dim=-1)

            loss = (
                weight * (
                    contact_loss

                    + MOTION_WEIGHT * motion_loss

                    + .01 * correction.square()
                )
            ).sum() / weight.sum()

            assert torch.isfinite(loss)

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 5.
            )

            optimizer.step()

            losses.append(float(loss.detach()))

        # Explicit matched-action effect supervision.
        # All three branches share their initial state.

        ids = groups.reshape(-1)

        dx, held, _ = predict(ids)

        dx = dx.reshape(-1, 3, 3)
        held = held.reshape(-1, 3)

        y = data["y"][ids].reshape(-1, 3, 3)

        c = data["contact1"][ids].reshape(-1, 3)

        def center(a):
            return a - a.mean(
                dim=1, keepdim=True
            )

        effect_loss = (
            F.smooth_l1_loss(
                center(dx),
                center(y),
                beta=.05,
            )

            + F.smooth_l1_loss(
                center(held),
                center(c),
                beta=.1,
            )
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        (CF_WEIGHT * effect_loss).backward()

        nn.utils.clip_grad_norm_(
            model.parameters(), 5.
        )

        optimizer.step()

        if (epoch+1) in (
            1, 20, 40, 60, EPOCHS
        ):

            print(
                "[TRAIN]",
                variant,
                "epoch", epoch+1,
                "loss", round(np.mean(losses), 6),
                "effect_loss",
                round(float(effect_loss.detach()), 6),
            )

    model.eval()

    return model


def evaluate(rows, data, ids, dx, held):

    ids = np.asarray(ids)

    dx = np.asarray(dx)[ids]

    held = np.asarray(held)[ids].clip(
        0., 1.
    )

    y = data["y"].numpy()[ids]

    c0 = data["contact0"].numpy()[ids].astype(bool)
    c1 = data["contact1"].numpy()[ids].astype(bool)

    err = np.linalg.norm(
        dx-y, axis=-1
    ) * wm.SCALE * 1000.

    retained = c0 & c1
    loss_event = c0 & ~c1
    detached = ~c0 & ~c1

    # Contact-loss discrimination among blocks
    # where physical contact initially exists.
    risk = 1.-held

    positive = risk[loss_event]
    negative = risk[retained]

    auc = None

    if len(positive) and len(negative):

        comparison = (
            positive[:, None]
            - negative[None, :]
        )

        auc = float(
            (
                (comparison > 0)
                + .5 * (comparison == 0)
            ).mean()
        )

    def mean_or_none(a):

        return (
            float(a.mean())
            if len(a)
            else None
        )

    groups = matched_groups(rows, ids)

    lookup = {
        global_id: j
        for j, global_id in enumerate(ids)
    }

    errors = []
    zero_errors = []

    matched_risk_wins = []
    informative_seeds = set()

    scene_effect_errors = []

    for group in groups:

        g = [lookup[i] for i in group]

        local_errors = []

        for a, b in itertools.combinations(g, 2):

            actual_effect = y[a]-y[b]

            predicted_effect = dx[a]-dx[b]

            effect_error = float(
                np.linalg.norm(
                    predicted_effect-actual_effect
                ) * wm.SCALE * 1000.
            )

            errors.append(effect_error)
            local_errors.append(effect_error)

            zero_errors.append(float(
                np.linalg.norm(actual_effect)
                * wm.SCALE * 1000.
            ))

            if c1[a] == c1[b]:
                continue

            # Only compare new contact loss
            # from initially contacting states.
            if not (c0[a] and c0[b]):
                continue

            good, bad = (
                (a, b) if c1[a]
                else (b, a)
            )

            correct = (
                1. if held[good] > held[bad]
                else .5 if held[good] == held[bad]
                else 0.
            )

            matched_risk_wins.append(correct)

            informative_seeds.add(
                rows[ids[a]]["seed"]
            )

        scene_effect_errors.append(
            float(np.mean(local_errors))
        )

    return {
        "blocks": len(ids),

        "position_error_mm":
            float(err.mean()),

        "retained_contact_error_mm":
            mean_or_none(err[retained]),

        "new_contact_loss_error_mm":
            mean_or_none(err[loss_event]),

        "already_detached_error_mm":
            mean_or_none(err[detached]),

        "position_error_p90_mm":
            float(np.percentile(err, 90)),

        "physical_contact_proxy_brier":
            float(np.square(held-c1).mean()),

        "initial_contact_loss_brier":
            float(
                np.square(
                    risk[c0] - (~c1[c0])
                ).mean()
            ),

        "loss_event_auroc": auc,

        "mean_risk_on_contact_loss":
            mean_or_none(positive),

        "mean_risk_on_retained_contact":
            mean_or_none(negative),

        "loss_event_recall_at_half":
            mean_or_none(
                (positive >= .5).astype(float)
            ),

        "false_alarm_rate_at_half":
            mean_or_none(
                (negative >= .5).astype(float)
            ),

        "contact_loss_events":
            int(loss_event.sum()),

        "independent_loss_scenes":
            len({
                rows[ids[i]]["seed"]
                for i in np.flatnonzero(loss_event)
            }),

        "matched_displacement_effect_error_mm":
            float(np.mean(errors)),

        "matched_zero_effect_error_mm":
            float(np.mean(zero_errors)),

        "matched_effect_error_per_scene_mm":
            scene_effect_errors,

        "matched_contact_ranking":
            mean_or_none(
                np.asarray(matched_risk_wins)
            ),

        "matched_contact_informative_pairs":
            len(matched_risk_wins),

        "matched_contact_informative_scenes":
            len(informative_seeds),
    }


def main():

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    assert not OUT.exists(), (
        "Output already exists; preserve previous run"
    )

    wm.load_components()

    rows, hashes = load_rows()

    data = build_data(rows)

    print("\n========== FROZEN MODEL PREFLIGHT ==========")

    print(
        "Feature dimension:",
        data["features"].shape[-1],
    )

    print("Frozen experts:", data["experts"].shape)

    # Check exact zero-initialized correction
    # against the original frozen mixture.

    model = InteractionCorrection(
        data["features"].shape[-1],
        True,
    )

    with torch.no_grad():

        dx, held, _ = model(
            data["features"],
            data["base_p"],
            data["experts"],
        )

        torch.testing.assert_close(
            dx,
            data["frozen_dx"],
            atol=5e-4,
            rtol=0,
        )

    print("[PASS] Zero-correction equivalence")

    OUT.mkdir(parents=True, exist_ok=False)

    write(OUT / "protocol.json", {
        "source": str(SOURCE),

        "source_hashes": hashes,

        "script_sha256": digest(__file__),

        "epochs": EPOCHS,
        "width": WIDTH,
        "seed": SEED,

        "counterfactual_weight": CF_WEIGHT,
        "motion_weight": MOTION_WEIGHT,

        "new_parameters":
            sum(
                p.numel()
                for p in model.parameters()
            ),

        "validation_used_for_model_selection": False,

        "physical_contact_is_held_proxy": True,

        "policy_training_authorized": False,

        "reserved_episode_files_opened": 0,
    })

    predictions = {
        "rigid_command": (
            data["delta"].numpy(),
            np.ones(len(rows)),
        ),

        "belief_weighted_rigid": (
            (
                data["initial_held"][:, None]
                * data["delta"]
            ).numpy(),

            data["initial_held"].numpy(),
        ),

        "frozen_contactwm": (
            data["frozen_dx"].numpy(),
            data["base_p"][:, 1].numpy(),
        ),
    }

    for variant in VARIANTS:

        model = train_model(
            rows, data, variant
        )

        with torch.no_grad():

            dx, held, correction = model(
                data["features"],
                data["base_p"],
                data["experts"],
            )

        predictions[variant] = (
            dx.numpy(),
            held.numpy(),
        )

        torch.save({
            "state_dict": model.state_dict(),

            "variant": variant,

            "feature_dim":
                data["features"].shape[-1],

            "feature_mean": data["mu"],

            "feature_std": data["sigma"],

            "train_seeds": sorted({
                rows[i]["seed"]
                for i in data["train"]
            }),

            "validation_seeds": sorted({
                rows[i]["seed"]
                for i in data["val"]
            }),

        }, OUT / f"{variant}.pt")

    report = {}

    for split in ("train", "val"):

        ids = data[split]

        report[split] = {
            name: evaluate(
                rows, data, ids, dx, held
            )
            for name, (dx, held)
            in predictions.items()
        }

        print(
            "\n==========",
            split.upper(),
            "DYNAMICS RESULTS =========="
        )

        print(
            f'{"Method":>24}'
            f'{"All mm":>10}'
            f'{"Held mm":>10}'
            f'{"Loss mm":>10}'
            f'{"CF mm":>10}'
            f'{"Brier":>10}'
            f'{"Loss AUC":>10}'
        )

        for name, r in report[split].items():

            values = [
                r["position_error_mm"],
                r["retained_contact_error_mm"],
                r["new_contact_loss_error_mm"],
                r["matched_displacement_effect_error_mm"],
                r["initial_contact_loss_brier"],
                r["loss_event_auroc"],
            ]

            text = "".join(
                f"{v:10.3f}"
                if v is not None
                else f'{"-":>10}'
                for v in values
            )

            print(f"{name:>24}" + text)

        print(
            "\n==========",
            split.upper(),
            "CONTACT RISK RESULTS =========="
        )

        print(json.dumps({
            name: {
                k: v for k, v in result.items()
                if k != "matched_effect_error_per_scene_mm"
            }
            for name, result
            in report[split].items()
        }, indent=2))

    full = report["val"]["action_conditioned"]
    masked = report["val"]["action_masked"]
    frozen = report["val"]["frozen_contactwm"]
    rigid = report["val"]["rigid_command"]

    a = np.asarray(
        full["matched_effect_error_per_scene_mm"]
    )

    b = np.asarray(
        frozen["matched_effect_error_per_scene_mm"]
    )

    difference = a-b

    rng = np.random.default_rng(SEED)

    boot = rng.integers(
        0, len(difference),
        size=(10000, len(difference)),
    )

    diagnostic = {
        "effect_error_change_vs_frozen_mm":
            float(difference.mean()),

        "paired_scene_bootstrap_ci95":
            np.percentile(
                difference[boot].mean(axis=1),
                [2.5, 97.5],
            ).tolist(),

        "effect_error_change_vs_rigid_mm":
            full["matched_displacement_effect_error_mm"]
            - rigid["matched_displacement_effect_error_mm"],

        "effect_error_change_vs_masked_mm":
            full["matched_displacement_effect_error_mm"]
            - masked["matched_displacement_effect_error_mm"],

        "contact_loss_brier_change_vs_frozen":
            full["initial_contact_loss_brier"]
            - frozen["initial_contact_loss_brier"],

        "contact_loss_brier_change_vs_masked":
            full["initial_contact_loss_brier"]
            - masked["initial_contact_loss_brier"],

        "independent_training_loss_scenes":
            report["train"]["action_conditioned"][
                "independent_loss_scenes"
            ],

        "independent_validation_loss_scenes":
            full["independent_loss_scenes"],

        # Predeclared scientific limitation:
        # insufficient independent loss events
        # to authorize imagination-based training.
        "policy_training_authorized": False,
    }

    print(
        "\n========== INTERVENTION DIAGNOSTIC =========="
    )

    print(json.dumps(
        diagnostic, indent=2
    ))

    write(OUT / "summary.json", {
        "metrics": report,
        "diagnostic": diagnostic,

        "reserved_episode_files_opened": 0,
    })

    write(OUT / "predictions.json", [
        {
            "seed": row["seed"],
            "partition": row["partition"],
            "option": row["option"],
            "tick": row["tick"],
            "gain": row["gain"],
            "target": row["target"],
            "first": row["first"],

            "contact0": row["contact0"],
            "contact1": row["contact1"],

            "physical_displacement":
                row["physical_dx"].tolist(),

            "predictions": {
                name: {
                    "displacement": dx[i].tolist(),
                    "held_probability":
                        float(held[i]),
                }
                for name, (dx, held)
                in predictions.items()
            },
        }
        for i, row in enumerate(rows)
    ])

    assert hashes == {
        name: digest(SOURCE / name)
        for name in hashes
    }

    print("[PASS] Source datasets unchanged")
    print("[PASS] Reserved trajectories unopened")
    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
