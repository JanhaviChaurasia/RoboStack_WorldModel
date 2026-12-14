import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import (
    OUT, read, dump, sha, verify
)

from .model import ContactTDModel

ROOT = Path("experiments/contact_tdmpc")
RESULT = ROOT / "runs/frozen_planning_v1"

SEED = 20261213
HEAD_UPDATES = 400
BATCH = 64
DEVICE = torch.device("cpu")

VALUES = torch.arange(5).float()

MODES = (
    "critic_only",
    "joint_d0",
    "joint_d1",
    "joint_d2",
    "masked_d1",
    "masked_d2",
    "observed_d1",
)


def expected(p):
    return p @ VALUES


def utility(p):
    v = expected(p)
    return v[0] + .25 * v[1]


def peak_max(a, b):
    # Approximate distribution of max(A,B).
    # Uses independent marginal distributions.
    cdf = a.cumsum(-1) * b.cumsum(-1)

    p = torch.diff(
        cdf,
        prepend=torch.zeros_like(cdf[:1]),
    ).clamp_min(0)

    return p / p.sum().clamp_min(1e-8)


def combine_peak(prefix, dist):
    return torch.stack([
        peak_max(prefix, dist[0]),
        dist[1],
    ])


def onehot(a):
    return torch.tensor(
        [int(a)],
        dtype=torch.long,
    )


class ContinuationHead(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(132, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 7),
        )

    def forward(self, z, a):
        v = torch.cat([
            z,
            F.one_hot(a, 4).float(),
        ], dim=-1)

        out = self.net(v)

        return (
            out[:, :3],
            out[:, 3:],
        )


def load_model(arm):
    path = OUT / f"{arm}.pt"

    ck = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True,
    )

    assert ck["arm"] == arm

    assert ck["protocol_sha256"] == sha(
        OUT / "training_protocol.json"
    )

    m = ContactTDModel().to(DEVICE)

    m.load_state_dict(
        ck["model"], strict=True
    )

    m.eval().requires_grad_(False)

    return m


def load_data():
    with np.load(
        OUT / "replay.npz",
        allow_pickle=False,
    ) as f:

        return {
            k: torch.as_tensor(
                f[k], device=DEVICE
            )
            for k in f.files
        }


def prepare_support(d):
    ids = d["next_ids"]
    safe_ids = ids.clamp_min(0)

    recorded = ids >= 0

    # Do not select continuation records whose
    # own TD targets were censored.
    supported = (
        recorded
        & d["td_valid"][safe_ids]
    )

    counts = torch.zeros(
        (len(ids), 4),
        dtype=torch.float32,
    )

    counts.scatter_add_(
        1,
        d["a"][safe_ids],
        supported.float(),
    )

    support = counts > 0

    # Boundary classes:
    # 0 = verified supported continuation
    # 1 = true episode terminal
    # 2 = censored / unsupported continuation
    labels = torch.full(
        (len(ids),), 2,
        dtype=torch.long,
    )

    labels[support.any(1)] = 0
    labels[d["terminal"]] = 1

    assert not (
        d["terminal"] & support.any(1)
    ).any()

    train = d["train_ids"]

    print(
        "[TRAIN EDGES TO CENSORED RECORDS]",
        int((
            recorded[train]
            & ~supported[train]
        ).sum())
    )

    print(
        "[TRAIN BOUNDARY COUNTS]",
        torch.bincount(
            labels[train], minlength=3
        ).tolist()
    )

    return labels, support, supported


@torch.no_grad()
def encode_all(model, d):
    zs = []

    for start in range(0, len(d["x"]), 256):
        sl = slice(start, start + 256)

        zs.append(
            model.encode(
                d["x"][sl], d["g"][sl]
            )
        )

    return torch.cat(zs)


def fit_head(d, z, labels, support):
    torch.manual_seed(SEED)

    rng = np.random.default_rng(SEED)

    h = ContinuationHead().to(DEVICE)

    optimizer = torch.optim.AdamW(
        h.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    train = d["train_ids"]

    for step in range(
        1, HEAD_UPDATES + 1
    ):
        ids = train[
            torch.as_tensor(
                rng.choice(
                    len(train),
                    BATCH,
                    replace=False,
                )
            )
        ]

        b, s = h(
            z[ids], d["a"][ids]
        )

        boundary = F.cross_entropy(
            b, labels[ids]
        )

        mask = labels[ids] == 0

        if mask.any():
            candidates = (
                F.binary_cross_entropy_with_logits(
                    s[mask],
                    support[ids][mask].float(),
                )
            )
        else:
            candidates = s.sum() * 0

        loss = boundary + candidates

        assert torch.isfinite(loss)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(
                "[HEAD TRAIN]", step,
                "loss", float(loss.detach()),
            )

    h.eval().requires_grad_(False)

    with torch.no_grad():
        val = d["val_ids"]

        b, s = h(
            z[val], d["a"][val]
        )

        pred = b.argmax(1)

        mask = labels[val] == 0

        pp = s[mask].sigmoid() >= .5
        yy = support[val][mask]

        tp = int((pp & yy).sum())
        fp = int((pp & ~yy).sum())
        fn = int((~pp & yy).sum())

        metrics = dict(
            boundary_accuracy=float(
                (pred == labels[val])
                .float().mean()
            ),
            candidate_precision=(
                tp / max(1, tp + fp)
            ),
            candidate_recall=(
                tp / max(1, tp + fn)
            ),
            exact_candidate_sets=float(
                (pp == yy)
                .all(1).float().mean()
            ),
        )

    print("\n========== CONTINUATION HEAD ==========")
    print(json.dumps(metrics, indent=2))

    return h, metrics


class Planner:

    def __init__(
        self, joint, critic, head,
        d, support, supported,
    ):
        self.joint = joint
        self.critic = critic
        self.head = head
        self.d = d
        self.support = support
        self.supported = supported

        self.z_joint = encode_all(
            joint, d
        )

        self.z_critic = encode_all(
            critic, d
        )

        self.calls = {}

    def bump(self, key):
        self.calls[key] = (
            self.calls.get(key, 0) + 1
        )

    def qdist(self, model, z, a):
        return model.q(
            z, onehot(a)
        ).softmax(-1).mean(1)[0]

    def rollout(
        self,
        z,
        a,
        depth,
        prefix,
        masked=False,
        reference=None,
        observed_id=None,
    ):
        self.bump("queries")

        direct = combine_peak(
            prefix,
            self.qdist(self.joint, z, a),
        )

        if depth == 0:
            return direct

        local = self.joint.immediate(
            z, onehot(a)
        )["peak"][0].softmax(-1)

        new_prefix = peak_max(
            prefix, local
        )

        if observed_id is not None:
            # Privileged diagnostic only.
            # Use observed successor and supported
            # continuation actions, not true return.

            ids = self.d["next_ids"][
                observed_id
            ]

            ok = self.supported[
                observed_id
            ]

            if not ok.any():
                self.bump(
                    "observed_fallback"
                )
                return direct

            k = int(ids[ok][0])

            successor = self.z_joint[
                k:k+1
            ]

            actions = torch.where(
                self.support[observed_id]
            )[0].tolist()

            probability = 1.0

        else:
            # Deployable prediction path.
            # No archive successor labels queried.
            boundary, candidate = self.head(
                z, onehot(a)
            )

            probability = float(
                boundary.softmax(-1)[0, 0]
            )

            actions = torch.where(
                candidate[0].sigmoid() >= .5
            )[0].tolist()

            if not actions:
                self.bump(
                    "empty_support_fallback"
                )
                return direct

            transition_action = a

            if masked:
                assert reference is not None
                transition_action = reference

            successor = self.joint.transition(
                z,
                onehot(transition_action),
            )

        assert actions

        futures = []

        for b in actions:
            futures.append(
                self.rollout(
                    successor,
                    b,
                    depth - 1,
                    new_prefix,
                    masked=masked,
                    reference=actions[0],
                )
            )

        future = max(
            futures,
            key=lambda p: float(utility(p)),
        )

        self.bump("imagined_expansions")

        # The checkpoint has no independently
        # trained terminal-return dynamics head.
        #
        # Therefore use direct Q as a conservative
        # fallback for noncontinuation probability.
        #
        # This is a hybrid diagnostic, not an exact
        # terminal Bellman decomposition.
        return (
            probability * future
            + (1 - probability) * direct
        )

    @torch.no_grad()
    def score(
        self, i, mode, reference,
        child=False,
    ):
        a = int(self.d["a"][i])

        prefix = torch.tensor(
            [1., 0., 0., 0., 0.]
        )

        if mode == "critic_only":
            z = self.z_critic[i:i+1]

            return float(utility(
                self.qdist(
                    self.critic, z, a
                )
            ))

        z = self.z_joint[i:i+1]

        if mode == "joint_d0":
            depth = 0

        elif mode in (
            "joint_d1",
            "masked_d1",
            "observed_d1",
        ):
            depth = 1

        else:
            depth = 2

        # Replan after first real manipulation.
        if child:
            depth = max(0, depth - 1)

        dist = self.rollout(
            z,
            a,
            depth,
            prefix,
            masked=mode.startswith("masked"),
            reference=reference,
            observed_id=(
                i if mode == "observed_d1"
                and depth > 0
                else None
            ),
        )

        result = float(utility(dist))

        assert np.isfinite(result)

        return result


def paired(d):
    d = np.asarray(
        d, dtype=np.float64
    )

    rng = np.random.default_rng(SEED)

    b = d[rng.integers(
        0, len(d),
        size=(10000, len(d)),
    )].mean(1)

    return dict(
        gain=float(d.mean()),
        ci95=np.quantile(
            b, [.025, .975]
        ).tolist(),
        higher=int((d > 0).sum()),
        lower=int((d < 0).sum()),
        equal=int((d == 0).sum()),
    )


def matched_inputs(d, ids):
    a = ids[0]

    return all(
        torch.equal(d["x"][a], d["x"][i])
        and torch.equal(d["g"][a], d["g"][i])
        for i in ids
    )


def evaluate(planner, mode):
    trees = read(
        OUT / "evaluation_trees.json"
    )

    decisions = []
    planner.calls = {}

    mismatched_roots = 0
    mismatched_children = 0

    for seed, branches in trees.items():
        roots = sorted({
            b["root"] for b in branches
        })

        root_rows = {
            rp: next(
                b for b in branches
                if b["root"] == rp
                and b["child"] == 0
            )
            for rp in roots
        }

        nominal = root_rows[0]

        root_ids = [
            root_rows[r]["ids"][0]
            for r in roots
        ]

        if not matched_inputs(
            planner.d, root_ids
        ):
            mismatched_roots += 1

        reference = int(
            planner.d["a"][
                nominal["ids"][0]
            ]
        )

        scores = [
            planner.score(
                i, mode, reference
            )
            for i in root_ids
        ]

        rp = roots[int(np.argmax(scores))]

        choices = sorted([
            b for b in branches
            if b["root"] == rp
        ], key=lambda b: b["child"])

        if len(choices) > 1:

            child_ids = [
                b["ids"][1]
                for b in choices
            ]

            if not matched_inputs(
                planner.d, child_ids
            ):
                mismatched_children += 1

            ref_child = int(
                planner.d["a"][child_ids[0]]
            )

            child_scores = [
                planner.score(
                    i, mode, ref_child,
                    child=True,
                )
                for i in child_ids
            ]

            chosen = choices[
                int(np.argmax(child_scores))
            ]

        else:
            child_scores = []
            chosen = choices[0]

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
            root_scores=scores,
            child_scores=child_scores,
        ))

    def arr(k):
        return np.asarray([
            r[k] for r in decisions
        ])

    return dict(
        scenes=len(decisions),
        peak=float(arr("peak").mean()),
        final=float(arr("final").mean()),
        four_peak=int(
            (arr("peak") == 4).sum()
        ),
        four_final=int(
            (arr("final") == 4).sum()
        ),
        peak_gain=paired(
            arr("peak") - arr("nominal_peak")
        ),
        final_gain=paired(
            arr("final") - arr("nominal_final")
        ),
        peak_regret=float(
            (
                arr("oracle_peak")
                - arr("peak")
            ).mean()
        ),
        final_regret=float(
            (
                arr("oracle_final")
                - arr("final")
            ).mean()
        ),
        mismatched_root_inputs=mismatched_roots,
        mismatched_child_inputs=mismatched_children,
        rollout_calls=dict(planner.calls),
        decisions=decisions,
    )


def compare(a, b):
    aa = {
        r["seed"]: r
        for r in a["decisions"]
    }

    bb = {
        r["seed"]: r
        for r in b["decisions"]
    }

    assert set(aa) == set(bb)

    return dict(
        peak=paired([
            aa[s]["peak"] - bb[s]["peak"]
            for s in aa
        ]),
        final=paired([
            aa[s]["final"] - bb[s]["final"]
            for s in aa
        ]),
        changed_roots=sum(
            aa[s]["root"] != bb[s]["root"]
            for s in aa
        ),
        changed_decisions=sum(
            (
                aa[s]["root"], aa[s]["child"]
            ) != (
                bb[s]["root"], bb[s]["child"]
            )
            for s in aa
        ),
    )


def main():
    torch.set_num_threads(2)

    assert not RESULT.exists()

    protocol = read(
        OUT / "training_protocol.json"
    )

    hashes = dict(
        protocol["source_hashes"]
    )

    # Preserve every file from the first training.
    for path in OUT.rglob("*"):
        if path.is_file():
            hashes[str(path)] = sha(path)

    hashes[str(Path(__file__))] = sha(
        Path(__file__)
    )

    verify(hashes)

    try:
        d = load_data()

        joint = load_model("joint")
        critic = load_model("critic_only")

        assert not (
            set(d["seeds"][d["train_ids"]].tolist())
            & set(d["seeds"][d["val_ids"]].tolist())
        )

        labels, support, supported = (
            prepare_support(d)
        )

        z = encode_all(joint, d)

        head, head_metrics = fit_head(
            d, z, labels, support
        )

        planner = Planner(
            joint, critic, head,
            d, support, supported,
        )

        results = {}

        for mode in MODES:
            print(
                "\n========== EVALUATE",
                mode,
                "==========",
            )

            r = evaluate(
                planner, mode
            )

            results[mode] = r

            print("[RESULT]", mode, json.dumps({
                k: v for k, v in r.items()
                if k != "decisions"
            }))

        original = read(
            OUT / "results.json"
        )

        for mode, source in (
            ("critic_only", "critic_only"),
            ("joint_d0", "joint"),
        ):
            old = original[source][
                "direct_archive"
            ]

            new = results[mode]

            for k in ("peak", "final"):
                assert np.isclose(
                    old[k], new[k]
                ), (
                    "Direct critic mismatch",
                    mode, k,
                    old[k], new[k],
                )

            print(
                "[PASS DIRECT REPRODUCTION]",
                mode,
            )

        comparisons = {}

        for a, b in (
            ("joint_d1", "joint_d0"),
            ("joint_d2", "joint_d0"),
            ("joint_d2", "joint_d1"),
            ("joint_d1", "masked_d1"),
            ("joint_d2", "masked_d2"),
            ("observed_d1", "joint_d1"),
        ):
            key = f"{a}_vs_{b}"

            comparisons[key] = compare(
                results[a], results[b]
            )

            print(
                "[PAIRED COMPARISON]",
                key,
                json.dumps(
                    comparisons[key]
                ),
            )

        verify(hashes)

        RESULT.mkdir(
            parents=True,
            exist_ok=False,
        )

        torch.save(
            head.state_dict(),
            RESULT / "continuation_head.pt",
        )

        dump(
            RESULT / "results.json",
            dict(
                complete=True,
                head_metrics=head_metrics,
                methods=results,
                comparisons=comparisons,
            )
        )

        dump(
            RESULT / "protocol.json",
            dict(
                seed=SEED,
                head_updates=HEAD_UPDATES,
                continuation_threshold=.5,
                utility="peak + 0.25 * final",
                learned_dynamics_frozen=True,
                td_critics_frozen=True,
                observed_successor_diagnostic=True,
                simulation=False,
                source_hashes=hashes,
            )
        )

        print("\n========== FINAL COMPARISON ==========")

        for mode in MODES:
            r = results[mode]

            print("[SUMMARY]", mode, json.dumps({
                "peak": r["peak"],
                "final": r["final"],
                "peak_regret": r["peak_regret"],
                "final_regret": r["final_regret"],
                "four_peak": r["four_peak"],
                "four_final": r["four_final"],
                "rollout_calls": r["rollout_calls"],
            }))

        print("[PASS] Planning evaluation complete")
        print("[PASS] No simulator collection")
        print("[PASS] No world model retraining")
        print("[PASS] Separate results", RESULT)

    finally:
        verify(hashes)

        print("[PASS] Inherited sources unchanged")
        print("[PASS] Inherited checkpoints unchanged")


if __name__ == "__main__":
    main()
