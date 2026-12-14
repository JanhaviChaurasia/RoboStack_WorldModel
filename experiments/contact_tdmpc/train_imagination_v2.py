import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import train as tr
from . import planner as pl

from .dataset import (
    OUT, read, dump, sha, verify
)

RESULT = Path(
    "experiments/contact_tdmpc/runs/imagination_v2"
)

SEED = 20261213
UPDATES = 1000
BATCH = 64
LR = 1e-4
TAU = .01

ARMS = (
    "corrected_td",
    "task_imagination",
)


def close_replay_graph(d):
    old = d["next_ids"].clone()
    recorded = old >= 0
    safe = old.clamp_min(0)

    # A transition is TD-grounded only if at least
    # one verified continuation reaches a genuine
    # episode terminal.
    reachable = d["terminal"].clone()

    rounds = 0

    while True:
        new = (
            reachable
            | (
                recorded
                & reachable[safe]
            ).any(1)
        )

        rounds += 1

        if torch.equal(new, reachable):
            break

        reachable = new

        assert rounds <= len(reachable)

    keep = recorded & reachable[safe]

    d["next_ids"] = torch.where(
        keep,
        old,
        torch.full_like(old, -1),
    )

    original_valid = d["td_valid"].clone()

    d["td_valid"] = reachable

    assert torch.equal(
        reachable,
        d["terminal"]
        | (d["next_ids"] >= 0).any(1),
    )

    assert not (
        (d["next_ids"] >= 0)
        & ~reachable[
            d["next_ids"].clamp_min(0)
        ]
    ).any()

    def stats(ids):
        return dict(
            records=len(ids),
            original_td_valid=int(
                original_valid[ids].sum()
            ),
            terminal_grounded=int(
                reachable[ids].sum()
            ),
            additionally_censored=int(
                (
                    original_valid[ids]
                    & ~reachable[ids]
                ).sum()
            ),
            removed_edges=int(
                (
                    recorded[ids]
                    & ~keep[ids]
                ).sum()
            ),
            retained_edges=int(
                keep[ids].sum()
            ),
        )

    report = dict(
        closure_rounds=rounds,
        train=stats(d["train_ids"]),
        validation=stats(d["val_ids"]),
    )

    print("\n========== GROUNDED TD GRAPH ==========")
    print(json.dumps(report, indent=2))

    return report


def reward_loss(model, z, a, d, ids):
    r = model.immediate(z, a)

    return (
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


def critic_loss(model, z, a, target, d, ids):
    q = model.q(z, a)

    yt, valid = tr.td_targets(
        target, d, ids
    )

    if not valid.any():
        return q.sum() * 0

    return tr.cross_entropy_soft(
        q[valid],
        yt[valid, None].expand_as(
            q[valid]
        ),
    )


def update(
    model, target, optimizer,
    d, ids, arm,
):
    x = d["x"][ids]
    g = d["g"][ids]
    a = d["a"][ids]

    z = model.encode(x, g)

    td = critic_loss(
        model, z, a,
        target, d, ids,
    )

    reward = reward_loss(
        model, z, a, d, ids
    )

    zero = z.sum() * 0

    consistency = zero
    physical = zero
    imagined_value = zero
    imagined_reward = zero
    two_step = zero

    mask = d["dynamics_valid"][ids]

    if mask.any():
        valid_ids = ids[mask]

        predicted = model.transition(
            z[mask], a[mask]
        )

        with torch.no_grad():
            observed = target.encode(
                d["y"][valid_ids],
                d["z"][valid_ids],
            )

        consistency = F.mse_loss(
            predicted, observed
        )

        physical = tr.physical_loss(
            model,
            predicted,
            d["y"][valid_ids],
            d["z"][valid_ids],
        )

        if arm == "task_imagination":

            next_ids = d["next_ids"][
                valid_ids
            ]

            support = next_ids >= 0

            available = support.any(1)

            if available.any():

                candidate_ids = next_ids[
                    available
                ]

                candidate_support = support[
                    available
                ]

                # Sample one verified successor
                # action per parent transition.
                sampled = torch.multinomial(
                    candidate_support.float(),
                    num_samples=1,
                )

                child = candidate_ids.gather(
                    1, sampled
                ).squeeze(1)

                assert d["td_valid"][child].all()

                imagined = predicted[available]

                child_action = d["a"][child]

                # Crucially, the critic is evaluated
                # on the PREDICTED latent.
                imagined_value = critic_loss(
                    model,
                    imagined,
                    child_action,
                    target,
                    d,
                    child,
                )

                imagined_reward = reward_loss(
                    model,
                    imagined,
                    child_action,
                    d,
                    child,
                )

                child_valid = d[
                    "dynamics_valid"
                ][child]

                if child_valid.any():

                    child_ids = child[child_valid]

                    z2 = model.transition(
                        imagined[child_valid],
                        child_action[child_valid],
                    )

                    with torch.no_grad():
                        observed2 = target.encode(
                            d["y"][child_ids],
                            d["z"][child_ids],
                        )

                    two_step = F.mse_loss(
                        z2, observed2
                    )

    loss = (
        td
        + reward
        + consistency
        + .5 * physical
    )

    if arm == "task_imagination":
        loss = (
            loss
            + imagined_value
            + .5 * imagined_reward
            + .5 * two_step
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
            td=td,
            reward=reward,
            consistency=consistency,
            physical=physical,
            imagined_value=imagined_value,
            imagined_reward=imagined_reward,
            two_step=two_step,
        ).items()
    }


@torch.no_grad()
def imagined_validation(model, target, d):
    ids = d["val_ids"]

    supported = (
        d["next_ids"][ids] >= 0
    )

    parent_pos, child_pos = torch.where(
        supported
    )

    parent = ids[parent_pos]

    child = d["next_ids"][
        parent, child_pos
    ]

    assert len(parent)

    z = model.encode(
        d["x"][parent],
        d["g"][parent],
    )

    predicted = model.transition(
        z, d["a"][parent]
    )

    observed = model.encode(
        d["x"][child],
        d["g"][child],
    )

    q_pred = model.q(
        predicted, d["a"][child]
    ).softmax(-1).mean(1)

    q_obs = model.q(
        observed, d["a"][child]
    ).softmax(-1).mean(1)

    pred_values = tr.expected(q_pred)
    obs_values = tr.expected(q_obs)

    gap = (
        pred_values - obs_values
    ).abs().mean(0)

    yt, valid = tr.td_targets(
        target, d, child
    )

    assert valid.all()

    target_values = tr.expected(yt)

    error_pred = (
        pred_values - target_values
    ).abs().mean(0)

    error_obs = (
        obs_values - target_values
    ).abs().mean(0)

    return dict(
        supported_edges=len(parent),
        imagined_observed_peak_value_gap=float(
            gap[0]
        ),
        imagined_observed_final_value_gap=float(
            gap[1]
        ),
        imagined_peak_td_mae=float(
            error_pred[0]
        ),
        imagined_final_td_mae=float(
            error_pred[1]
        ),
        observed_peak_td_mae=float(
            error_obs[0]
        ),
        observed_final_td_mae=float(
            error_obs[1]
        ),
    )


class MatchedPlanner(pl.Planner):
    """
    Adds strictly matched support diagnostics.

    All three matched modes receive exactly
    the same recorded continuation candidates.

    These are privileged diagnostics only.
    """

    @torch.no_grad()
    def score(
        self, i, mode, reference,
        child=False,
    ):
        if not mode.startswith("matched_"):
            return super().score(
                i, mode, reference,
                child=child,
            )

        a = int(self.d["a"][i])

        z = self.z_joint[i:i+1]

        direct = self.qdist(
            self.joint, z, a
        )

        if child:
            return float(
                pl.utility(direct)
            )

        valid = self.supported[i]

        if not valid.any():

            self.bump(
                "matched_fallback"
            )

            return float(
                pl.utility(direct)
            )

        next_ids = self.d["next_ids"][
            i
        ][valid]

        k = int(next_ids[0])

        # Every branch must share the same
        # actual successor belief.
        for j in next_ids.tolist():

            assert torch.equal(
                self.d["x"][k],
                self.d["x"][j],
            )

            assert torch.equal(
                self.d["g"][k],
                self.d["g"][j],
            )

        actions = torch.where(
            self.support[i]
        )[0].tolist()

        assert actions

        local = self.joint.immediate(
            z, pl.onehot(a)
        )["peak"][0].softmax(-1)

        if mode == "matched_observed":
            successor = self.z_joint[k:k+1]

        elif mode == "matched_masked":
            successor = self.joint.transition(
                z, pl.onehot(reference)
            )

        elif mode == "matched_predicted":
            successor = self.joint.transition(
                z, pl.onehot(a)
            )

        else:
            raise ValueError(mode)

        futures = []

        for b in actions:
            q = self.qdist(
                self.joint,
                successor,
                b,
            )

            futures.append(
                pl.combine_peak(local, q)
            )

        best = max(
            futures,
            key=lambda p: float(
                pl.utility(p)
            ),
        )

        self.bump(
            "matched_expansions"
        )

        return float(
            pl.utility(best)
        )


def main():
    torch.set_num_threads(2)

    assert not RESULT.exists()

    original_protocol = read(
        OUT / "training_protocol.json"
    )

    hashes = dict(
        original_protocol["source_hashes"]
    )

    # Preserve everything from V1 training and
    # V1 planning.
    for folder in (
        OUT,
        pl.RESULT,
    ):
        for p in folder.rglob("*"):
            if p.is_file():
                hashes[str(p)] = sha(p)

    for p in Path(__file__).parent.glob("*.py"):
        hashes[str(p)] = sha(p)

    verify(hashes)

    try:
        d = pl.load_data()

        graph = close_replay_graph(d)

        labels, support, supported = (
            pl.prepare_support(d)
        )

        train = d["train_ids"]

        RESULT.mkdir(
            parents=True,
            exist_ok=False,
        )

        protocol = dict(
            arms=ARMS,
            updates=UPDATES,
            batch=BATCH,
            lr=LR,
            ema=TAU,
            seed=SEED,
            initialization="V1 joint checkpoint",
            terminal_reachable_bootstrapping=True,
            imagined_value_weight=1.,
            imagined_reward_weight=.5,
            two_step_weight=.5,
            physical_weight=.5,
            utility="peak + 0.25 * final",
            source_hashes=hashes,
            simulation=False,
        )

        dump(
            RESULT / "protocol.json",
            protocol,
        )

        results = {
            "complete": False,
            "graph": graph,
            "arms": {},
        }

        critic = pl.load_model(
            "critic_only"
        )

        for arm in ARMS:

            torch.manual_seed(SEED)

            rng = np.random.default_rng(SEED)

            model = pl.load_model(
                "joint"
            )

            model.requires_grad_(True)
            model.train()

            target = copy.deepcopy(model)

            target.eval()
            target.requires_grad_(False)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=LR,
                weight_decay=1e-4,
            )

            print(
                "\n========== TRAIN",
                arm, "=========="
            )

            history = []

            for step in range(
                1, UPDATES + 1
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
                        "[TRAIN]",
                        arm, step,
                        json.dumps(mean),
                    )

            model.eval()

            torch.save(
                dict(
                    model=model.state_dict(),
                    target=target.state_dict(),
                    arm=arm,
                    protocol_sha256=sha(
                        RESULT / "protocol.json"
                    ),
                ),
                RESULT / f"{arm}.pt",
            )

            validation = tr.validate(
                model,
                target,
                d,
                "joint",
            )

            imagined = imagined_validation(
                model,
                target,
                d,
            )

            print(
                "\n========== IMAGINED VALUE",
                arm, "=========="
            )

            print(json.dumps(
                imagined, indent=2
            ))

            model.requires_grad_(False)

            z = pl.encode_all(
                model, d
            )

            head, head_metrics = pl.fit_head(
                d, z, labels, support
            )

            torch.save(
                head.state_dict(),
                RESULT / f"{arm}_head.pt",
            )

            planner = MatchedPlanner(
                model,
                critic,
                head,
                d,
                support,
                supported,
            )

            methods = {}

            # D1 first. Deeper planning is
            # deliberately deferred.
            for mode in (
                "joint_d0",
                "joint_d1",
                "masked_d1",
                "matched_predicted",
                "matched_masked",
                "matched_observed",
            ):
                r = pl.evaluate(
                    planner, mode
                )

                methods[mode] = r

                print(
                    "[PLANNING]",
                    arm, mode,
                    json.dumps({
                        k: v
                        for k, v in r.items()
                        if k != "decisions"
                    }),
                )

            comparisons = {}

            for a, b in (
                ("joint_d1", "joint_d0"),
                ("joint_d1", "masked_d1"),
                (
                    "matched_predicted",
                    "matched_masked",
                ),
                (
                    "matched_observed",
                    "matched_predicted",
                ),
            ):
                key = f"{a}_vs_{b}"

                comparisons[key] = pl.compare(
                    methods[a],
                    methods[b],
                )

                print(
                    "[PAIRED]",
                    arm, key,
                    json.dumps(
                        comparisons[key]
                    ),
                )

            results["arms"][arm] = dict(
                validation=validation,
                imagined=imagined,
                head=head_metrics,
                methods=methods,
                comparisons=comparisons,
            )

            dump(
                RESULT / "results.json",
                results,
            )

        control = results["arms"][
            "corrected_td"
        ]["methods"]

        imagination = results["arms"][
            "task_imagination"
        ]["methods"]

        across = {}

        print("\n========== V2 ARM COMPARISON ==========")

        for mode in control:

            across[mode] = pl.compare(
                imagination[mode],
                control[mode],
            )

            print(
                "[IMAGINATION VS CONTROL]",
                mode,
                json.dumps(across[mode]),
            )

        results["across_arms"] = across
        results["complete"] = True

        dump(
            RESULT / "results.json",
            results,
        )

        print("\n========== FINAL TABLE ==========")

        for arm in ARMS:
            r = results["arms"][arm]

            print("[VALUE GAP]", arm, json.dumps(
                r["imagined"]
            ))

            for mode, m in r["methods"].items():

                print(
                    "[SUMMARY]",
                    arm, mode,
                    "peak", m["peak"],
                    "final", m["final"],
                    "four_peak", m["four_peak"],
                    "four_final", m["four_final"],
                )

        print("[PASS] V2 experiment complete")
        print("[PASS] No simulation")
        print("[PASS] Separate V2 checkpoints")

    finally:
        verify(hashes)

        print("[PASS] All V1 results unchanged")
        print("[PASS] Inherited data unchanged")
        print("[PASS] Inherited checkpoints unchanged")


if __name__ == "__main__":
    main()
