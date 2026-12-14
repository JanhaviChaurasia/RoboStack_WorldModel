import json
from pathlib import Path

import numpy as np
import torch

from . import planner as pl
from . import paired_value_v4 as v4

from .dataset import (
    OUT, read, dump, sha, verify
)

from experiments.contactwm_mpc import (
    hrwm_expanded_global_live_v1 as gl
)

from assignment.training.planning import (
    structured_agent as wm
)

RESULT = Path(
    "experiments/contact_tdmpc/runs/live_paired_smoke_v1"
)

N_SCENES = 4
SEED = 20261213


def load_paired():

    path = v4.RESULT / "paired.pt"

    ck = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert ck["arm"] == "paired"

    assert ck["protocol_sha256"] == sha(
        v4.RESULT / "protocol.json"
    )

    model = pl.ContactTDModel()

    model.load_state_dict(
        ck["model"], strict=True
    )

    return model.eval().requires_grad_(False)


def main():

    torch.set_num_threads(2)

    assert not RESULT.exists()

    results = read(
        v4.RESULT / "results.json"
    )

    assert results["complete"]

    hashes = dict(
        read(
            v4.RESULT / "protocol.json"
        )["source_hashes"]
    )

    for folder in (
        OUT, v4.RESULT, pl.RESULT
    ):
        for path in folder.rglob("*"):
            if path.is_file():
                hashes[str(path)] = sha(path)

    for path in (
        Path(__file__),
        Path(gl.__file__),
        Path(gl.live.__file__),
        Path(wm.__file__),
    ):
        hashes[str(path)] = sha(path)

    verify(hashes)

    expected = {
        int(r["seed"]): r
        for r in results["arms"]["paired"]
            ["methods"]["joint_d0"]["decisions"]
    }

    assert len(expected) == 40

    gp = read(
        gl.SOURCE / "protocol.json"
    )

    assert set(expected) == set(
        gp["evaluation"]
    )

    assert not set(expected) & set(
        gp["expanded_train"]
    )

    rng = np.random.default_rng(SEED)

    seeds = sorted(
        map(int, rng.choice(
            sorted(expected),
            size=N_SCENES,
            replace=False,
        ))
    )

    model = load_paired()

    RESULT.mkdir(
        parents=True,
        exist_ok=False,
    )

    dump(
        RESULT / "protocol.json",
        dict(
            scenes=seeds,
            seed=SEED,
            mode="paired_direct_critic",
            utility="peak + .25 * final",
            controller="unchanged",
            official_evaluation=False,
            source_hashes=hashes,
        )
    )

    print("[SCENES]", seeds)

    live = gl.live

    original_scores = live.ensemble_scores

    @torch.no_grad()
    def paired_scores(
        models, b, actions, depth, dev
    ):

        # Uses only the live observation-derived
        # ContactWM belief and candidate indices.

        x, g = live.v.encode(b)

        n = len(actions)

        x = torch.as_tensor(
            x, dtype=torch.float32
        ).unsqueeze(0).expand(n, -1, -1)

        g = torch.as_tensor(
            g, dtype=torch.float32
        ).unsqueeze(0).expand(n, -1)

        a = torch.as_tensor(
            actions, dtype=torch.long
        )

        z = model.encode(x, g)

        q = model.q(
            z, a
        ).softmax(-1)

        values = q @ torch.arange(
            5, dtype=torch.float32
        )

        scores = (
            values[..., 0]
            + .25 * values[..., 1]
        )

        # Shape: critics x candidate actions.
        per_critic = (
            scores.T.cpu().numpy()
        )

        mean = per_critic.mean(0)

        assert mean.shape == (n,)
        assert np.isfinite(mean).all()

        return mean, per_critic

    rows = []

    try:

        wm.load_components()

        live.ensemble_scores = paired_scores

        for seed in seeds:

            print(
                "\n[RUN LIVE]", seed,
                flush=True,
            )

            # Reuse the existing live wrapper.
            # Only its candidate scoring is replaced.

            with torch.inference_mode():

                row = live.run(
                    seed,
                    "compact_d2",
                    [model],
                    gl.DEVICE,
                )

            ref = expected[seed]

            match = (
                int(row["peak"]) == ref["peak"]
                and int(row["final"]) == ref["final"]
            )

            report = dict(
                seed=seed,
                expected_peak=ref["peak"],
                expected_final=ref["final"],
                live_peak=int(row["peak"]),
                live_final=int(row["final"]),
                archived_root=ref["root"],
                archived_child=ref["child"],
                outcome_match=match,
                live_decisions=row["decisions"],
                action_sha256=row["action_sha256"],
            )

            dump(
                RESULT / f"{seed}.json",
                row,
            )

            rows.append(report)

            print(
                "[LIVE RESULT]",
                json.dumps(report),
                flush=True,
            )

            dump(
                RESULT / "progress.json",
                rows,
            )

        summary = dict(
            complete=len(rows) == N_SCENES,
            scenes=len(rows),
            outcome_matches=sum(
                r["outcome_match"]
                for r in rows
            ),
            archived_peak=float(np.mean([
                r["expected_peak"] for r in rows
            ])),
            archived_final=float(np.mean([
                r["expected_final"] for r in rows
            ])),
            live_peak=float(np.mean([
                r["live_peak"] for r in rows
            ])),
            live_final=float(np.mean([
                r["live_final"] for r in rows
            ])),
            records=rows,
        )

        dump(
            RESULT / "summary.json",
            summary,
        )

        print("\n========== LIVE SUMMARY ==========")

        print(json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k != "records"
            },
            indent=2,
        ))

        print("[PASS] Live integration completed")

    finally:

        live.ensemble_scores = original_scores

        verify(hashes)

        print("[PASS] Previous experiments unchanged")
        print("[PASS] Existing checkpoints unchanged")
        print("[PASS] Original scoring restored")


if __name__ == "__main__":
    main()
