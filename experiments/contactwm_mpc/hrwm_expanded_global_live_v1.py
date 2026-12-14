"""Live validation of the expanded compact ContactWM.

Identical global decision hooks and controller.
Only the global world-model checkpoints differ.
"""

import contextlib
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from . import hrwm_global_scaling_v1 as scaling
from . import hrwm_live_compact_eval_v1 as live

p = scaling.p
v = scaling.v

SOURCE = v.ROOT / "hrwm_global_scaling_v1"
BASE = v.ROOT / "hrwm_probabilistic_v1"
OUT = v.ROOT / "hrwm_expanded_global_live_v1"

MODES = ("nominal", "frozen", "expanded")

DEVICE = torch.device("cpu")


def sha(path):
    return scaling.sha(path)


def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(value, indent=2)
    )

    os.replace(tmp, path)


def release_check():
    subprocess.run(
        [
            "sha256sum", "--quiet", "-c",
            "releases/structured-wm-2.82/SHA256SUMS",
        ],
        check=True,
    )


def load_models(protocol):

    frozen = [
        scaling.load_frozen(f, DEVICE)
        for f in range(4)
    ]

    expanded = []

    for f in range(4):

        path = SOURCE / f"fold{f}_expanded.pt"

        ck = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        assert ck["arm"] == "expanded"
        assert ck["fold"] == f
        assert not ck["action_masked"]

        assert ck["train_seeds"] == (
            protocol["expanded_train"]
        )

        assert ck["evaluation_seeds"] == (
            protocol["evaluation"]
        )

        assert ck["protocol_sha256"] == sha(
            SOURCE / "protocol.json"
        )

        m = p.Model("compact1")

        m.load_state_dict(
            ck["state_dict"], strict=True
        )

        expanded.append(m.to(DEVICE).eval())

    return {
        "frozen": frozen,
        "expanded": expanded,
    }


def nominal_run(seed):

    raw, digest = live.h.baseline(seed)

    return {
        "seed": seed,
        "mode": "nominal",
        "peak": int(raw["max_placed"]),
        "final": int(raw["final_count"]),
        "result": raw,
        "executed_action_sha256": digest,
    }


def planning_run(seed, mode, models):

    with torch.no_grad():

        row = live.run(
            seed,
            "compact_d2",
            models,
            DEVICE,
        )

    row["mode"] = mode

    assert int(row["seed"]) == seed
    assert "peak" in row
    assert "final" in row
    assert "decisions" in row

    return row


def outcome(row):
    return (
        int(row["peak"]),
        int(row["final"]),
    )


def compare(rows, name, reference):

    result = scaling.compare(
        rows, name, reference
    )

    result["peak_delta_total"] = int(sum(
        row[name]["peak"]
        - row[reference]["peak"]
        for row in rows
    ))

    result["final_delta_total"] = int(sum(
        row[name]["final"]
        - row[reference]["final"]
        for row in rows
    ))

    return result


def report(rows):

    summary = {
        "scenes": len(rows),
        "frozen_vs_nominal": compare(
            rows, "frozen", "nominal"
        ),
        "expanded_vs_nominal": compare(
            rows, "expanded", "nominal"
        ),
        "expanded_vs_frozen": compare(
            rows, "expanded", "frozen"
        ),
    }

    summary["archive_agreement"] = {}

    for mode in MODES:

        key = (
            "nominal"
            if mode == "nominal"
            else mode + "_d2"
        )

        exact = sum(
            outcome(row[mode])
            == outcome(row["archived"][key])
            for row in rows
        )

        summary["archive_agreement"][mode] = {
            "exact_peak_final": exact,
            "total": len(rows),
            "fraction": exact / len(rows),
        }

    return summary


def main():

    release_check()

    torch.set_num_threads(2)

    protocol = v.read(
        SOURCE / "protocol.json"
    )

    source_summary = v.read(
        SOURCE / "summary.json"
    )

    archived = {
        row["seed"]: row
        for row in v.read(SOURCE / "rows.json")
    }

    seeds = list(map(
        int, protocol["evaluation"]
    ))

    train = set(
        protocol["expanded_train"]
    )

    cfg = v.read(v.CFG)
    original_proto = v.read(v.PROTO)

    protected_seeds = set(
        cfg["macro_validation"]
    )

    protected_seeds.update(
        cfg.get("reserved", [])
    )

    protected_seeds.update(
        original_proto["reserved_seeds"]
    )

    assert len(seeds) == 40
    assert len(set(seeds)) == 40
    assert set(seeds) == set(archived)

    assert not set(seeds) & train
    assert not set(seeds) & protected_seeds

    assert source_summary[
        "evaluation_scenes"
    ] == 40

    paths = [
        Path(__file__),
        Path(scaling.__file__),
        Path(live.__file__),
        Path(p.__file__),
        Path(v.__file__),
        SOURCE / "protocol.json",
        SOURCE / "rows.json",
        SOURCE / "summary.json",
    ]

    paths.extend(
        SOURCE / f"fold{f}_expanded.pt"
        for f in range(4)
    )

    paths.extend(
        BASE / f"fold{f}_compact1.pt"
        for f in range(4)
    )

    hashes = {
        str(path): sha(path)
        for path in paths
    }

    manifest = {
        "seeds": seeds,
        "modes": list(MODES),
        "source_hashes": hashes,
        "device": str(DEVICE),
        "ensemble_members": 4,
        "global_planner": "existing_compact_d2",
        "local_controller": "unchanged",
        "training": False,
        "development_only": True,
        "protected_overlap": 0,
    }

    OUT.mkdir(
        parents=True, exist_ok=True
    )

    protocol_path = OUT / "protocol.json"

    if protocol_path.exists():

        assert v.read(
            protocol_path
        ) == manifest, "Resume protocol mismatch"

        print("[RESUME] Protocol verified")

    else:

        assert not any(OUT.iterdir())
        dump(protocol_path, manifest)

    models = load_models(protocol)

    live.h.wm.load_components()

    rows = []

    for n, seed in enumerate(seeds, 1):

        print(
            "\n========== SCENE",
            n, "/", len(seeds), seed,
            "==========",
            flush=True,
        )

        row = {
            "seed": seed,
            "archived": {
                name: archived[seed][name]
                for name in (
                    "nominal",
                    "frozen_d2",
                    "expanded_d2",
                )
            },
        }

        for mode in MODES:

            path = OUT / f"{seed}_{mode}.json"

            if path.exists():

                result = v.read(path)

                assert result["seed"] == seed
                assert result["mode"] == mode

                print(
                    "[RESUME]", seed, mode,
                    flush=True,
                )

            else:

                with path.with_suffix(
                    ".log"
                ).open("w") as log:

                    with contextlib.redirect_stdout(
                        log
                    ):

                        if mode == "nominal":

                            result = nominal_run(
                                seed
                            )

                        else:

                            result = planning_run(
                                seed,
                                mode,
                                models[mode],
                            )

                dump(path, result)

            row[mode] = result

            archive_key = (
                "nominal"
                if mode == "nominal"
                else mode + "_d2"
            )

            expected = outcome(
                row["archived"][archive_key]
            )

            actual = outcome(result)

            print(
                "[RESULT]",
                seed,
                mode,
                "live", actual,
                "archived", expected,
                "match", actual == expected,
                flush=True,
            )

            if mode == "nominal":

                assert actual == expected, (
                    "Nominal regression failure",
                    seed,
                    actual,
                    expected,
                )

        rows.append(row)

        dump(
            OUT / "partial_rows.json",
            rows,
        )

        if n % 5 == 0:

            partial = report(rows)

            dump(
                OUT / "partial_summary.json",
                partial,
            )

            print(
                "[PARTIAL]",
                json.dumps(partial),
                flush=True,
            )

        release_check()

    assert len(rows) == 40

    summary = report(rows)

    summary.update({
        "complete": True,
        "episodes": len(rows) * len(MODES),
        "closed_loop_tested": True,
        "training": False,
        "protected_overlap": 0,
    })

    for path, digest in hashes.items():

        assert sha(path) == digest, path

    dump(OUT / "rows.json", rows)
    dump(OUT / "summary.json", summary)

    print("\n========== FINAL SUMMARY ==========")

    print(json.dumps(summary, indent=2))

    release_check()

    print("[PASS] All 120 episodes complete")
    print("[PASS] Source checkpoints unchanged")
    print("[PASS] Same global planning interface")
    print("[PASS] No local controller changes")
    print("[PASS] Frozen 2.82 release intact")


if __name__ == "__main__":

    try:
        main()

    finally:
        release_check()
