import ast
import copy
import inspect
import json
import os
from pathlib import Path

import numpy as np

from . import planner as pl
from . import temporal_stochastic_v7 as v7

from .dataset import (
    OUT, scaling, read, sha, verify,
)

from experiments.contactwm_mpc import (
    hrwm_expanded_global_live_v1 as gl,
)

ROOT = Path("experiments/contact_tdmpc")
RESULT = ROOT / "runs/balanced_collection_v8"

h = gl.live.h

SEED = 2026121308
TARGET_SCENES = 80
DRAW_BUDGET = 120
RESERVED_SCENES = 24
MEMORY = 8


def save(path, data):

    path = Path(path)

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with tmp.open("w") as f:

        json.dump(data, f)

    os.replace(tmp, path)


def scene_ids(obj):

    result = set()

    if isinstance(obj, dict):

        for k, v in obj.items():

            if str(k).isdigit():

                i = int(k)

                if 0 <= i < 100000:
                    result.add(i)

            result.update(scene_ids(v))

    elif isinstance(obj, (list, tuple)):

        for x in obj:
            result.update(scene_ids(x))

    elif type(obj) is int:

        if 0 <= obj < 100000:
            result.add(obj)

    return result


def make_protocol():

    d = pl.load_data()

    excluded = set(
        d["seeds"].tolist()
    )

    hashes = dict(
        read(
            v7.RESULT / "protocol.json"
        )["source_hashes"]
    )

    for path in (
        Path(__file__),
        Path(h.__file__),
        Path(h.f.__file__),
        Path(gl.__file__),
        Path(pl.__file__),
        OUT / "replay.npz",
        v7.RESULT / "protocol.json",
        v7.RESULT / "results.json",
    ):

        hashes[str(path)] = sha(path)

    # Exclude IDs appearing in earlier
    # experiment protocols conservatively.

    for root in (
        ROOT,
        Path("experiments/contactwm_mpc"),
    ):

        for path in sorted(
            root.rglob("protocol.json")
        ):

            if RESULT in path.parents:
                continue

            data = read(path)

            excluded.update(
                scene_ids(data)
            )

            hashes[str(path)] = sha(path)

    gp = read(
        gl.SOURCE / "protocol.json"
    )

    dp = read(
        scaling.SOURCE / "protocol.json"
    )

    excluded.update(
        scene_ids(gp)
    )

    excluded.update(
        scene_ids(dp)
    )

    for path in (
        gl.SOURCE / "protocol.json",
        scaling.SOURCE / "protocol.json",
        scaling.SOURCE / "branch_index.json",
    ):

        hashes[str(path)] = sha(path)

    available = np.asarray([
        s for s in range(100000)
        if s not in excluded
    ])

    rng = np.random.default_rng(SEED)

    selected = rng.choice(
        available,
        DRAW_BUDGET + RESERVED_SCENES,
        replace=False,
    ).tolist()

    train = selected[:DRAW_BUDGET]

    reserve = selected[DRAW_BUDGET:]

    assert not set(train) & excluded
    assert not set(reserve) & excluded
    assert not set(train) & set(reserve)

    return dict(
        seed=SEED,
        target_eligible_scenes=TARGET_SCENES,
        draw_budget=DRAW_BUDGET,
        training_draws=train,
        reserved_live_scenes=reserve,
        excluded_count=len(excluded),
        memory=MEMORY,
        source_hashes=hashes,
        branching="all_root_all_child",
        training_only=True,
    )


def memory_record(b):

    keys = (
        "step",
        "observation_step",
        "remaining",
        "xyz",
        "bounds",
        "filter",
        "ages",
        "visible",
        "q",
        "stable",
        "order",
        "cursor",
        "rank",
        "retries",
        "object_retries",
        "phase",
        "done",
    )

    return {
        k: copy.deepcopy(b[k])
        for k in keys
    }


def run_branch(seed, r, s):

    original_capture = h.f.capture_belief
    original_root_ok = h.root_ok

    previous = []

    root_checks = []

    def capture(agent, policy, detached):

        b = original_capture(
            agent, policy, detached
        )

        step = int(b["step"])

        # Strictly earlier observations only.
        # Same-tick reselection cannot introduce
        # future information into the history.

        past = [
            item for item in previous
            if int(item["step"]) < step
        ]

        b["macro_history"] = copy.deepcopy(
            past[-MEMORY:]
        )

        previous[:] = (
            past + [memory_record(b)]
        )[-MEMORY:]

        return b

    def root_ok(b):

        valid = bool(
            original_root_ok(b)
        )

        root_checks.append(valid)

        return valid

    h.f.capture_belief = capture
    h.root_ok = root_ok

    try:

        row = h.run(
            int(seed), int(r), int(s)
        )

    except AssertionError as exc:

        # Original branch recorder requires
        # an eligible root. Only recognize its
        # explicit no-event assertion.
        # Do NOT swallow unrelated failures.

        tb = exc.__traceback__

        while tb.tb_next is not None:
            tb = tb.tb_next

        source, first = inspect.getsourcelines(
            h.run
        )

        tree = ast.parse(
            "".join(source)
        )

        relative_line = (
            tb.tb_lineno - first + 1
        )

        assertion_nodes = [

            node for node in ast.walk(tree)

            if isinstance(node, ast.Assert)
            and node.lineno <= relative_line
                <= node.end_lineno
        ]

        expected_assertion = any(

            any(
                isinstance(child, ast.Name)
                and child.id in (
                    "events",
                    "transitions",
                )
                for child in ast.walk(node.test)
            )

            for node in assertion_nodes
        )

        no_root = (

            r == 0 and s == 0

            and tb.tb_frame.f_code
                is h.run.__code__

            and expected_assertion

            and tb.tb_frame.f_locals.get(
                "events"
            ) == []

            and not any(root_checks)

            and "result" in
                tb.tb_frame.f_locals
        )

        if not no_root:
            raise

        return dict(
            seed=int(seed),
            root_priority=0,
            child_priority=0,
            no_eligible_root=True,
        )

    finally:

        h.f.capture_belief = original_capture
        h.root_ok = original_root_ok

    assert int(row["seed"]) == int(seed)

    if not row["macro_transitions"]:

        assert r == 0 and s == 0
        assert not any(root_checks)

        row["no_eligible_root"] = True

        return row

    row["no_eligible_root"] = False

    for t in row["macro_transitions"]:

        for key in ("initial", "successor"):

            b = t[key]

            if b is None:
                continue

            memory = b["macro_history"]

            assert len(memory) <= MEMORY

            steps = [
                int(m["step"])
                for m in memory
            ]

            assert steps == sorted(set(steps))

            assert all(
                x < int(b["step"])
                for x in steps
            )

    return row


def branch_path(seed, r, s):

    return (
        RESULT / "episodes"
        / f"{seed}_{r}_{s}.json"
    )


def obtain(seed, r, s):

    path = branch_path(seed, r, s)

    if path.exists():

        row = read(path)

        assert int(row["seed"]) == seed

        assert int(
            row["root_priority"]
        ) == r

        assert int(
            row["child_priority"]
        ) == s

        print(
            "[RESUME]", seed, r, s
        )

        return row

    print(
        "[RUN BRANCH]", seed, r, s,
        flush=True,
    )

    row = run_branch(seed, r, s)

    save(path, row)

    if row["no_eligible_root"]:

        print("[NO ROOT]", seed)

    else:

        print(
            "[BRANCH RESULT]",
            seed, r, s,
            "peak",
            row["result"]["max_placed"],
            "final",
            row["result"]["final_count"],
            "transitions",
            len(row["macro_transitions"]),
        )

    return row


def assert_prefix(a, b, depth):

    ea = a["events"][depth]
    eb = b["events"][depth]

    for key in (
        "step",
        "belief",
        "candidates",
        "generated_prefix",
        "physics_frame_prefix",
        "rgb_frame_prefix",
    ):

        assert ea[key] == eb[key], (
            a["seed"],
            depth,
            key,
        )


def candidates(row, depth):

    if len(row["events"]) <= depth:

        return []

    event = row["events"][depth]

    if event["goal"] is None:

        return []

    result = list(
        map(int, event["candidates"])
    )

    assert len(result) == len(set(result))

    return result


def collect_scene(seed):

    nominal = obtain(seed, 0, 0)

    if nominal["no_eligible_root"]:

        return dict(
            seed=seed,
            eligible=False,
            branches=1,
        )

    roots = candidates(nominal, 0)

    assert len(roots) >= 2

    branches = []

    for r in range(len(roots)):

        base = obtain(seed, r, 0)

        assert_prefix(
            nominal, base, 0
        )

        assert int(
            base["events"][0]["goal"]["object"]
        ) == roots[r]

        children = candidates(base, 1)

        for s in range(
            max(1, len(children))
        ):

            row = obtain(seed, r, s)

            assert_prefix(
                nominal, row, 0
            )

            if children:

                assert_prefix(
                    base, row, 1
                )

                assert int(
                    row["events"][1]
                        ["goal"]["object"]
                ) == children[s]

            branches.append(dict(
                root=r,
                child=s,
                file=str(
                    branch_path(seed, r, s)
                ),
                sha256=sha(
                    branch_path(seed, r, s)
                ),
                peak=int(
                    row["result"]["max_placed"]
                ),
                final=int(
                    row["result"]["final_count"]
                ),
                transitions=len(
                    row["macro_transitions"]
                ),
                root_history=len(
                    row["events"][0]
                       ["belief"]["macro_history"]
                ),
            ))

    return dict(
        seed=seed,
        eligible=True,
        roots=len(roots),
        branches=len(branches),
        records=branches,
    )


def smoke_test():

    d = pl.load_data()

    train_seeds = set(
        d["seeds"][d["train_ids"]].tolist()
    )

    index = read(
        scaling.SOURCE / "branch_index.json"
    )

    for entry in index:

        old = read(Path(entry["file"]))

        seed = int(old["seed"])

        r = int(old["root_priority"])
        s = int(old["child_priority"])

        if seed not in train_seeds:
            continue

        if r == 0 or s == 0:
            continue

        assert sha(
            Path(entry["file"])
        ) == entry["sha256"]

        new = run_branch(seed, r, s)

        assert not new["no_eligible_root"]

        assert (
            new["executed_action_sha256"]
            == old["executed_action_sha256"]
        )

        assert (
            new["result"]["max_placed"]
            == old["result"]["max_placed"]
        )

        assert (
            new["result"]["final_count"]
            == old["result"]["final_count"]
        )

        assert (
            json.loads(json.dumps(new["score_trace"]))
            == old["score_trace"]
        )

        print(
            "[PASS SMOKE] Exact archived "
            "action and reward replay",
            seed, r, s,
        )

        return

    raise RuntimeError(
        "No suitable training smoke branch"
    )


def main():

    if not RESULT.exists():

        protocol = make_protocol()

        verify(
            protocol["source_hashes"]
        )

        RESULT.mkdir(parents=True)

        (RESULT / "episodes").mkdir()

        (RESULT / "scenes").mkdir()

        save(
            RESULT / "protocol.json",
            protocol,
        )

    else:

        protocol = read(
            RESULT / "protocol.json"
        )

    hashes = protocol["source_hashes"]

    verify(hashes)

    print(
        "[PROTOCOL]",
        json.dumps({
            k: v
            for k, v in protocol.items()
            if k != "source_hashes"
        }),
    )

    print(
        "\n========== LOAD COMPONENTS =========="
    )

    h.wm.load_components()

    try:

        if not (
            RESULT / "smoke_passed.json"
        ).exists():

            smoke_test()

            save(
                RESULT / "smoke_passed.json",
                {"passed": True},
            )

        results = []

        for seed in protocol["training_draws"]:

            seed = int(seed)

            path = (
                RESULT / "scenes"
                / f"{seed}.json"
            )

            if path.exists():

                row = read(path)

                for rec in row.get(
                    "records", []
                ):

                    assert sha(
                        Path(rec["file"])
                    ) == rec["sha256"]

            else:

                row = collect_scene(seed)

                save(path, row)

            results.append(row)

            eligible = [
                x for x in results
                if x["eligible"]
            ]

            records = [
                b
                for scene in eligible
                for b in scene["records"]
            ]

            print(
                "[PROGRESS]",
                json.dumps(dict(
                    draws=len(results),
                    eligible=len(eligible),
                    target=TARGET_SCENES,
                    eligible_branches=len(records),
                    transition_occurrences=sum(
                        r["transitions"]
                        for r in records
                    ),
                    roots=sum(
                        x["roots"]
                        for x in eligible
                    ),
                )),
                flush=True,
            )

            if len(eligible) >= TARGET_SCENES:

                break

        eligible = [
            x for x in results
            if x["eligible"]
        ]

        records = [
            b
            for x in eligible
            for b in x["records"]
        ]

        index = [
            dict(
                file=r["file"],
                sha256=r["sha256"],
            )
            for r in records
        ]

        save(
            RESULT / "branch_index.json",
            index,
        )

        report = dict(
            complete=(
                len(eligible) >= TARGET_SCENES
            ),
            draws=len(results),
            eligible_scenes=len(eligible),
            no_root_scenes=(
                len(results) - len(eligible)
            ),
            branches=len(records),
            transition_occurrences=sum(
                r["transitions"]
                for r in records
            ),
            root_actions=sum(
                x["roots"] for x in eligible
            ),
            mean_root_history=float(
                np.mean([
                    r["root_history"]
                    for r in records
                ])
            ) if records else 0.,
            reserved_live_scenes=protocol[
                "reserved_live_scenes"
            ],
            scenes=results,
        )

        save(
            RESULT / "results.json",
            report,
        )

        print(
            "\n========== COLLECTION SUMMARY =========="
        )

        print(json.dumps({
            k: v
            for k, v in report.items()
            if k != "scenes"
        }, indent=2))

        assert report["complete"], (
            "Draw budget exhausted before "
            "reaching eligible-scene target"
        )

        print("[PASS] Balanced branching complete")
        print("[PASS] Matched root prefixes")
        print("[PASS] Matched child prefixes")
        print("[PASS] Causal macro histories")
        print("[PASS] Reserved live scenes unused")

    finally:

        verify(hashes)

        print("[PASS] Inherited artifacts unchanged")


if __name__ == "__main__":
    main()
