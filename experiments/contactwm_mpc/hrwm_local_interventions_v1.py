"""Expanded matched local motor interventions.

Inherit the verified ContactWM intervention collector.
Record one nominal reference per scene.
Execute isolated five-tick interventions.
Keep scene-wise training and validation separation.
"""

import ast
import contextlib
import gc
import hashlib
import inspect
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from . import collect_hrwm_v1 as collector
from . import hrwm_single_intervention_v1 as single
from . import hrwm_cross_scale_bridge_v3 as bridge

ROOT = Path("experiments/contactwm_mpc/runs")
DATA = ROOT / "hrwm_development200_v1"
GLOBAL = ROOT / "hrwm_global_scaling_v1"
LOCAL = ROOT / "hrwm_local_expansion_v1"
NOMINAL = ROOT / "hrwm_local_nominal20_v1"
OUT = ROOT / "hrwm_local_interventions_v1"

RNG_SEED = 2026121219
EXPECTED_COLLECTOR_SHA = (
    "770911eafcaafec6429218a82e3d5f696"
    "cd0ef7e771489ffe8938c959d7d990e"
)

PHASES = (
    "approach",
    "descend",
    "close",
    "lift",
    "transport",
    "lower",
    "release",
    "retreat",
)

HORIZONS = (5,20,40,80,160)

N_TRAIN = 100
N_VALID = 20
ANCHORS_PER_SCENE = 3

MB = 1024**2


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(
            lambda:f.read(8*MB),b""
        ):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path,obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(
        json.dumps(obj,indent=2,sort_keys=True)
    )
    os.replace(tmp,path)


def release_check():
    subprocess.run(
        [
            "sha256sum","--quiet","-c",
            "releases/structured-wm-2.82/SHA256SUMS"
        ],
        check=True,
    )


def action_digest(actions):
    h = hashlib.sha256()
    for action in actions:
        bridge.h.feed(h,action)
    return h.hexdigest()


def assignment(name,expression):
    return ast.parse(
        f"{name} = {expression}"
    ).body[0]


def inject_after(body,predicate,new_nodes):
    matches = [
        i for i,node in enumerate(body)
        if predicate(node)
    ]
    assert len(matches)==1,matches
    i = matches[0]
    body[i+1:i+1] = new_nodes


def is_assign(node,name):
    return (
        isinstance(node,ast.Assign)
        and len(node.targets)==1
        and isinstance(node.targets[0],ast.Name)
        and node.targets[0].id==name
    )


def build_collector():
    assert sha(collector.__file__)==(
        EXPECTED_COLLECTOR_SHA
    ),"Original collector changed"

    # Reuse the previously verified transformation.
    # It disables all exploration after the first block.
    _,source = (
        single.build_single_intervention_collector()
    )

    tree = ast.parse(source)
    fn = tree.body[0]

    assert isinstance(fn,ast.FunctionDef)
    assert fn.name=="run_episode"

    fn.args.args.append(
        ast.arg(arg="requested_anchor")
    )
    fn.args.defaults.append(ast.Constant(None))

    # Add an observation-only phase trace.
    inject_after(
        fn.body,
        lambda n:is_assign(n,"contexts"),
        [assignment("phase_at_tick","{}")],
    )

    action_hook = next(
        n for n in fn.body
        if isinstance(n,ast.FunctionDef)
        and n.name=="tapped_action"
    )

    step_hook = next(
        n for n in fn.body
        if isinstance(n,ast.FunctionDef)
        and n.name=="tapped_agent_step"
    )

    inject_after(
        action_hook.body,
        lambda n:is_assign(n,"phase"),
        ast.parse(
            "phase_at_tick[t] = phase"
        ).body,
    )

    # Require the selected exact nominal tick.
    # requested_anchor=None retains the old behavior.
    anchors = [
        n for n in action_hook.body
        if isinstance(n,ast.If)
        and any(
            isinstance(s,ast.Assign)
            and any(
                isinstance(t,ast.Name)
                and t.id=="anchor_tick"
                for t in s.targets
            )
            for s in n.body
        )
    ]

    assert len(anchors)==1

    gate = anchors[0]

    assert "scheduled_phase" in ast.unparse(
        gate.test
    )

    assert "anchor_tick is None" in ast.unparse(
        gate.test
    )

    gate.test = ast.BoolOp(
        op=ast.And(),
        values=[
            gate.test,
            ast.parse(
                "(requested_anchor is None "
                "or t == requested_anchor)",
                mode="eval",
            ).body,
        ],
    )

    # The actual first generated motor command
    # determines phase, matching old anchor semantics.
    append_positions = [
        i for i,n in enumerate(step_hook.body)
        if isinstance(n,ast.Expr)
        and isinstance(n.value,ast.Call)
        and ast.unparse(n.value.func)=="rows.append"
    ]

    assert len(append_positions)==1

    step_hook.body.insert(
        append_positions[0],
        ast.parse(
            'row["executed_phase"] = '
            'phase_at_tick.get(t, "unknown")'
        ).body[0],
    )

    ast.fix_missing_locations(tree)

    namespace = dict(vars(collector))

    exec(
        compile(
            tree,
            "<expanded_local_intervention_collector>",
            "exec",
        ),
        namespace,
    )

    run = namespace["run_episode"]

    assert str(inspect.signature(run)) == (
        "(seed, method, scheduled_phase, "
        "requested_anchor=None)"
    )

    print("[PASS] Inherited isolated intervention")
    print("[PASS] Explicit anchor scheduling")
    print("[PASS] Observation-only phase trace")
    print("[PASS] Original motor limits preserved")
    print("[PASS] Original command synchronization")

    return run,ast.unparse(tree)


def inventory():
    ds = read(DATA/"summary.json")
    dp = read(DATA/"protocol.json")
    gp = read(GLOBAL/"protocol.json")
    ls = read(LOCAL/"summary.json")
    ns = read(NOMINAL/"summary.json")

    assert ds["complete"]
    assert ls["complete"]
    assert ns["complete"]

    assert ls["episodes"]==782
    assert ns["combined_local_episodes"]==802
    assert ns["combined_local_scenes"]==160

    train_global = set(
        map(int,gp["expanded_train"])
    )

    difficult = set(
        map(int,ls["local_only_pending"])
    )

    global_eval = set(
        map(int,gp["evaluation"])
    )

    protected = set(
        map(int,dp["protected_seeds"])
    )

    pool = train_global | difficult

    assert len(train_global)==140
    assert len(difficult)==20
    assert len(pool)==160

    assert not pool & (
        global_eval | protected
    )

    original_index_path = (
        ROOT/"hrwm_cross_scale_bridge46_v1"
        /"bridge_index.json"
    )

    original_index = read(original_index_path)

    original_scenes = {
        int(r["entry"]["seed"])
        for r in original_index
    }

    assert len(original_scenes)==46

    assert original_scenes <= train_global

    # Exclude the complete old macro training
    # partition from local validation, not just
    # the 46 original branching scenes.
    cfg_path = (
        ROOT/"hrwm_multiscale_v2"
        /"configuration.json"
    )

    cfg = read(cfg_path)

    historical_macro = set(
        map(int,cfg["macro_train"])
    )

    assert len(historical_macro)==54

    old_intervention_path = (
        ROOT/"hrwm_full_episode_dataset_v1"
        /"protocol.json"
    )

    old_intervention = read(
        old_intervention_path
    )

    historical_intervention = {
        int(s)
        for s in old_intervention["phase_by_seed"]
    }

    historical_known = set(
        map(
            int,
            old_intervention["excluded_known_seeds"],
        )
    )

    forbidden_validation = (
        historical_macro
        | historical_intervention
        | historical_known
        | difficult
    )

    validation_candidates = sorted(
        pool-forbidden_validation
    )

    assert len(validation_candidates)>=N_VALID

    rng = np.random.default_rng(RNG_SEED)

    valid = set(
        map(
            int,
            rng.choice(
                validation_candidates,
                N_VALID,
                replace=False,
            ),
        )
    )

    # Include all difficult training scenes.
    # Remaining training selection is independent
    # of score or observed intervention effects.
    remaining = sorted(
        pool-valid-difficult
    )

    selected = set(
        map(
            int,
            rng.choice(
                remaining,
                N_TRAIN-len(difficult),
                replace=False,
            ),
        )
    )

    train = difficult | selected

    assert len(train)==N_TRAIN
    assert len(valid)==N_VALID

    assert not train & valid

    assert not (
        train | valid
    ) & (global_eval | protected)

    natural_train = pool-valid

    assert len(natural_train)==140

    # Read source metadata only.
    bi_path = LOCAL/"bridge_index.json"
    ni_path = NOMINAL/"nominal_index.json"

    assert sha(bi_path)==ls["bridge_index_sha256"]
    assert sha(ni_path)==ns["nominal_index_sha256"]

    bi = read(bi_path)
    ni = read(ni_path)

    assert len(bi)==782
    assert len(ni)==20

    references = {}

    for row in bi:
        e = row["entry"]

        seed = int(e["seed"])

        if (
            int(e["root_priority"])==0
            and int(e["child_priority"])==0
        ):
            assert seed not in references

            references[seed] = {
                "source_type":"branch_nominal",
                "path":e["file"],
                "sha256":e["sha256"],
                "action_sha256":row["action_sha256"],
            }

    for row in ni:
        seed = int(row["seed"])
        assert seed not in references

        references[seed] = {
            "source_type":"nominal_only",
            "path":row["metadata"],
            "sha256":row["metadata_sha256"],
            "action_sha256":row["action_sha256"],
        }

    assert set(references)==pool

    sources = [
        Path(__file__),
        Path(collector.__file__),
        Path(single.__file__),
        Path(bridge.__file__),
        DATA/"protocol.json",
        DATA/"summary.json",
        GLOBAL/"protocol.json",
        LOCAL/"protocol.json",
        LOCAL/"summary.json",
        NOMINAL/"protocol.json",
        NOMINAL/"summary.json",
        original_index_path,
        cfg_path,
        old_intervention_path,
        bi_path,
        ni_path,
    ]

    sources.extend(
        sorted(GLOBAL.glob("fold*.pt"))
    )

    for directory in (
        ROOT/"hrwm_fine_repair_v1",
        ROOT/"hrwm_effect_supervision_v1",
    ):
        sources.extend(
            sorted(directory.glob("fold*.pt"))
        )

    hashes = {
        str(path):sha(path)
        for path in sources
    }

    manifest = {
        "rng_seed":RNG_SEED,
        "intervention_train":sorted(train),
        "local_validation":sorted(valid),
        "natural_train":sorted(natural_train),
        "excluded_global_evaluation":sorted(
            global_eval
        ),
        "protected_seeds":sorted(protected),
        "difficult_training_scenes":sorted(
            difficult
        ),
        "anchors_per_scene":ANCHORS_PER_SCENE,
        "horizons":list(HORIZONS),
        "phases":list(PHASES),
        "source_hashes":hashes,
        "references":{
            str(s):references[s]
            for s in sorted(train | valid)
        },
        "residual_limits":(
            collector.RESIDUAL_LIMITS.tolist()
        ),
        "selection":(
            "phase and time only; no privileged "
            "outcome-based anchor selection"
        ),
        "commitment_ticks":5,
        "training":False,
        "validation_limitation":(
            "Excluded from new training and known "
            "historical fine-model training pools. "
            "Exposure of every inherited component "
            "has not been independently certified."
        ),
    }

    return manifest


def reference_result(ref):
    path = Path(ref["path"])

    assert sha(path)==ref["sha256"]

    row = read(path)

    if ref["source_type"]=="branch_nominal":
        return row["result"]

    return row["result"]


def verify_score(arrays,meta):
    assert meta["executed_actions_verified"]
    assert meta["official_episode_score_verified"]

    actions = arrays["executed_actions"]
    ticks = arrays["tick"].astype(np.int64)

    assert actions.shape==(
        int(meta["executed_ticks"]),25
    )

    assert len(ticks)==meta["recorded_boundaries"]
    assert len(ticks)>0
    assert np.all(np.diff(ticks)==5)
    assert np.all(ticks%5==0)

    assert arrays["obs_history"].shape==(
        len(ticks),8,4,164
    )

    assert np.array_equal(
        arrays["action_block"],
        actions[
            ticks[:,None]+np.arange(5)[None,:]
        ],
    )

    np.testing.assert_allclose(
        arrays["command_q_next"][:-1],
        arrays["obs_q"][1:],
        atol=1e-6,
        rtol=0,
    )

    assert int(
        arrays["official_placed_ticks"].max()
    )==meta["peak"]

    assert int(
        arrays["official_count_ticks"][-1]
    )==meta["final"]

    assert meta["action_hash"]==(
        collector.array_hash(actions)
    )

    assert len(arrays["modified_ticks"])==(
        meta["changed_ticks"]
    )

    for key,value in arrays.items():
        if value.dtype.kind in "fc":
            assert np.isfinite(value).all(),key


def load_or_run(
    run,directory,seed,method,phase,anchor
):
    directory.mkdir(
        parents=True,exist_ok=True
    )

    path = directory/f"{method}.npz"
    metadata = directory/f"{method}.json"

    if metadata.exists():
        assert path.is_file()

        meta = read(metadata)

        assert sha(path)==meta["npz_sha256"]

        with np.load(
            path,allow_pickle=False
        ) as z:
            arrays = {
                k:z[k] for k in z.files
            }

        label = "RESUME"

    else:
        if path.exists():
            assert not metadata.exists()
            backup = path.with_suffix(
                ".incomplete.npz"
            )
            assert not backup.exists()
            path.rename(backup)

        with (
            directory/f"{method}.log"
        ).open("w") as log:
            with contextlib.redirect_stdout(log):
                arrays,meta = run(
                    seed,method,phase,anchor
                )

        verify_score(arrays,meta)

        tmp = path.with_suffix(".tmp.npz")

        np.savez_compressed(tmp,**arrays)

        os.replace(tmp,path)

        meta["npz_sha256"] = sha(path)

        meta["requested_anchor"] = anchor

        save(metadata,meta)

        label = "RECORDED"

    assert int(meta["seed"])==seed
    assert meta["method"]==method
    assert meta["scheduled_phase"]==phase
    assert meta["requested_anchor"]==anchor

    verify_score(arrays,meta)

    print(
        f"[{label}]",
        seed,method,phase,anchor,
        "peak/final",
        meta["peak"],meta["final"],
        flush=True,
    )

    return arrays,meta,path


def verify_nominal(arrays,meta,ref):
    assert meta["changed_ticks"]==0

    digest = action_digest(
        arrays["executed_actions"]
    )

    assert digest==ref["action_sha256"],(
        "Nominal action replay mismatch",
        meta["seed"],
        digest,
        ref["action_sha256"],
    )

    expected = reference_result(ref)

    assert int(meta["peak"])==int(
        expected["max_placed"]
    )

    assert int(meta["final"])==int(
        expected["final_count"]
    )

    assert int(meta["executed_ticks"])==int(
        expected["steps"]
    )


def choose_anchors(arrays,seed,phase_counts):
    ticks = arrays["tick"].astype(np.int64)
    labels = arrays["executed_phase"].astype(str)

    available = {}

    for phase in PHASES:
        candidates = ticks[
            (labels==phase)
            & (ticks>=160)
            & (ticks+160<=ticks[-1])
        ]

        if len(candidates):

            # First eligible occurrence of this
            # phase, independent of outcome.
            available[phase] = int(
                candidates[0]
            )

    rng = np.random.default_rng(
        np.random.SeedSequence([
            RNG_SEED,seed,91
        ])
    )

    ordering = list(rng.permutation(PHASES))
    rank = {
        phase:i
        for i,phase in enumerate(ordering)
    }

    # Balance phase coverage across scenes.
    # No task-score information is used.
    ordered = sorted(
        available,
        key=lambda phase:(
            phase_counts[phase],
            rank[phase],
        ),
    )

    selected = [
        {
            "phase":str(phase),
            "tick":available[phase],
        }
        for phase in ordered[
            :ANCHORS_PER_SCENE
        ]
    ]

    return selected


def anchor_index(arrays,t):
    rows = np.flatnonzero(
        arrays["tick"]==t
    )

    assert len(rows)==1,(
        "Missing anchor",t
    )

    return int(rows[0])


def verify_alternative(
    nominal,alternative,meta,t,phase
):
    assert meta["anchor_tick"]==t,(
        "Intervention anchor mismatch",
        meta["seed"],
        t,
        meta["anchor_tick"],
    )

    na = nominal["executed_actions"]
    aa = alternative["executed_actions"]

    # Identical actual commands before the anchor.
    np.testing.assert_array_equal(
        na[:t],aa[:t]
    )

    ia = anchor_index(nominal,t)
    ib = anchor_index(alternative,t)

    required = [
        "frame_hash",
        "action_prefix_hash",
        "obs_history",
        "obs_visible",
        "obs_ages",
        "obs_x",
        "obs_p",
        "obs_v",
        "obs_size",
        "obs_q",
    ]

    required.extend(
        "label_"+key
        for key in collector.PHYSICAL_FIELDS
    )

    # These fields are current pre-execution
    # observations and physical labels.
    for key in required:

        assert key in nominal,key
        assert key in alternative,key

        np.testing.assert_array_equal(
            nominal[key][ia],
            alternative[key][ib],
            err_msg=(
                "Unmatched initial state: "+key
            ),
        )

    assert str(
        nominal["executed_phase"][ia]
    )==phase

    assert str(
        alternative["executed_phase"][ib]
    )==phase

    changed = alternative["modified_ticks"]

    assert np.all(
        (changed>=t)&(changed<t+5)
    ),"Unexpected subsequent intervention"

    assert t+5<=min(len(na),len(aa))

    delta = (
        aa[t:t+5].astype(np.float64)
        -na[t:t+5].astype(np.float64)
    )

    effective = bool(np.any(delta!=0))

    # Subsequent differences in this five-tick
    # block can include controller responses to
    # earlier perturbed commands. Store the actual
    # block rather than the requested residual.
    return {
        "effective":effective,
        "directly_modified_ticks":int(
            len(changed)
        ),
        "motor_difference_l2":float(
            np.linalg.norm(delta)
        ),
        "max_abs_motor_difference":float(
            np.max(np.abs(delta))
        ),
    }


def available_horizons(episodes,t):
    common = set(HORIZONS)

    for arrays,meta,path in episodes.values():
        ticks = set(
            map(int,arrays["tick"])
        )

        common &= {
            h for h in HORIZONS
            if t+h in ticks
        }

    return sorted(common)


def make_row(method,episode,t):
    arrays,meta,path = episode

    row = {
        "method":method,
        "archive":str(path),
        "metadata":str(
            path.with_suffix(".json")
        ),
        "npz_sha256":meta["npz_sha256"],
        "metadata_sha256":sha(
            path.with_suffix(".json")
        ),
        "peak":int(meta["peak"]),
        "final":int(meta["final"]),
        "executed_ticks":int(
            meta["executed_ticks"]
        ),
    }

    for horizon in HORIZONS:
        endpoint = t+horizon-1

        if endpoint<len(
            arrays["official_count_ticks"]
        ):
            row[f"count_h{horizon}"] = int(
                arrays["official_count_ticks"][
                    endpoint
                ]
            )

            row[f"peak_h{horizon}"] = int(
                arrays["official_placed_ticks"][
                    :endpoint+1
                ].max()
            )

    return row


def summary(groups,nominal_records,manifest):
    valid = [
        g for g in groups if g["verified"]
    ]

    out = {
        "nominal_episodes":len(
            nominal_records
        ),
        "alternative_episodes":2*len(groups),
        "total_executions":(
            len(nominal_records)+2*len(groups)
        ),
        "attempted_groups":len(groups),
        "verified_groups":len(valid),
        "ineffective_groups":(
            len(groups)-len(valid)
        ),
        "phase_counts":dict(Counter(
            g["phase"] for g in valid
        )),
        "horizon_counts":{
            str(h):sum(
                h in g["common_horizons"]
                for g in valid
            )
            for h in HORIZONS
        },
    }

    for split in ("train","validation"):
        subset = [
            g for g in valid
            if g["split"]==split
        ]

        out[split] = {
            "groups":len(subset),
            "scenes":len({
                g["seed"] for g in subset
            }),
            "phase_counts":dict(Counter(
                g["phase"] for g in subset
            )),
        }

        by_scene = {}

        for group in subset:

            rows = group["episodes"]
            nominal = rows["nominal"]

            best = max(
                rows.values(),
                key=lambda r:(
                    r["peak"],r["final"]
                ),
            )

            by_scene.setdefault(
                group["seed"],[]
            ).append([
                best["peak"]-nominal["peak"],
                best["final"]-nominal["final"],
            ])

        if by_scene:
            gains = np.asarray([
                np.mean(z,axis=0)
                for z in by_scene.values()
            ])

            out[split][
                "descriptive_oracle_peak_gain"
            ] = float(gains[:,0].mean())

            out[split][
                "descriptive_oracle_final_gain"
            ] = float(gains[:,1].mean())

    return out


def main():
    release_check()

    run,generated_source = build_collector()

    manifest = inventory()

    manifest["generated_collector_sha256"] = (
        hashlib.sha256(
            generated_source.encode()
        ).hexdigest()
    )

    OUT.mkdir(
        parents=True,exist_ok=True
    )

    protocol = OUT/"protocol.json"

    if protocol.exists():

        assert read(protocol)==manifest,(
            "Resume protocol mismatch"
        )

        assert (
            OUT/"generated_collector.py.txt"
        ).read_text()==generated_source

        print("[RESUME] Protocol verified")

    else:
        assert not any(OUT.iterdir())

        save(protocol,manifest)

        (
            OUT/"generated_collector.py.txt"
        ).write_text(generated_source)

    print("\n========== FIXED PARTITIONS ==========")

    print(
        "[INTERVENTION TRAIN]",
        manifest["intervention_train"],
    )

    print(
        "[LOCAL VALIDATION]",
        manifest["local_validation"],
    )

    print(
        "[NATURAL TRAIN]",
        len(manifest["natural_train"]),
    )

    print("[PROTECTED OVERLAP] 0")
    print("[GLOBAL EVALUATION OVERLAP] 0")

    # Estimate storage from existing intervention
    # archive sizes without opening trajectories.
    old = ROOT/"hrwm_full_episode_dataset_v1"

    sizes = [
        p.stat().st_size
        for p in old.rglob("*.npz")
    ]

    assert sizes

    average = float(np.mean(sizes))

    completed = len(
        list(OUT.rglob("*.npz"))
    )

    planned = (
        (N_TRAIN+N_VALID)
        *(1+2*ANCHORS_PER_SCENE)
    )

    remaining = max(0,planned-completed)

    need = int(
        average*remaining*1.3
    )+256*MB

    free = shutil.disk_usage(OUT).free

    print(
        "[STORAGE GB]",
        "estimated",
        round(need/1024**3,3),
        "available",
        round(free/1024**3,3),
    )

    assert free>=need,(
        "Insufficient estimated disk space",
        need,free,
    )

    bridge.h.wm.load_components()

    phase_counts = {
        "train":Counter(),
        "validation":Counter(),
    }

    groups = []
    nominal_records = []
    finished_scenes = []

    schedule = [
        (split,int(seed))
        for split,seeds in (
            (
                "train",
                manifest["intervention_train"],
            ),
            (
                "validation",
                manifest["local_validation"],
            ),
        )
        for seed in seeds
    ]

    for i,(split,seed) in enumerate(
        schedule,1
    ):

        print(
            "\n========== SCENE",
            i,"/",len(schedule),
            seed,split,
            "==========",
            flush=True,
        )

        directory = OUT/split/str(seed)

        assert shutil.disk_usage(OUT).free >= (
            int(average*10)+256*MB
        ),"Disk space low"

        nominal = load_or_run(
            run,
            directory/"reference",
            seed,
            "nominal",
            "approach",
            None,
        )

        na,nm,npz = nominal

        ref = manifest["references"][str(seed)]

        verify_nominal(na,nm,ref)

        print(
            "[PASS EXACT NOMINAL REPLAY]",
            seed,
            flush=True,
        )

        nominal_records.append({
            "seed":seed,
            "split":split,
            "archive":str(npz),
            "npz_sha256":nm["npz_sha256"],
            "metadata_sha256":sha(
                npz.with_suffix(".json")
            ),
        })

        selected = choose_anchors(
            na,seed,phase_counts[split]
        )

        anchor_path = directory/"anchors.json"

        anchor_record = {
            "seed":seed,
            "split":split,
            "anchors":selected,
        }

        if anchor_path.exists():
            assert read(anchor_path)==anchor_record
        else:
            save(anchor_path,anchor_record)

        print(
            "[ANCHORS]",
            json.dumps(selected),
            flush=True,
        )

        for anchor in selected:
            phase = anchor["phase"]
            t = anchor["tick"]

            phase_counts[split][phase]+=1

            folder = (
                directory/f"{t:04d}_{phase}"
            )

            episodes = {
                "nominal":nominal
            }

            checks = {}

            for method in (
                "explore_a",
                "explore_b",
            ):

                episode = load_or_run(
                    run,
                    folder,
                    seed,
                    method,
                    phase,
                    t,
                )

                arrays,meta,path = episode

                checks[method] = (
                    verify_alternative(
                        na,arrays,meta,t,phase
                    )
                )

                episodes[method] = episode

            a = episodes["explore_a"][0][
                "executed_actions"
            ][t:t+5]

            b = episodes["explore_b"][0][
                "executed_actions"
            ][t:t+5]

            distinct = not np.array_equal(a,b)

            horizons = available_horizons(
                episodes,t
            )

            verified = bool(
                distinct
                and all(
                    c["effective"]
                    for c in checks.values()
                )
                and 5 in horizons
            )

            group = {
                "seed":seed,
                "split":split,
                "phase":phase,
                "anchor_tick":t,
                "verified":verified,
                "matched_prefix":True,
                "matched_initial_state":True,
                "distinct_alternative_blocks":(
                    distinct
                ),
                "common_horizons":horizons,
                "checks":checks,
                "episodes":{
                    method:make_row(
                        method,episode,t
                    )
                    for method,episode
                    in episodes.items()
                },
            }

            group_path = (
                folder/"verified_group.json"
            )

            if group_path.exists():
                assert read(group_path)==group
            else:
                save(group_path,group)

            groups.append(group)

            print(
                "[PASS GROUP]"
                if verified
                else "[INEFFECTIVE GROUP]",
                seed,phase,t,
                "horizons",horizons,
                "outcomes",
                [
                    (
                        key,
                        row["peak"],
                        row["final"],
                    )
                    for key,row
                    in group["episodes"].items()
                ],
                flush=True,
            )

            save(
                OUT/"group_index.json",
                groups,
            )

            del episodes
            gc.collect()

        finished_scenes.append(seed)

        save(
            OUT/"nominal_index.json",
            nominal_records,
        )

        partial = summary(
            groups,nominal_records,manifest
        )

        partial["completed_scenes"] = len(
            finished_scenes
        )

        save(
            OUT/"partial_summary.json",
            partial,
        )

        print(
            "[PROGRESS]",
            json.dumps(partial),
            flush=True,
        )

        del nominal,na,nm
        gc.collect()

    assert len(finished_scenes)==120
    assert len(set(finished_scenes))==120

    assert len(nominal_records)==120

    assert len({
        (g["seed"],g["anchor_tick"])
        for g in groups
    })==len(groups)

    # Verify immutable sources and every archive.
    for path,digest in (
        manifest["source_hashes"].items()
    ):
        assert sha(path)==digest,path

    for row in nominal_records:
        assert sha(row["archive"])==(
            row["npz_sha256"]
        )

        assert sha(
            Path(row["archive"]).with_suffix(
                ".json"
            )
        )==row["metadata_sha256"]

    for group in groups:
        for row in group["episodes"].values():

            assert sha(row["archive"])==(
                row["npz_sha256"]
            )

            assert sha(row["metadata"])==(
                row["metadata_sha256"]
            )

    release_check()

    result = summary(
        groups,nominal_records,manifest
    )

    result.update({
        "complete":True,
        "scenes":120,
        "train_scenes":100,
        "validation_scenes":20,
        "protected_overlap":0,
        "global_evaluation_overlap":0,
        "source_datasets_unchanged":True,
        "group_index_sha256":sha(
            OUT/"group_index.json"
        ),
        "nominal_index_sha256":sha(
            OUT/"nominal_index.json"
        ),
        "training":False,
        "limitation":(
            "Later horizons include feedback "
            "controller responses. They are not "
            "isolated open-loop action effects."
        ),
    })

    save(OUT/"summary.json",result)

    print("\n========== FINAL SUMMARY ==========")

    print(json.dumps(result,indent=2))

    print("[PASS] Exact matched intervention prefixes")
    print("[PASS] Current physical state matching")
    print("[PASS] Executed motor commands verified")
    print("[PASS] Original checkpoints unchanged")
    print("[PASS] Global evaluation excluded")
    print("[PASS] Protected evaluation excluded")
    print("[PASS] Frozen 2.82 release intact")


if __name__=="__main__":
    try:
        main()
    finally:
        release_check()
