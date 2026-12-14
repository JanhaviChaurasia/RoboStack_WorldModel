"""
Consolidated nominal failure audit.

Retrospective physical diagnosis only.
No training, simulator execution, model inference,
or controller changes.

Never assume an unordered visual object slot is
identical to a simulator object identity.
"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import hrwm_branch_compositional_v1 as v


ROOT = Path("experiments/contactwm_mpc/runs")
OUT = ROOT / "hrwm_nominal_failure_audit_v1"


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024*1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def save(path,obj):

    with path.open("x") as f:

        json.dump(
            obj,f,
            indent=2,
            allow_nan=False
        )


def longest_chain(graph,table,ground):

    """
    Length of longest directed support chain
    rooted on the table.

    This is an instantaneous physical proxy,
    not the official stable-height scorer.
    """

    graph = np.asarray(graph,dtype=bool)
    table = np.asarray(table,dtype=bool)
    ground = np.asarray(ground,dtype=bool)

    def visit(i,seen):

        children = [
            j for j in range(4)
            if graph[i,j]
            and j not in seen
            and not ground[j]
        ]

        return 1+max(
            (
                visit(j,seen|{j})
                for j in children
            ),
            default=0
        )

    return max(
        (
            visit(i,{i})
            for i in range(4)
            if table[i] and not ground[i]
        ),
        default=0
    )


def runs(mask):

    mask = np.asarray(mask,dtype=bool)

    padded = np.r_[False,mask,False]

    change = np.diff(
        padded.astype(np.int8)
    )

    return list(zip(
        np.flatnonzero(change==1).tolist(),
        np.flatnonzero(change==-1).tolist()
    ))


def sustained(mask,n=3):

    return [
        (a,b)
        for a,b in runs(mask)
        if b-a>=n
    ]


def boundary_audit(records,tree):

    row = tree[0,0]

    ids = list(dict.fromkeys(
        int(i) for i in row["ids"]
    ))

    timeline = []

    for i in ids:

        r = records[i]

        x = np.asarray(r["x"])
        g = np.asarray(r["g"])

        valid = bool(
            float(r["valid"])>.5
        )

        start_belief_count = int(
            (x[:,12]>=.5).sum()
        )

        physical_count = int(r["count"])

        event = dict(
            edge_id=i,
            target_visual_slot=int(r["a"]),
            estimated_start_count=start_belief_count,
            estimated_start_members=np.flatnonzero(
                x[:,12]>=.5
            ).tolist(),
            estimated_start_held_probability=(
                x[:,7].tolist()
            ),
            estimated_start_visibility=(
                x[:,13].tolist()
            ),
            start_remaining_ticks=float(
                g[25]*v.H
            ),
            duration_ticks=float(
                r["duration"]*v.H
            ),
            physical_endpoint_count=physical_count,
            local_peak=int(r["peak"]),
            valid_successor=valid
        )

        if valid:

            y = np.asarray(r["y"])
            z = np.asarray(r["z"])

            estimated = int(
                (y[:,12]>=.5).sum()
            )

            event.update(
                estimated_endpoint_count=estimated,
                endpoint_count_error=(
                    estimated-physical_count
                ),
                estimated_endpoint_members=(
                    np.flatnonzero(
                        y[:,12]>=.5
                    ).tolist()
                ),
                invisible_objects=int(
                    (y[:,13]<.5).sum()
                ),
                endpoint_remaining_ticks=float(
                    z[25]*v.H
                ),
                estimated_target_retry_level=float(
                    y[int(r["a"]),15]
                )
            )

        timeline.append(event)

    # Only compare consecutive boundaries if
    # the underlying states match exactly.
    for previous,current in zip(
        timeline[:-1],timeline[1:]
    ):

        a = records[previous["edge_id"]]
        b = records[current["edge_id"]]

        aligned = (
            previous["valid_successor"]
            and np.array_equal(a["y"],b["x"])
            and np.array_equal(a["z"],b["g"])
        )

        current["previous_boundary_matched"] = bool(
            aligned
        )

        if aligned:

            before = int(a["count"])
            after = int(b["count"])

            current.update(
                physical_start_count=before,
                physical_count_change=after-before,
                physical_regression=after<before,
                no_net_progress=after==before
            )

    return timeline


def locate_nominal_archives(seeds):

    """
    Locate candidate archives by path metadata.

    Only inspect NPZ contents when the path
    explicitly identifies an allowed scene and
    a nominal/reference episode.

    Ambiguous files are not opened.
    """

    result = {
        seed:[] for seed in seeds
    }

    ambiguous = {
        seed:[] for seed in seeds
    }

    search_roots = [
        p for p in ROOT.iterdir()
        if p.is_dir()
        and (
            "bridge" in p.name.lower()
            or "full_episode_dataset" in p.name.lower()
            or "branch_expanded" in p.name.lower()
        )
    ]

    scene_pattern = re.compile(
        r"(?<!\d)(\d{1,5})(?!\d)"
    )

    for directory in sorted(search_roots):

        for p in sorted(directory.rglob("*.npz")):

            relative = str(
                p.relative_to(directory)
            )

            tokens = {
                int(t)
                for t in scene_pattern.findall(
                    relative
                )
            }

            matches = tokens & seeds

            if len(matches)!=1:
                continue

            seed = next(iter(matches))

            # Require the seed to be a complete
            # directory name or a clearly named
            # filename component.
            explicit_seed = (
                str(seed) in p.parts
                or re.search(
                    rf"(?<!\d){seed}(?!\d)",
                    p.name
                ) is not None
            )

            if not explicit_seed:
                continue

            names = {
                token.lower()
                for part in p.relative_to(
                    directory
                ).parts
                for token in re.split(
                    r"[^a-zA-Z0-9]+",part
                )
            }

            explicitly_nominal = (
                "nominal" in names
                or "reference" in names
            )

            explicitly_alternative = bool(
                names & {
                    "explore",
                    "intervention",
                    "perturbation",
                    "counterfactual"
                }
            )

            if (
                explicitly_nominal
                and not explicitly_alternative
            ):

                result[seed].append(str(p))

            else:

                ambiguous[seed].append(str(p))

    return result,ambiguous


def physical_trace(path):

    """
    Read existing physical data only.

    Do not infer target identity from visual
    slots. Physical identities are used only
    within the physical trajectory itself.
    """

    with np.load(
        path,allow_pickle=False
    ) as data:

        keys = set(data.files)

        required = {
            "physical_tick",
            "object_pose",
            "object_support",
            "object_table_support",
            "object_hand_contacts",
            "object_ground_contacts"
        }

        if not required<=keys:

            return dict(
                usable=False,
                reason="Missing physical trace fields",
                available_fields=sorted(keys),
                missing_fields=sorted(
                    required-keys
                )
            )

        tick = np.asarray(
            data["physical_tick"]
        ).reshape(-1)

        pose = np.asarray(
            data["object_pose"]
        )

        graph = np.asarray(
            data["object_support"],
            dtype=bool
        )

        table = np.asarray(
            data["object_table_support"],
            dtype=bool
        )

        hand = np.asarray(
            data["object_hand_contacts"]
        )>0

        ground = np.asarray(
            data["object_ground_contacts"]
        )>0

        n = len(tick)

        if not (
            n>0
            and pose.shape==(n,4,7)
            and graph.shape==(n,4,4)
            and table.shape==(n,4)
            and hand.shape==(n,4)
            and ground.shape==(n,4)
            and np.isfinite(pose).all()
            and np.all(np.diff(tick)>0)
        ):

            return dict(
                usable=False,
                reason="Unexpected physical trace alignment",
                shapes=dict(
                    tick=list(tick.shape),
                    pose=list(pose.shape),
                    graph=list(graph.shape),
                    table=list(table.shape),
                    hand=list(hand.shape),
                    ground=list(ground.shape)
                )
            )

        supported = (
            table
            |graph.any(axis=1)
        )

        held = (
            hand
            &~ground
            &~supported
        )

        chain = np.asarray([
            longest_chain(
                graph[i],
                table[i],
                ground[i]
            )
            for i in range(n)
        ])

        events = []

        def add(kind,k,**extra):

            events.append(dict(
                kind=kind,
                tick=int(tick[k]),
                **extra
            ))

        for obj in range(4):

            # Require three consecutive samples
            # to reduce isolated contact noise.
            intervals = sustained(
                held[:,obj],
                n=3
            )

            for a,b in intervals:

                add(
                    "sustained_grasp_acquired",
                    a,
                    physical_object=obj,
                    duration_ticks=int(
                        tick[b-1]-tick[a]
                    ),
                    initial_z_mm=float(
                        pose[a,obj,2]*1000
                    ),
                    max_z_mm=float(
                        pose[a:b,obj,2].max()*1000
                    )
                )

                if b>=n:
                    continue

                # Observe the next three physical
                # samples after loss of held mode.
                stop = min(n,b+3)

                next_support = bool(
                    supported[b:stop,obj].any()
                )

                next_ground = bool(
                    ground[b:stop,obj].any()
                )

                if next_ground:

                    kind = "held_to_ground"

                elif next_support:

                    kind = "held_to_support"

                else:

                    kind = (
                        "held_lost_without_immediate_support"
                    )

                add(
                    kind,b,
                    physical_object=obj,
                    previous_held_samples=b-a
                )

        # Track sustained support-chain changes.
        #
        # Three samples are used only as a noise
        # filter, not as official stability proof.
        if n>=3:

            filtered = chain.copy()

            for k in range(1,n-1):

                filtered[k] = int(
                    np.median(chain[k-1:k+2])
                )

            for k in range(1,n):

                if filtered[k]==filtered[k-1]:
                    continue

                if (
                    k+2>=n
                    or not np.all(
                        filtered[k:k+3]
                        ==filtered[k]
                    )
                ):
                    continue

                before = int(filtered[k-1])
                after = int(filtered[k])

                add(
                    "support_chain_gain"
                    if after>before
                    else "support_chain_loss",
                    k,
                    before=before,
                    after=after
                )

        events.sort(
            key=lambda r:r["tick"]
        )

        report = dict(
            usable=True,
            samples=n,
            start_tick=int(tick[0]),
            end_tick=int(tick[-1]),
            median_sampling_interval=float(
                np.median(np.diff(tick))
            ) if n>1 else None,
            initial_chain=int(chain[0]),
            peak_chain=int(chain.max()),
            final_chain=int(chain[-1]),
            event_counts=dict(
                Counter(
                    r["kind"] for r in events
                )
            ),
            events=events
        )

        if "score_trace" in keys:

            score = np.asarray(
                data["score_trace"]
            )

            report["score_trace_shape"] = (
                list(score.shape)
            )

            # Preserve the original trace shape;
            # don't assume its column semantics.
            if (
                score.ndim==2
                and len(score)>0
                and np.issubdtype(
                    score.dtype,
                    np.number
                )
                and np.isfinite(score).all()
            ):

                report["score_trace_first"] = (
                    score[0].tolist()
                )

                report["score_trace_last"] = (
                    score[-1].tolist()
                )

        return report


def main():

    assert not OUT.exists()

    records,trees,seq,pairs,seeds = v.load()

    seeds = set(map(int,seeds))

    assert len(seeds)==46
    assert len(records)==1026

    cfg = v.read(v.CFG)
    proto = v.read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        |set(proto["reserved_seeds"])
    )

    assert not seeds&forbidden

    protected = {
        str(v.DATA/"branch_index.json"):sha(
            v.DATA/"branch_index.json"
        ),
        str(Path(v.__file__)):sha(
            v.__file__
        )
    }

    for name in (
        "hrwm_successor_integrity_v1",
        "hrwm_boundary_belief_correction_v1",
        "hrwm_assembly_readout_v1",
        "hrwm_assembly_decision_v1",
        "hrwm_augmented_structured_v1",
        "hrwm_simple_final_placement_v1"
    ):

        directory = ROOT/name

        assert directory.is_dir()

        for p in directory.rglob("*"):

            if p.is_file():

                protected[str(p)] = sha(p)

    OUT.mkdir(
        parents=True,exist_ok=False
    )

    print("[PASS] Protected scene overlap: 0")

    archives,ambiguous = (
        locate_nominal_archives(seeds)
    )

    save(OUT/"archive_inventory.json",dict(
        candidates=archives,
        ambiguous_unopened=ambiguous
    ))

    print(
        "[ARCHIVE COVERAGE]",
        sum(bool(a) for a in archives.values()),
        "/",len(seeds)
    )

    rows = []

    try:

        for seed in sorted(seeds):

            nominal = trees[seed][0,0]

            peak = int(nominal["peak"])
            final = int(nominal["final"])

            row = dict(
                seed=seed,
                peak=peak,
                final=final,
                completion_shortfall=4-peak,
                retention_shortfall=peak-final,
                boundaries=boundary_audit(
                    records,
                    trees[seed]
                )
            )

            if final==4:

                row["task_category"] = (
                    "complete"
                )

            elif peak==4:

                row["task_category"] = (
                    "reached_four_then_lost"
                )

            elif peak>final:

                row["task_category"] = (
                    "incomplete_with_stack_loss"
                )

            else:

                row["task_category"] = (
                    "incomplete_without_peak_loss"
                )

            # Multiple files may refer to partial
            # recordings or different versions.
            # Never concatenate or choose a file
            # arbitrarily.
            if len(archives[seed])==1:

                p = Path(archives[seed][0])

                protected[str(p)] = sha(p)

                row["trace_source"] = str(p)

                row["physical_trace"] = (
                    physical_trace(p)
                )

            else:

                row["physical_trace"] = dict(
                    usable=False,
                    reason=(
                        "No explicitly nominal archive"
                        if not archives[seed]
                        else "Multiple candidate archives"
                    ),
                    candidate_paths=archives[seed]
                )

            rows.append(row)

            errors = [
                e["endpoint_count_error"]
                for e in row["boundaries"]
                if e["valid_successor"]
            ]

            print(
                "[SCENE]",seed,
                "peak",peak,
                "final",final,
                "category",row["task_category"],
                "boundaries",len(row["boundaries"]),
                "count_errors",errors,
                "physical_trace",
                row["physical_trace"]["usable"]
            )

        print(
            "\n========== TASK FAILURE BREAKDOWN =========="
        )

        categories = Counter(
            r["task_category"] for r in rows
        )

        for category,count in categories.items():

            print(category,count)

        completion = sum(
            r["completion_shortfall"]
            for r in rows
        )

        retention = sum(
            r["retention_shortfall"]
            for r in rows
        )

        assert completion+retention==sum(
            4-r["final"]
            for r in rows
        )

        shortfall = dict(
            total_missing_final_boxes=(
                completion+retention
            ),
            never_achieved_boxes=completion,
            achieved_but_not_retained_boxes=retention,
            completion_share=(
                completion/max(
                    completion+retention,1
                )
            ),
            retention_share=(
                retention/max(
                    completion+retention,1
                )
            )
        )

        print(json.dumps(
            shortfall,indent=2
        ))

        print(
            "\n========== BOUNDARY STATE RECOGNITION =========="
        )

        strata = {}

        for cohort in (
            "all",
            "successful",
            "unsuccessful"
        ):

            selected = [
                r for r in rows
                if cohort=="all"
                or (
                    cohort=="successful"
                    and r["final"]==4
                )
                or (
                    cohort=="unsuccessful"
                    and r["final"]<4
                )
            ]

            events = [
                e
                for r in selected
                for e in r["boundaries"]
                if e["valid_successor"]
            ]

            errors = [
                e["endpoint_count_error"]
                for e in events
            ]

            scene_rates = []

            for row in selected:

                ee = [
                    e["endpoint_count_error"]
                    for e in row["boundaries"]
                    if e["valid_successor"]
                ]

                if ee:

                    scene_rates.append(
                        float(np.mean(
                            np.asarray(ee)!=0
                        ))
                    )

            report = dict(
                scenes=len(selected),
                boundary_count=len(events),
                incorrect=sum(
                    x!=0 for x in errors
                ),
                undercount=sum(
                    x<0 for x in errors
                ),
                overcount=sum(
                    x>0 for x in errors
                ),
                scene_balanced_disagreement=(
                    float(np.mean(scene_rates))
                    if scene_rates else None
                ),
                scenes_with_undercount=sum(
                    any(
                        e.get(
                            "endpoint_count_error",0
                        )<0
                        for e in r["boundaries"]
                    )
                    for r in selected
                ),
                scenes_with_overcount=sum(
                    any(
                        e.get(
                            "endpoint_count_error",0
                        )>0
                        for e in r["boundaries"]
                    )
                    for r in selected
                )
            )

            strata[cohort] = report

            print(
                cohort,json.dumps(report)
            )

        print(
            "\n========== UNSUCCESSFUL NOMINAL EPISODES =========="
        )

        for r in rows:

            if r["final"]==4:
                continue

            print(
                "\n[FAILURE]",r["seed"],
                "peak/final",
                r["peak"],r["final"]
            )

            for event in r["boundaries"]:

                print(
                    "[BOUNDARY]",
                    json.dumps(event)
                )

            trace = r["physical_trace"]

            if trace["usable"]:

                print(
                    "[PHYSICAL TRACE]",
                    json.dumps({
                        k:value
                        for k,value in trace.items()
                        if k!="events"
                    })
                )

                for event in trace["events"]:

                    print(
                        "[PHYSICAL EVENT]",
                        json.dumps(event)
                    )

            else:

                print(
                    "[TRACE UNAVAILABLE]",
                    trace["reason"]
                )

        print(
            "\n========== PHYSICAL EVENT COVERAGE =========="
        )

        event_totals = Counter()
        event_scenes = Counter()

        usable = [
            r for r in rows
            if r["physical_trace"]["usable"]
        ]

        for r in usable:

            counts = r[
                "physical_trace"
            ]["event_counts"]

            event_totals.update(counts)

            event_scenes.update(
                kind for kind,count in counts.items()
                if count>0
            )

        coverage = dict(
            total_scenes=len(rows),
            usable_physical_traces=len(usable),
            unsuccessful_scenes=sum(
                r["final"]<4 for r in rows
            ),
            usable_unsuccessful_traces=sum(
                r["final"]<4 for r in usable
            ),
            physical_event_counts=dict(
                event_totals
            ),
            scenes_with_physical_event=dict(
                event_scenes
            )
        )

        print(json.dumps(
            coverage,indent=2
        ))

        report = dict(
            nominal_scenes=len(rows),
            task_categories=dict(categories),
            missing_boxes=shortfall,
            boundary_recognition=strata,
            trace_coverage=coverage,
            training_runs=0,
            simulator_runs=0,
            model_inference_runs=0,
            protected_scene_overlap=0,
            source_hashes=protected,
            limitations=[
                "Reused development scenes.",
                "Nominal branch IDs may cover only part of an episode.",
                "Archive naming alone does not certify a full nominal trajectory.",
                "Ambiguous archives remain unopened.",
                "Instantaneous support chains are not official stable-height scores.",
                "Three-sample persistence is an engineering noise filter.",
                "Physical event labels are descriptive, not causal diagnoses.",
                "A held-to-unsupported transition can be a normal release or a failed grasp.",
                "No visual-to-physical identity correspondence assumed.",
                "No unique terminal failure cause assigned without sufficient evidence."
            ]
        )

        save(OUT/"rows.json",rows)
        save(OUT/"summary.json",report)

        print(
            "\n========== COMPLETE =========="
        )

        print("[PASS] Training runs: 0")
        print("[PASS] Simulator runs: 0")
        print("[PASS] Model inference runs: 0")
        print("[SAVED]",OUT/"summary.json")

    finally:

        for p,expected in protected.items():

            assert sha(p)==expected,p

        print(
            "[PASS] Existing artifacts unchanged"
        )


if __name__=="__main__":
    main()
