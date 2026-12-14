import json
import hashlib
from pathlib import Path
from itertools import permutations
from collections import Counter, defaultdict

import numpy as np

from . import hrwm_branch_compositional_v1 as v

ROOT = Path("experiments/contactwm_mpc/runs")

BRIDGE = ROOT / "hrwm_cross_scale_bridge46_v1"
PILOT = ROOT / "hrwm_cross_scale_bridge8_v3"

OUT = ROOT / "hrwm_physical_event_dataset_v1"

PERMS = np.asarray(
    list(permutations(range(4))),
    dtype=np.int64
)

MAX_ID_ERROR_MM = 30.0
MIN_ASSIGNMENT_MARGIN_MM = 20.0
MIN_LIFT_MM = 30.0

protected = {}


def sha(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f,"sha256"
        ).hexdigest()


def protect(path):

    p = Path(path)

    assert p.is_file(),p

    if str(p) not in protected:

        protected[str(p)] = sha(p)

    return p


def read(path):

    return json.loads(
        protect(path).read_text()
    )


def save(path,data):

    with Path(path).open("x") as f:

        json.dump(
            data,f,
            indent=2,
            allow_nan=False
        )


def physical_field(f,key):

    for name in (
        "physical_"+key,key
    ):

        if name in f.files:

            return np.asarray(f[name])

    raise KeyError(
        (key,f.files)
    )


def resolve_archive(seed,r,c):

    name = f"{seed}_r{r}_s{c}.npz"

    candidates = [
        p for p in (
            BRIDGE/name,
            PILOT/name
        )
        if p.is_file()
    ]

    assert len(candidates)==1,(
        name,candidates
    )

    return candidates[0]


def load_archive(path):

    path = protect(path)

    with np.load(
        path,allow_pickle=False
    ) as f:

        data = dict(
            tick=np.asarray(
                f["physical_tick"],
                dtype=np.int64
            ),
            xyz=physical_field(
                f,"object_pose"
            )[...,:3],
            support=physical_field(
                f,"object_support"
            ).astype(bool),
            table=physical_field(
                f,"object_table_support"
            ).astype(bool),
            hand=physical_field(
                f,"object_hand_contacts"
            ),
            ground=physical_field(
                f,"object_ground_contacts"
            ),
            actions=np.asarray(
                f["executed_actions"]
            )
        )

    n = len(data["tick"])

    assert data["xyz"].shape==(n,4,3)

    assert data["support"].shape==(
        n,4,4
    )

    assert data["table"].shape==(n,4)

    assert data["hand"].shape[:2]==(
        n,4
    )

    assert data["ground"].shape[:2]==(
        n,4
    )

    assert np.all(
        np.diff(data["tick"])>0
    )

    assert np.isfinite(
        data["xyz"]
    ).all()

    # Reduce extra contact dimensions if present.
    for key in ("hand","ground"):

        data[key] = (
            data[key]
            .reshape(n,4,-1)>0
        ).any(axis=-1)

    return data


def exact_index(ticks,t):

    ix = np.flatnonzero(
        ticks==t
    )

    if len(ix)==0:

        return None

    assert len(ix)==1

    return int(ix[0])


def interval(record):

    t0 = int(round(
        v.H*(
            1.-float(record["g"][25])
        )
    ))

    duration = int(round(
        v.H*float(record["duration"])
    ))

    assert duration>0

    return t0,t0+duration


def match_target(x,xyz,target):

    # Belief positions are normalized by 0.1 m.
    estimated = np.asarray(
        x[:,:3],dtype=np.float64
    )*100.

    physical = np.asarray(
        xyz,dtype=np.float64
    )*1000.

    distances = np.linalg.norm(
        estimated[:,None,:]
        -physical[None,:,:],
        axis=-1
    )

    costs = distances[
        np.arange(4)[None,:],
        PERMS
    ].sum(axis=1)

    order = np.argsort(
        costs,kind="stable"
    )

    best = PERMS[order[0]]

    margin = float(
        costs[order[1]]
        -costs[order[0]]
    )

    mapped = int(best[target])

    error = float(
        distances[target,mapped]
    )

    visible = bool(
        x[target,13]>=.5
    )

    confident = (
        visible
        and error<=MAX_ID_ERROR_MM
        and margin>=MIN_ASSIGNMENT_MARGIN_MM
    )

    return dict(
        mapping=best.tolist(),
        target_id=mapped,
        target_error_mm=error,
        assignment_margin_mm=margin,
        visible=visible,
        confident=confident
    )


def extract(data,record):

    t0,t1 = interval(record)

    a = exact_index(
        data["tick"],t0
    )

    b = exact_index(
        data["tick"],t1
    )

    if a is None or b is None:

        return None

    assert b>a

    sl = slice(a,b+1)

    xyz = data["xyz"][sl]

    support = data["support"][sl]

    table = data["table"][sl]

    hand = data["hand"][sl]

    ground = data["ground"][sl]

    ticks = data["tick"][sl]

    initial_graph = support[0].copy()

    final_graph = support[-1].copy()

    assert not np.diag(
        initial_graph
    ).any()

    assert not np.diag(
        final_graph
    ).any()

    target = int(record["a"])

    identity = match_target(
        record["x"],xyz[0],target
    )

    obj = identity["target_id"]

    displacement = np.linalg.norm(
        xyz-xyz[0:1],
        axis=-1
    )*1000.

    rise = (
        xyz[...,2]-xyz[0:1,:,2]
    )*1000.

    # An object participating in an inter-object
    # support relationship, at either end.
    graph_members = (
        initial_graph.any(axis=0)
        |initial_graph.any(axis=1)
    )

    has_existing_edges = bool(
        initial_graph.any()
    )

    lost = (
        initial_graph[None,:,:]
        &~support
    )

    lost_count = lost.sum(
        axis=(1,2)
    )

    lost_final = int(
        lost_count[-1]
    )

    lost_ever = bool(
        lost_count.max()>0
    )

    new_edges = (
        final_graph
        &~initial_graph
    )

    # A contact-and-lift proxy, not a force-based
    # or simulator-internal grasp success flag.
    lifted = (
        hand
        &(rise>=MIN_LIFT_MM)
        &~table
        &~ground
    )

    per_object_lifted = lifted.any(
        axis=0
    )

    labels = dict(
        any_object_acquired=bool(
            per_object_lifted.any()
        ),
        target_acquired=None,
        target_new_support=None,
        target_placed_after_acquisition=None,
        support_interrupted=None,
        support_lost_at_endpoint=None,
        existing_edges_lost=None,
        max_existing_motion_mm=None
    )

    if identity["confident"]:

        acquired = bool(
            per_object_lifted[obj]
        )

        new_target_support = bool(
            new_edges[obj,:].any()
            or new_edges[:,obj].any()
        )

        labels.update(
            target_acquired=acquired,
            target_new_support=(
                new_target_support
            ),
            target_placed_after_acquisition=(
                acquired
                and new_target_support
                and not hand[-1,obj]
            )
        )

    if has_existing_edges:

        labels.update(
            support_interrupted=lost_ever,
            support_lost_at_endpoint=(
                lost_final>0
            ),
            existing_edges_lost=lost_final,
            max_existing_motion_mm=float(
                displacement[
                    :,graph_members
                ].max()
            )
        )

    first_acquisition = []

    for k in range(4):

        ids = np.flatnonzero(
            lifted[:,k]
        )

        first_acquisition.append(
            int(ticks[ids[0]])
            if len(ids) else None
        )

    return dict(
        start_tick=t0,
        end_tick=t1,
        samples=len(ticks),
        duration_ticks=t1-t0,
        target_visual_slot=target,
        identity=identity,
        labels=labels,
        physical=dict(
            initial_graph=(
                initial_graph.astype(int).tolist()
            ),
            endpoint_graph=(
                final_graph.astype(int).tolist()
            ),
            initial_xyz_mm=(
                xyz[0]*1000.
            ).tolist(),
            endpoint_xyz_mm=(
                xyz[-1]*1000.
            ).tolist(),
            initial_table_support=(
                table[0].tolist()
            ),
            endpoint_table_support=(
                table[-1].tolist()
            ),
            per_object_max_rise_mm=(
                rise.max(axis=0).tolist()
            ),
            per_object_max_motion_mm=(
                displacement.max(axis=0).tolist()
            ),
            per_object_acquired=(
                per_object_lifted.tolist()
            ),
            first_acquisition_tick=(
                first_acquisition
            ),
            max_simultaneously_lost_edges=int(
                lost_count.max()
            )
        ),
        macro_truth=dict(
            peak=float(record["peak"]),
            count=float(record["count"]),
            valid=bool(record["valid"])
        )
    )


def equal_duplicate(a,b):

    assert a["identity"]==b["identity"]

    assert a["labels"].keys()==(
        b["labels"].keys()
    )

    for k,val in a["labels"].items():

        other = b["labels"][k]

        if isinstance(val,float):

            np.testing.assert_allclose(
                val,other,
                atol=1e-6,rtol=1e-6
            )

        else:

            assert val==other,(
                k,val,other
            )

    for key in (
        "initial_graph",
        "endpoint_graph",
        "initial_xyz_mm",
        "endpoint_xyz_mm"
    ):

        np.testing.assert_allclose(
            a["physical"][key],
            b["physical"][key],
            atol=1e-6,rtol=1e-6
        )


def label_summary(rows):

    result = {}

    for key in (
        "any_object_acquired",
        "target_acquired",
        "target_new_support",
        "target_placed_after_acquisition",
        "support_interrupted",
        "support_lost_at_endpoint"
    ):

        valid = [
            r for r in rows
            if r["labels"][key] is not None
        ]

        pos = sum(
            bool(r["labels"][key])
            for r in valid
        )

        result[key] = dict(
            available=len(valid),
            positive=pos,
            negative=len(valid)-pos,
            scenes=len({
                r["seed"] for r in valid
            }),
            positive_scenes=len({
                r["seed"] for r in valid
                if r["labels"][key]
            }),
            negative_scenes=len({
                r["seed"] for r in valid
                if not r["labels"][key]
            })
        )

    return result


def main():

    assert not OUT.exists()

    protect(v.__file__)

    protect(v.DATA/"branch_index.json")

    records,trees,seq,pairs,seeds = (
        v.load()
    )

    assert len(records)==1026
    assert len(seeds)==46

    protocol = read(
        ROOT/"hrwm_structured_contact_v1"
        /"protocol.json"
    )

    folds = protocol["folds"]

    flat = sum(folds,[])

    assert len(flat)==len(set(flat))==46

    assert set(flat)==set(seeds)

    cfg = read(v.CFG)
    proto = read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        |set(proto["reserved_seeds"])
    )

    assert not set(seeds)&forbidden

    print("[PASS] Protected scene overlap: 0")

    # Preserve the previously generated results
    # and every archive used by this experiment.
    for name in (
        "hrwm_visibility_retry_v1",
        "hrwm_recovery_physics_v1",
        "hrwm_recovery_prediction_v1",
        "hrwm_structured_contact_v1",
        "hrwm_augmented_structured_v1"
    ):

        protect(
            ROOT/name/"summary.json"
        )

    rows = {}

    missing = defaultdict(list)

    archives = 0
    duplicates = 0

    try:

        for seed in sorted(seeds):

            for branch,tree in sorted(
                trees[seed].items()
            ):

                r,c = map(int,branch)

                path = resolve_archive(
                    seed,r,c
                )

                data = load_archive(path)

                archives += 1

                for edge in tree["ids"]:

                    edge = int(edge)

                    record = records[edge]

                    assert int(
                        record["seed"]
                    )==int(seed)

                    event = extract(
                        data,record
                    )

                    if event is None:

                        missing[edge].append(
                            path.name
                        )

                        continue

                    event.update(
                        edge_id=edge,
                        seed=int(seed),
                        archive=path.name,
                        branch=[r,c]
                    )

                    if edge in rows:

                        equal_duplicate(
                            rows[edge],event
                        )

                        duplicates += 1

                    else:

                        rows[edge] = event

            print(
                "[SCENE]",
                seed,
                "unique_edges",
                sum(
                    x["seed"]==seed
                    for x in rows.values()
                ),
                flush=True
            )

        assert archives==286,archives

        result = [
            rows[k] for k in sorted(rows)
        ]

        assert len(result)>0

        uncovered = sorted(
            set(range(len(records)))
            -set(rows)
        )

        print(
            "\n========== COVERAGE =========="
        )

        print("Archives:",archives)

        print(
            "Unique labeled intervals:",
            len(result),"/",len(records)
        )

        print(
            "Duplicate labels verified:",
            duplicates
        )

        print(
            "Missing exact boundaries:",
            len(uncovered)
        )

        visible = [
            r for r in result
            if r["identity"]["visible"]
        ]

        invisible = [
            r for r in result
            if not r["identity"]["visible"]
        ]

        summary = dict(
            archives=archives,
            unique_intervals=len(result),
            verified_duplicates=duplicates,
            uncovered_edges=uncovered,
            all=label_summary(result),
            visible=label_summary(visible),
            invisible=label_summary(invisible),
            folds={}
        )

        for f,held in enumerate(folds):

            train_rows = [
                r for r in result
                if r["seed"] not in held
            ]

            held_rows = [
                r for r in result
                if r["seed"] in held
            ]

            summary["folds"][str(f)] = dict(
                train=label_summary(
                    train_rows
                ),
                heldout=label_summary(
                    held_rows
                )
            )

        print(
            "\n========== EVENT LABELS =========="
        )

        print(json.dumps(
            summary,indent=2
        ))

        print(
            "\n========== VERIFIED RECOVERY CASES =========="
        )

        for i,j in (
            (469,473),
            (779,783),
            (733,737),
            (15,21),
            (896,900),
            (141,145)
        ):

            if i not in rows or j not in rows:

                print(
                    "[MISSING]",
                    i,j
                )

                continue

            print(json.dumps(dict(
                seed=rows[i]["seed"],
                retry=rows[i]["labels"],
                switch=rows[j]["labels"],
                retry_identity=(
                    rows[i]["identity"]
                ),
                switch_identity=(
                    rows[j]["identity"]
                )
            )))

        OUT.mkdir(
            parents=True,
            exist_ok=False
        )

        save(
            OUT/"events.json",
            result
        )

        save(
            OUT/"protocol.json",
            dict(
                folds=folds,
                scene_ids=sorted(
                    map(int,seeds)
                ),
                protected_scene_overlap=0,
                identity_error_mm=(
                    MAX_ID_ERROR_MM
                ),
                assignment_margin_mm=(
                    MIN_ASSIGNMENT_MARGIN_MM
                ),
                acquisition_rise_mm=(
                    MIN_LIFT_MM
                ),
                source_hashes=protected,
                supervision_only=True,
                no_physical_inputs=True,
                limitations=[
                    "Acquisition uses simultaneous hand contact, lift and lack of table/ground contact as a proxy.",
                    "Support interruption is not necessarily assembly collapse.",
                    "New target support is not necessarily membership in the goal tower.",
                    "Target-specific labels are masked when identity matching is uncertain.",
                    "Physical events between recorded samples may be missed.",
                    "Unmatched exact boundaries are excluded rather than interpolated."
                ]
            )
        )

        save(
            OUT/"summary.json",
            summary
        )

        print("\n========== COMPLETE ==========")

        print("[PASS] No simulation")
        print("[PASS] No model inference")
        print("[PASS] No training")
        print("[SAVED]",OUT/"events.json")

    finally:

        for path,expected in protected.items():

            assert sha(path)==expected,path

        print("[PASS] Existing artifacts unchanged")


if __name__=="__main__":

    main()
