import json
import itertools
from pathlib import Path

import numpy as np

from . import hrwm_branch_compositional_v1 as v

ROOT = Path("experiments/contactwm_mpc/runs")

MATCH = ROOT / "hrwm_recovery_branch_matching_v1"
LIVE = ROOT / "hrwm_visibility_retry_v1"

OUT = ROOT / "hrwm_recovery_physics_v1"

BRIDGES = (
    ROOT / "hrwm_cross_scale_bridge46_v1",
    ROOT / "hrwm_cross_scale_bridge8_v3",
)

PERMS = np.asarray(
    list(itertools.permutations(range(4))),
    dtype=int
)

protected = {}


def protect(path):

    path = Path(path)

    assert path.is_file(), path

    protected[str(path)] = v.sha(path)

    return path


def read(path):

    return v.read(protect(path))


def save(path, data):

    with Path(path).open("x") as f:

        json.dump(
            data, f,
            indent=2,
            allow_nan=False
        )


def archive(seed, priority):

    r, s = map(int, priority)

    name = f"{seed}_r{r}_s{s}"

    paths = [
        directory / f"{name}.npz"
        for directory in BRIDGES
        if (directory / f"{name}.npz").is_file()
    ]

    assert len(paths) == 1, (
        name, paths
    )

    path = protect(paths[0])

    metadata = read(
        path.with_suffix(".json")
    )

    with np.load(path, allow_pickle=False) as f:

        required = (
            "physical_tick",
            "object_pose",
            "object_support",
            "object_table_support",
            "object_hand_contacts",
            "object_ground_contacts",
            "executed_actions"
        )

        def resolve_key(key):

            if key in f.files:
                return key

            alias = "physical_" + key

            if alias in f.files:
                return alias

            return None

        arrays = {}

        for key in required:

            actual_key = resolve_key(key)

            assert actual_key is not None, (
                path, key, f.files
            )

            arrays[key] = f[actual_key].copy()

            if actual_key != key:
                print(
                    "[SCHEMA ALIAS]",
                    actual_key, "->", key
                )

        for key in (
            "obs_tick",
            "core_tick_before",
            "core_tick_after",
            "score_trace",
            "object_velocity",
            "object_bounds",
            "visible",
            "filter_x",
            "filter_p"
        ):

            actual_key = resolve_key(key)

            if actual_key is not None:

                arrays[key] = f[actual_key].copy()

    ticks = arrays["physical_tick"].reshape(-1)

    assert np.all(np.diff(ticks) > 0)

    n = len(ticks)

    assert arrays["object_pose"].shape == (n,4,7)
    assert arrays["object_support"].shape == (n,4,4)
    assert arrays["object_table_support"].shape == (n,4)

    assert arrays["object_hand_contacts"].shape == (n,4)
    assert arrays["object_ground_contacts"].shape == (n,4)

    assert arrays["executed_actions"].ndim == 2
    assert arrays["executed_actions"].shape[1] == 25

    print(
        "[ARCHIVE]",
        name,
        "physical samples", n,
        "tick range", int(ticks[0]), int(ticks[-1]),
        "executed commands", len(arrays["executed_actions"])
    )

    print(
        "[METADATA KEYS]",
        list(metadata.keys())
    )

    return arrays, metadata, str(path)


def physical_at(data, tick):

    ticks = data["physical_tick"].reshape(-1)

    ix = np.flatnonzero(ticks == tick)

    assert len(ix) == 1, (
        "Missing exact physical sample",
        tick,
        ticks[0],
        ticks[-1]
    )

    return int(ix[0])


def compare_commands(a,b):

    a = np.asarray(a)
    b = np.asarray(b)

    n = min(len(a),len(b))

    equal = np.all(a[:n] == b[:n],axis=1)

    differences = np.flatnonzero(~equal)

    first = (
        int(differences[0])
        if len(differences) else None
    )

    return dict(
        compared_commands=n,
        first_different_command=first,
        identical_prefix_length=(
            first if first is not None else n
        ),
        equal_lengths=len(a)==len(b)
    )


def live_commands(seed, arm):

    path = protect(
        LIVE / str(seed) / arm / "commands.npz"
    )

    with np.load(path,allow_pickle=False) as f:

        ticks = f["ticks"].copy()
        actions = f["actions"].copy()

    assert actions.shape[1:] == (5,25)

    generated_ticks = (
        ticks[:,None] + np.arange(5)[None,:]
    ).reshape(-1)

    assert np.array_equal(
        generated_ticks,
        np.arange(len(generated_ticks))
    )

    return actions.reshape(-1,25)


def identity_mapping(belief, physical):

    # Belief slots and simulator object identities
    # must NOT be assumed to have the same ordering.

    xyz = np.asarray(belief,dtype=float) * .1

    physical = np.asarray(physical,dtype=float)

    costs = np.linalg.norm(
        xyz[:,None,:] - physical[None,:,:],
        axis=-1
    )

    totals = costs[
        np.arange(4)[None,:],
        PERMS
    ].sum(axis=1)

    ranked = np.argsort(totals)

    best = PERMS[ranked[0]]

    errors = costs[
        np.arange(4),best
    ]

    margin = (
        totals[ranked[1]]
        - totals[ranked[0]]
    )

    return dict(
        mapping=best.tolist(),
        errors_mm=(errors*1000).tolist(),
        assignment_margin_mm=float(margin*1000)
    )


def held_mask(data):

    hand = data["object_hand_contacts"] > 0
    ground = data["object_ground_contacts"] > 0
    table = data["object_table_support"].astype(bool)

    supported = (
        data["object_support"].astype(bool).any(axis=1)
    )

    return hand & ~ground & ~table & ~supported


def first_tick(mask,ticks):

    ix = np.flatnonzero(mask)

    if not len(ix):
        return None

    return int(ticks[ix[0]])


def measure(data,record,start_tick):

    ticks = data["physical_tick"].reshape(-1)

    start = int(np.searchsorted(
        ticks,start_tick,side="left"
    ))

    assert start < len(ticks)

    observed_start_tick = int(ticks[start])

    assert 0 <= observed_start_tick-start_tick <= 5

    exact_start = observed_start_tick == start_tick

    duration = int(round(
        float(record["duration"])*v.H
    ))

    requested_end = start_tick+duration

    stop = int(np.searchsorted(
        ticks,requested_end,side="right"
    ))

    assert stop > start

    sl = slice(start,stop)

    time = ticks[sl]

    xyz = data["object_pose"][sl,:,:3]

    graph = data["object_support"][sl].astype(bool)

    table = data["object_table_support"][sl].astype(bool)

    ground = data["object_ground_contacts"][sl] > 0

    held = held_mask(data)[sl]

    hand = data["object_hand_contacts"][sl] > 0

    # Existing physical support edges.
    # This intentionally includes every existing
    # inter-object support edge, not merely a
    # guessed goal-stack membership.

    existing_edges = graph[0].copy()

    edge_ids = np.argwhere(existing_edges)

    involved = np.flatnonzero(
        existing_edges.any(axis=0)
        | existing_edges.any(axis=1)
    )

    lost_edges = (
        existing_edges[None,:,:] & ~graph
    )

    num_lost = lost_edges.sum(axis=(1,2))

    motion_mm = (
        np.linalg.norm(
            xyz-xyz[0:1],axis=-1
        )*1000
    )

    # A transient contact interruption is not
    # automatically a physical collapse.
    # Record both transient and endpoint losses.

    report = dict(
        start_tick=int(start_tick),
        observed_start_tick=observed_start_tick,
        start_sampling_gap_ticks=(
            observed_start_tick-start_tick
        ),
        exact_start_available=exact_start,
        requested_end_tick=int(requested_end),
        last_physical_tick=int(time[-1]),
        exact_endpoint_available=bool(
            time[-1]==requested_end
        ),
        samples=len(time),
        duration_ticks=duration,
        peak=int(record["peak"]),
        endpoint_count=int(record["count"]),
        existing_support_edges=edge_ids.tolist(),
        existing_supported_objects=involved.tolist(),
        max_simultaneously_lost_edges=int(num_lost.max()),
        endpoint_lost_edges=int(num_lost[-1]),
        first_support_interruption_tick=first_tick(
            num_lost>0,time
        ),
        initial_support_graph=graph[0].astype(int).tolist(),
        endpoint_support_graph=graph[-1].astype(int).tolist(),
        per_object_max_displacement_mm=motion_mm.max(
            axis=0
        ).tolist(),
        per_object_endpoint_displacement_mm=motion_mm[-1].tolist()
    )

    if len(involved):

        report.update(
            existing_assembly_max_motion_mm=float(
                motion_mm[:,involved].max()
            ),
            existing_assembly_endpoint_motion_mm=float(
                motion_mm[-1,involved].max()
            )
        )

    else:

        report.update(
            existing_assembly_max_motion_mm=None,
            existing_assembly_endpoint_motion_mm=None
        )

    # Slot assignment is a diagnostic only.
    # Invisible objects may be severely misplaced
    # in the estimated state.

    mapping = identity_mapping(
        record["x"][:,:3],
        xyz[0]
    )

    slot = int(record["a"])

    target = int(mapping["mapping"][slot])

    target_visible = bool(
        record["x"][slot,13]>=.5
    )

    reliable = bool(
        exact_start
        and target_visible
        and mapping["errors_mm"][slot]<=30.
        and mapping["assignment_margin_mm"]>=20.
    )

    report.update(
        target_visual_slot=slot,
        target_visible=target_visible,
        target_mapping=mapping,
        mapped_target_physical_id=target,
        target_identity_high_confidence=reliable
    )

    # Always report physical events for all identities.
    # This avoids silently assigning an occluded
    # belief slot to the wrong simulator object.

    events = []

    for i in range(4):

        h = held[:,i]

        rising = (
            xyz[:,i,2]-xyz[0,i,2]
        )*1000

        incoming = graph[:,:,i].any(axis=1)

        support = table[:,i] | incoming

        acquired = h & (rising>=20.)

        events.append(dict(
            physical_id=i,
            initial_xyz_mm=(
                xyz[0,i]*1000
            ).tolist(),
            initial_table_supported=bool(table[0,i]),
            initial_object_supported=bool(incoming[0]),
            first_hand_contact_tick=first_tick(
                hand[:,i],time
            ),
            first_held_tick=first_tick(
                h,time
            ),
            first_held_and_lifted_tick=first_tick(
                acquired,time
            ),
            max_rise_mm=float(rising.max()),
            held_samples=int(h.sum()),
            ever_ground_contact=bool(ground[:,i].any()),
            endpoint_held=bool(h[-1]),
            endpoint_supported=bool(
                support[-1] and not h[-1]
            ),
            endpoint_xyz_mm=(
                xyz[-1,i]*1000
            ).tolist()
        ))

    report["physical_object_events"] = events

    report["target_events"] = (
        events[target] if reliable else None
    )

    return report


def main():

    assert not OUT.exists()

    matches = read(MATCH/"matches.json")

    read(MATCH/"summary.json")

    live_rows = {
        int(row["seed"]):row
        for row in read(LIVE/"rows.json")
    }

    records,trees,seq,pairs,seeds = v.load()

    cfg = read(v.CFG)
    proto = read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        |set(proto["reserved_seeds"])
    )

    selected = [
        r for r in matches
        if r["status"]=="nearby_boundary_with_matched_actions"
    ]

    assert len(selected)==6

    assert not {
        int(r["seed"]) for r in selected
    } & forbidden

    print("[PASS] Protected scene overlap: 0")

    results = []

    for match in selected:

        seed = int(match["seed"])

        pairs_found = match["continuation_pairs"]

        assert len(pairs_found)==1, (
            seed,len(pairs_found)
        )

        pair = pairs_found[0]

        i = int(pair["nominal_edge"])
        j = int(pair["alternative_edge"])

        a = records[i]
        b = records[j]

        np.testing.assert_array_equal(
            a["x"],b["x"]
        )

        np.testing.assert_array_equal(
            a["g"],b["g"]
        )

        start = int(
            match["nearest_boundary"]["tick"]
        )

        intervention_tick = int(
            match["intervention_tick"]
        )

        assert start-intervention_tick==1

        print("\n========== SCENE",seed,"==========")

        retry,meta_a,path_a = archive(
            seed,
            pair["nominal"]["priority"]
        )

        switch,meta_b,path_b = archive(
            seed,
            pair["alternative"]["priority"]
        )

        commands_a = retry["executed_actions"]
        commands_b = switch["executed_actions"]

        live_a = live_commands(seed,"nominal")
        live_b = live_commands(seed,"visibility_retry")

        archive_prefix = compare_commands(
            commands_a,commands_b
        )

        retry_live = compare_commands(
            commands_a,live_a
        )

        switch_live = compare_commands(
            commands_b,live_b
        )

        assert archive_prefix[
            "identical_prefix_length"
        ]>=intervention_tick, (
            seed,archive_prefix
        )

        # Compare the true physical states before
        # the intervention. Require exact shared
        # starting conditions for the archive pair.

        # Physical states are sampled less frequently
        # than raw motor commands. Compare the latest
        # shared recorded state before intervention.

        shared_ticks = np.intersect1d(
            retry["physical_tick"].reshape(-1),
            switch["physical_tick"].reshape(-1)
        )

        eligible_ticks = shared_ticks[
            shared_ticks <= intervention_tick
        ]

        assert len(eligible_ticks) > 0

        shared_physical_tick = int(
            eligible_ticks[-1]
        )

        sampling_gap = (
            intervention_tick-shared_physical_tick
        )

        assert 0 <= sampling_gap <= 5, (
            seed, intervention_tick,
            shared_physical_tick
        )

        assert archive_prefix[
            "identical_prefix_length"
        ] >= intervention_tick

        ia = physical_at(
            retry, shared_physical_tick
        )

        ib = physical_at(
            switch, shared_physical_tick
        )

        print(
            "[PHYSICAL PREFIX SAMPLE]",
            "intervention", intervention_tick,
            "recorded", shared_physical_tick,
            "gap", sampling_gap
        )

        for key in (
            "object_pose",
            "object_support",
            "object_table_support",
            "object_hand_contacts",
            "object_ground_contacts"
        ):

            np.testing.assert_array_equal(
                retry[key][ia],
                switch[key][ib],
                err_msg=f"{seed}: {key}"
            )

        print("[PASS ARCHIVED PHYSICAL PREFIX]",seed)

        prefix = dict(
            archive_pair=archive_prefix,
            nominal_archive_vs_live=retry_live,
            switch_archive_vs_live=switch_live,
            common_preintervention_commands_verified=True,
            shared_physical_sample_tick=shared_physical_tick,
            physical_sampling_gap_ticks=sampling_gap,
            exact_intervention_physical_sample=(
                sampling_gap == 0
            ),
            live_nominal_prefix_matches=(
                retry_live["identical_prefix_length"]
                >=intervention_tick
            ),
            live_switch_prefix_matches=(
                switch_live["identical_prefix_length"]
                >=intervention_tick
            )
        )

        print(
            "[COMMAND COMPARISON]",
            json.dumps(prefix)
        )

        # The boundary at start_tick follows the
        # recovery hook by one tick. Check whether
        # physical conditions are still identical.

        boundary_samples = shared_ticks[
            shared_ticks <= start
        ]

        assert len(boundary_samples) > 0

        sampled_boundary_tick = int(
            boundary_samples[-1]
        )

        boundary_sampling_gap = (
            start-sampled_boundary_tick
        )

        assert 0 <= boundary_sampling_gap <= 5

        sa = physical_at(
            retry,sampled_boundary_tick
        )

        sb = physical_at(
            switch,sampled_boundary_tick
        )

        print(
            "[BOUNDARY SAMPLE]",
            "requested", start,
            "recorded", sampled_boundary_tick,
            "gap", boundary_sampling_gap
        )

        boundary_difference_mm = float(
            np.linalg.norm(
                retry["object_pose"][sa,:,:3]
                -switch["object_pose"][sb,:,:3],
                axis=-1
            ).max()*1000
        )

        physical_boundary_equal = all(
            np.array_equal(
                retry[key][sa],
                switch[key][sb]
            )
            for key in (
                "object_pose",
                "object_support",
                "object_table_support",
                "object_hand_contacts",
                "object_ground_contacts"
            )
        )

        print(
            "[BOUNDARY PHYSICAL EQUALITY]",
            physical_boundary_equal,
            "max position difference mm",
            boundary_difference_mm
        )

        ar = measure(retry,a,start)
        br = measure(switch,b,start)

        result = dict(
            seed=seed,
            intervention_tick=intervention_tick,
            selection_tick=start,
            archived_retry=path_a,
            archived_switch=path_b,
            command_comparison=prefix,
            physical_boundary_equal=(
                physical_boundary_equal
                and boundary_sampling_gap == 0
            ),
            sampled_boundary_equal=physical_boundary_equal,
            sampled_boundary_tick=sampled_boundary_tick,
            boundary_sampling_gap_ticks=boundary_sampling_gap,
            boundary_difference_mm=boundary_difference_mm,
            retry=ar,
            switch=br,
            archived_episode_peak=[
                pair["nominal"]["episode_peak"],
                pair["alternative"]["episode_peak"]
            ],
            archived_episode_final=[
                pair["nominal"]["episode_final"],
                pair["alternative"]["episode_final"]
            ],
            live_episode_peak=[
                live_rows[seed]["nominal"]["peak"],
                live_rows[seed]["visibility_retry"]["peak"]
            ],
            live_episode_final=[
                live_rows[seed]["nominal"]["final"],
                live_rows[seed]["visibility_retry"]["final"]
            ]
        )

        for arm,measurement in (
            ("retry",ar),("switch",br)
        ):

            print(
                "[PHYSICAL OUTCOME]",
                arm,
                json.dumps(measurement)
            )

        results.append(result)

    print("\n========== COMPARATIVE RESULTS ==========")

    for result in results:

        a = result["retry"]
        b = result["switch"]

        print(json.dumps(dict(
            seed=result["seed"],
            prefix_matches_live=(
                result["command_comparison"][
                    "live_nominal_prefix_matches"
                ]
                and result["command_comparison"][
                    "live_switch_prefix_matches"
                ]
            ),
            exact_physical_boundary=(
                result["physical_boundary_equal"]
            ),
            local_count=[
                a["endpoint_count"],
                b["endpoint_count"]
            ],
            duration_ticks=[
                a["duration_ticks"],
                b["duration_ticks"]
            ],
            existing_edges_lost=[
                a["endpoint_lost_edges"],
                b["endpoint_lost_edges"]
            ],
            max_existing_assembly_motion_mm=[
                a["existing_assembly_max_motion_mm"],
                b["existing_assembly_max_motion_mm"]
            ],
            target_identity_confidence=[
                a["target_identity_high_confidence"],
                b["target_identity_high_confidence"]
            ],
            archived_final=(
                result["archived_episode_final"]
            ),
            live_final=(
                result["live_episode_final"]
            )
        )))

    summary = dict(
        pairs=len(results),
        shared_archived_physical_prefix=sum(
            r["command_comparison"][
                "common_preintervention_commands_verified"
            ]
            for r in results
        ),
        exact_physical_boundaries=sum(
            r["physical_boundary_equal"]
            for r in results
        ),
        nominal_prefix_matches_live=sum(
            r["command_comparison"][
                "live_nominal_prefix_matches"
            ]
            for r in results
        ),
        switch_prefix_matches_live=sum(
            r["command_comparison"][
                "live_switch_prefix_matches"
            ]
            for r in results
        ),
        high_confidence_retry_identities=sum(
            r["retry"]["target_identity_high_confidence"]
            for r in results
        ),
        high_confidence_switch_identities=sum(
            r["switch"]["target_identity_high_confidence"]
            for r in results
        ),
        simulator_runs=0,
        model_inference_runs=0,
        training_runs=0,
        protected_scene_overlap=0,
        source_hashes=protected,
        limitations=[
            "Six retrospectively identified development pairs.",
            "Physical states are sampled at recorded ticks only.",
            "Preintervention physical equality is checked at the latest shared recorded sample.",
            "Nonaligned selection boundaries are not certified as exact physical matches.",
            "Physical events between recorded samples may be missed.",
            "Displacements and support losses are relative to the first recorded sample within each manipulation interval.",
            "Archived and live continuation policies may differ.",
            "Support interruption alone does not establish collapse.",
            "Physical support edges are not necessarily goal assembly edges.",
            "Held and lifted is a physical acquisition proxy.",
            "Target identities require confidence checks.",
            "No physical state from live simulator was recorded.",
            "Matching motor commands is not independent proof of identical hidden simulator states."
        ]
    )

    for path,h in protected.items():

        assert v.sha(path)==h,path

    OUT.mkdir(parents=True,exist_ok=False)

    save(OUT/"rows.json",results)
    save(OUT/"summary.json",summary)

    print("\n========== COMPLETE ==========")

    print(json.dumps({
        k:val for k,val in summary.items()
        if k!="source_hashes"
    },indent=2))

    print("[PASS] Existing artifacts unchanged")
    print("[PASS] No training")
    print("[PASS] No simulation")
    print("[PASS] No model inference")
    print("[SAVED]",OUT/"summary.json")


if __name__=="__main__":
    main()
