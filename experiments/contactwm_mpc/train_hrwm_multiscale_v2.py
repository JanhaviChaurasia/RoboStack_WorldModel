import hashlib
import json
import os
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments.contactwm_mpc import train_hrwm_v1 as v1

ROOT = Path("experiments/contactwm_mpc/runs")
FINE = ROOT / "hrwm_full_episode_dataset_v1"
MACRO = ROOT / "hierarchical_transitions96_v1"
OUT = ROOT / "hrwm_multiscale_v2"

DEVICE = v1.DEVICE
D, E, G = v1.D, v1.E, v1.G
H = v1.H

SEED = 2026121021
EPOCHS = int(os.environ.get("HRWM_V2_EPOCHS", "16"))
UPDATES = int(os.environ.get("HRWM_V2_UPDATES", "48"))
BATCH = int(os.environ.get("HRWM_V2_BATCH", "32"))

MODES = v1.MODES

read = v1.read
write = v1.write
sha = v1.sha
expected = v1.expected
mlp = v1.mlp


def f32(x):
    return np.asarray(x, dtype=np.float32)


def order_features(order, retries, total):

    rank = np.ones(4, dtype=np.float32)

    for k, i in enumerate(order):
        i = int(i)
        if 0 <= i < 4:
            rank[i] = k / 4.

    retries = f32(retries).reshape(4)

    return np.stack([
        rank,
        retries / 3.,
        np.full(4, float(total)/10., np.float32),
    ], axis=-1)


def geometry_edges(node):

    # Coordinates are in units of 0.1 m.
    # node[14:20] is the estimated AABB.
    bounds = node[...,14:20].reshape(
        *node.shape[:-1],2,3
    )

    lo = bounds[...,0,:]
    hi = bounds[...,1,:]

    # Directed edge: i supports j.
    gap = lo[...,None,:,2] - hi[...,:,None,2]

    overlap = (
        np.minimum(
            hi[...,:,None,:2],
            hi[...,None,:,:2],
        )
        -
        np.maximum(
            lo[...,:,None,:2],
            lo[...,None,:,:2],
        )
    )

    overlap = np.maximum(overlap,0)

    width = np.minimum(
        (hi-lo)[...,:,None,:2],
        (hi-lo)[...,None,:,:2],
    )

    area = np.prod(
        np.clip(
            overlap / np.maximum(width,.01),
            0,1,
        ),
        axis=-1,
    )

    relation = (
        area
        * np.exp(-np.abs(gap)/.15)
        * (1.-np.eye(4,dtype=np.float32))
    )

    return f32(relation)


def common_features(node, context):

    node = f32(node)

    assert node.shape[-2:] == (4,20)
    assert context.shape == node.shape[:-1]+(3,)

    edge = geometry_edges(node)

    features = np.concatenate([
        node,
        edge,
        edge.swapaxes(-1,-2),
        context,
    ],axis=-1)

    assert features.shape[-1] == 31

    return f32(features),edge


def prepare_fine(partition, protocol):

    dataset = v1.Dataset(partition,protocol)

    contexts = []
    commands = []
    offset = 0

    for seed in protocol[partition]:

        for method in v1.METHODS:

            p = (
                FINE / partition / str(seed)
                / f"{method}.npz"
            )

            with np.load(p,allow_pickle=False) as a:

                n = len(a["tick"])

                ctx = np.stack([
                    order_features(
                        a["controller_order"][i],
                        a["controller_object_retries"][i],
                        a["controller_retries"][i],
                    )
                    for i in range(n)
                ])

                q = f32(a["obs_q"])
                qnext = f32(a["command_q_next"])

                np.testing.assert_allclose(
                    qnext[:-1],q[1:],
                    atol=1e-6,rtol=0,
                )

                np.testing.assert_array_equal(
                    q,
                    dataset.data["q"][
                        offset:offset+n
                    ].numpy(),
                )

                contexts.append(ctx)
                commands.append(qnext)

                offset += n

    assert offset == len(dataset.data["node"])

    node = dataset.data["node"].numpy()

    # First 20 entries contain the common
    # observation fields used by both datasets.
    assert node.shape[-1] == 31

    node,edge = common_features(
        node[...,:20],
        np.concatenate(contexts),
    )

    dataset.data["node"] = torch.from_numpy(node)
    dataset.data["obs_edge"] = torch.from_numpy(edge)

    dataset.data["qnext"] = torch.from_numpy(
        np.concatenate(commands)
    )

    return dataset


def fine_batch(dataset, starts, stats):

    initial,actions,targets = dataset.batch(
        starts,stats
    )

    ix = (
        torch.as_tensor(starts)[:,None]
        + torch.arange(H)
    )

    # These are commanded states, deterministically
    # generated from the executed action blocks.
    # The collector verified command integration.
    # They are not measured future robot states.
    qs = dataset.data["qnext"][ix].to(DEVICE)

    mean,std = stats["q"]

    qs = (qs-mean)/std

    return initial,actions,targets,qs


def macro_obs(b):

    f = b["filter"]

    x = f32(f["x"])
    p = f32(f["p"])
    v = f32(f["v"])
    size = f32(f["size"])

    bounds = f32(b["bounds"]).reshape(4,6)/.1

    assert x.shape == p.shape == v.shape == size.shape == (4,3)

    hist = f32(b["history"])

    assert hist.shape == (8,4,164)

    node = np.concatenate([
        x,p,v,size,
        f32(b["visible"]).reshape(4,1),
        f32(b["ages"]).reshape(4,1),
        bounds,
    ],axis=-1)

    ctx = order_features(
        b["order"],
        b["object_retries"],
        b["retries"],
    )

    node,edge = common_features(
        node,ctx
    )

    result = {
        "hist":hist,
        "node":node,
        "obsx":x,
        "obs_edge":edge,
        "q":f32(f["q"]).reshape(25),
        "time":f32([
            max(0,b["remaining"])/1795.
        ]),
    }

    assert all(
        np.isfinite(a).all()
        for a in result.values()
    )

    return result


def goal_features(goal):

    target = int(goal["object"])
    assert 0 <= target < 4

    order = np.ones(4,dtype=np.float32)

    for k,i in enumerate(goal["execution_order"]):
        i = int(i)
        if 0 <= i < 4:
            order[i] = k/4.

    u = np.concatenate([
        f32(goal["source"]).reshape(3)/.1,
        f32(goal["goal_xy"]).reshape(2)/.1,
        f32(goal["center"]).reshape(3)/.1,
        f32(goal["open"]).reshape(22),
        f32(goal["closed"]).reshape(22),
        f32([goal["clearance"]])/.1,
        f32([goal["support_height"]])/.1,
        order,
    ])

    assert u.shape == (58,)
    assert np.isfinite(u).all()

    return target,u


def identity(transition):

    import itertools

    est = f32(transition["initial"]["xyz"])

    physical = f32(
        transition["physical_initial"]
        ["fields"]["object_pose"]
    )[:,:3]

    assert est.shape == physical.shape == (4,3)

    options = []

    for perm in itertools.permutations(range(4)):

        err = np.linalg.norm(
            est-physical[list(perm)],axis=-1
        )

        options.append((
            float(err.sum()),perm,err
        ))

    options.sort(key=lambda x:x[0])

    best,second = options[:2]

    valid = (
        best[2].max() <= .04
        and second[0]-best[0] >= .04
    )

    return np.asarray(best[1]),bool(valid)


def physical_targets(record,perm):

    p = record["fields"]

    xyz = f32(p["object_pose"])[perm,:3]/.1

    edge = f32(
        p["object_support"]
    )[perm][:,perm]

    contacts = np.stack([
        np.asarray(p[key]).reshape(
            4,-1
        ).astype(bool).any(-1)[perm]
        for key in (
            "object_hand_contacts",
            "object_table_support",
            "object_ground_contacts",
        )
    ],axis=-1).astype(np.float32)

    return xyz,edge,contacts


class MacroDataset:

    def __init__(self,seeds,options,partition):

        self.rows = []
        self.groups = []
        self.partition = partition

        unmatched = Counter()
        uncertain = 0

        for seed in seeds:

            candidates = defaultdict(list)

            for variant in options:

                path = MACRO / f"{seed}_{variant}.json"

                assert path.is_file(),path

                episode = read(path)

                assert int(episode["seed"]) == seed

                records = episode["macro_transitions"]
                assert records

                # Establish physical label correspondence
                # once, at the beginning of the trajectory.
                first = records[0]

                if first.get("physical_initial"):
                    perm,valid = identity(first)
                else:
                    perm,valid = np.arange(4),False

                uncertain += int(not valid)

                for r in records:

                    o = macro_obs(r["initial"])

                    target,u = goal_features(r["goal"])

                    available = bool(
                        r["successor_available"]
                        and r.get("successor")
                    )

                    successor = (
                        macro_obs(r["successor"])
                        if available else o
                    )

                    physical_available = bool(
                        valid
                        and r["physical_successor_available"]
                        and r.get("physical_successor")
                    )

                    if physical_available:

                        x,edge,contacts = physical_targets(
                            r["physical_successor"],
                            perm,
                        )

                    else:

                        x = np.zeros((4,3),np.float32)
                        edge = np.zeros((4,4),np.float32)
                        contacts = np.zeros((4,3),np.float32)

                    # No missing endpoint is treated
                    # as a real zero-position outcome.

                    row = {
                        "seed":seed,
                        "variant":variant,
                        "initial":o,
                        "successor":successor,
                        "target":target,
                        "u":u,
                        "available":available,
                        "physical_available":physical_available,
                        "x":x,
                        "edge":edge,
                        "contacts":contacts,
                        "duration":float(
                            r["duration_ticks"]
                        )/1795.,
                        "initial_count":int(r["initial_count"]),
                        "count":int(r["endpoint_count"]),
                        "local_peak":int(r["local_peak"]),
                        "episode_peak":int(r["episode_peak"]),
                        "episode_final":int(r["episode_final"]),
                        "step":int(r["start_step"]),
                        "physical_initial":r.get(
                            "physical_initial"
                        ),
                    }

                    assert row["duration"] >= 0

                    for key in (
                        "initial_count","count",
                        "local_peak","episode_peak",
                        "episode_final",
                    ):
                        assert 0 <= row[key] <= 4,key

                    idx = len(self.rows)
                    self.rows.append(row)

                    if r.get("matched_foundation"):

                        candidates[
                            int(r["boundary_index"])
                        ].append(idx)

            for boundary,ids in candidates.items():

                by_variant = {
                    self.rows[i]["variant"]:i
                    for i in ids
                }

                if (
                    len(ids) != len(options)
                    or set(by_variant) != set(options)
                ):

                    unmatched["incomplete_group"] += 1
                    continue

                ids = [by_variant[v] for v in options]

                ref = self.rows[ids[0]]

                identical = True

                for i in ids[1:]:

                    other = self.rows[i]

                    if other["step"] != ref["step"]:
                        identical = False

                    for key in ref["initial"]:

                        if not np.allclose(
                            ref["initial"][key],
                            other["initial"][key],
                            atol=1e-6,rtol=0,
                        ):

                            identical = False

                    if (
                        ref["physical_initial"] is None
                        or other["physical_initial"] is None
                        or ref["physical_initial"]
                        != other["physical_initial"]
                    ):

                        identical = False

                if not identical:

                    unmatched["different_initial_state"] += 1
                    continue

                if len({
                    self.rows[i]["target"]
                    for i in ids
                }) < 2:

                    unmatched["same_target"] += 1
                    continue

                self.groups.append(ids)

        self.groups = np.asarray(
            self.groups,dtype=np.int64
        ).reshape(-1,len(options))

        print(
            "[MACRO DATA]",partition,
            "scenes",len(seeds),
            "rows",len(self.rows),
            "matched_groups",len(self.groups),
            "uncertain_identity_episodes",uncertain,
            "excluded_groups",dict(unmatched),
            "physical_targets",sum(
                r["physical_available"]
                for r in self.rows
            ),
            flush=True,
        )

    def batch(self,indices,stats):

        rows = [
            self.rows[int(i)]
            for i in indices
        ]

        def observations(key):

            out = {}

            for k in rows[0][key]:

                x = torch.as_tensor(
                    np.stack([
                        r[key][k] for r in rows
                    ]),
                    dtype=torch.float32,
                    device=DEVICE,
                )

                if k in stats:
                    mean,std = stats[k]
                    x = (x-mean)/std

                out[k] = x

            return out

        result = {
            "initial":observations("initial"),
            "successor":observations("successor"),
        }

        for key in (
            "target","u","available",
            "physical_available",
            "x","edge","contacts",
            "duration","initial_count",
            "count","local_peak",
            "episode_peak","episode_final",
        ):

            result[key] = torch.as_tensor(
                np.stack([
                    r[key] for r in rows
                ]),
                device=DEVICE,
            )

        for key in (
            "u","x","edge","contacts","duration"
        ):
            result[key] = result[key].float()

        return result


class MultiscaleContactWM(v1.ContactWM):

    def __init__(self,mode):

        super().__init__(mode,31)

        self.goal_encoder = mlp(58+D,D)

        self.target_action = mlp(D,D)

        self.command_encoder = mlp(25,D)

        self.scale_embedding = nn.Parameter(
            torch.randn(2,D)*.01
        )

        self.duration_head = mlp(
            3*D+G,1
        )

        self.macro_outcome = mlp(
            3*D+G+1,15
        )

        self.command_head = mlp(D,25)

    def scene_summary(self,state):

        n,hand,e,c,g,x,time = state

        return torch.cat([
            n.mean(1),
            hand,
            c.mean(1),
            g,
        ],-1)

    def advance(self,state,a,duration,target_mask=None):

        n,hand,e,c,g,x,time = state
        b = len(n)

        dx = x[:,None,:,:]-x[:,:,None,:]

        node_action = v1.spread(a)

        if target_mask is not None:

            node_action = (
                node_action
                + target_mask[...,None]
                * v1.spread(
                    self.target_action(a)
                )
            )

        # The same recurrent transition cells
        # handle both kinds of actions.

        if self.relational:

            edge_input = torch.cat([
                v1.pair_nodes(n),
                dx,
                v1.edge_spread(a),
                v1.edge_spread(hand),
                v1.edge_spread(g),
            ],-1)

            e = self.edge_transition(
                edge_input.reshape(b*16,-1),
                e.reshape(b*16,E),
            ).reshape(b,4,4,E)

            neighbor = n[:,None,:,:].expand(
                -1,4,-1,-1
            )

            messages = self.message(
                torch.cat([neighbor,e],-1)
            )

            mask = (
                1.-torch.eye(
                    4,device=n.device
                )
            )[None,:,:,None]

            message = (
                messages*mask
            ).sum(2)/3.

        else:

            message = v1.spread(
                self.flat_context(n.mean(1))
            )

        if self.hierarchical:

            assembly_context = torch.einsum(
                "bik,bkd->bid",
                self.memberships(n),
                c,
            )

        else:

            assembly_context = torch.zeros_like(n)

        hand = self.hand_transition(
            torch.cat([a,n.mean(1),g],-1),
            hand,
        )

        node_input = torch.cat([
            v1.spread(hand),
            node_action,
            message,
            assembly_context,
            v1.spread(g),
            x,
        ],-1)

        n = self.object_transition(
            node_input.reshape(b*4,-1),
            n.reshape(b*4,D),
        ).reshape(b,4,D)

        x = x + self.motion(n)

        time = (time-duration).clamp_min(0.)

        if self.hierarchical:

            pooled,ep,mass,_ = self.pool(n,e)

            assembly_input = torch.cat([
                pooled,
                ep,
                hand[:,None,:].expand(-1,2,-1),
                a[:,None,:].expand(-1,2,-1),
                g[:,None,:].expand(-1,2,-1),
                mass,
            ],-1)

            c = self.assembly_transition(
                assembly_input.reshape(b*2,-1),
                c.reshape(b*2,D),
            ).reshape(b,2,D)

            g = self.global_transition(
                torch.cat([
                    c.flatten(1),
                    n.mean(1),
                    hand,
                    a,
                    time,
                ],-1),
                g,
            )

        return n,hand,e,c,g,x,time

    def motor_step(self,state,action,qnext):

        time = state[-1]

        if self.masked:

            action = torch.zeros_like(action)

            # Do not leak the proposed action
            # through its integrated command state.
            qnext = torch.zeros_like(qnext)

        a = self.action_encoder(
            torch.cat([
                action.flatten(1),
                time,
            ],-1)
        )

        a = (
            a+self.command_encoder(qnext)
            +self.scale_embedding[0]
        )

        return self.advance(
            state,a,
            torch.full_like(time,5./1795.),
        )

    def rollout(self,initial,actions,qs):

        state = self.encode(initial)

        out = [self.decode(state)]

        commands = []

        for k in range(actions.shape[1]):

            state = self.motor_step(
                state,actions[:,k],qs[:,k]
            )

            out.append(self.decode(state))

            commands.append(
                self.command_head(state[1])
            )

        predictions = {
            k:torch.stack([
                r[k] for r in out
            ],dim=1)
            for k in out[0]
        }

        predictions["command"] = torch.stack(
            commands,dim=1
        )

        return predictions

    def macro_step(self,state,u,target):

        n,hand,e,c,g,x,time = state

        selected = n[
            torch.arange(len(n),device=n.device),
            target,
        ]

        mask = F.one_hot(
            target,num_classes=4
        ).float()

        if self.masked:

            u = torch.zeros_like(u)
            selected = torch.zeros_like(selected)
            mask = torch.zeros_like(mask)

        a = (
            self.goal_encoder(
                torch.cat([u,selected],-1)
            )
            +self.scale_embedding[1]
        )

        # Predict duration before predicting
        # the successor. Never use the recorded
        # duration as an input.

        summary = self.scene_summary(state)

        duration = self.duration_head(
            torch.cat([
                summary[:,:2*D],
                a,
                summary[:,3*D:],
            ],-1)
        ).sigmoid()

        successor = self.advance(
            state,a,duration,mask
        )

        return successor,duration

    def macro_rollout(self,o,u,target):

        initial = self.encode(o)

        state,duration = self.macro_step(
            initial,u,target
        )

        p = self.decode(state)

        outcome = self.macro_outcome(
            torch.cat([
                self.scene_summary(state),
                state[-1],
            ],-1)
        )

        p.update({
            "local_peak":outcome[:,:5],
            "episode_peak":outcome[:,5:10],
            "episode_final":outcome[:,10:15],
            "duration":duration.squeeze(-1),
            "command":self.command_head(state[1]),
            "initial_count":self.decode(initial)["count"],
        })

        return p,state


def macro_loss(model,b):

    p,state = model.macro_rollout(
        b["initial"],b["u"],b["target"]
    )

    loss = (
        F.cross_entropy(
            p["initial_count"],b["initial_count"]
        )
        + F.cross_entropy(
            p["count"],b["count"]
        )
        + F.cross_entropy(
            p["local_peak"],b["local_peak"]
        )
        + 2.*F.cross_entropy(
            p["episode_peak"],b["episode_peak"]
        )
        + .5*F.cross_entropy(
            p["episode_final"],b["episode_final"]
        )
        + 4.*F.smooth_l1_loss(
            p["duration"],b["duration"],beta=.05
        )
    )

    m = b["physical_available"].bool()

    if m.any():

        off = ~torch.eye(
            4,dtype=torch.bool,device=DEVICE
        )

        loss = loss + (
            4.*F.smooth_l1_loss(
                p["x"][m],b["x"][m],beta=.1
            )
            + F.binary_cross_entropy_with_logits(
                p["edge"][m][:,off],
                b["edge"][m][:,off],
            )
            + F.binary_cross_entropy_with_logits(
                p["contacts"][m],
                b["contacts"][m],
            )
        )

    m = b["available"].bool()

    if m.any():

        with torch.no_grad():

            target_state = model.encode(
                b["successor"]
            )

        # Shared latent-space successor supervision.
        # Missing successors are masked.

        consistency = sum(
            F.smooth_l1_loss(
                state[k][m],
                target_state[k][m],
            )
            for k in (0,1,2,3,4)
        )

        loss = loss + (
            .25*consistency
            + .25*F.smooth_l1_loss(
                p["command"][m],
                b["successor"]["q"][m],
            )
        )

    return loss


def matched_macro_loss(model,b,k):

    p,_ = model.macro_rollout(
        b["initial"],b["u"],b["target"]
    )

    loss = p["duration"].new_zeros(())

    for name in (
        "episode_peak","count","local_peak"
    ):

        prediction = expected(
            p[name]
        ).reshape(-1,k)

        actual = b[name].float().reshape(-1,k)

        pd = (
            prediction[:,:,None]
            - prediction[:,None,:]
        )

        td = (
            actual[:,:,None]
            - actual[:,None,:]
        )

        loss = loss + F.smooth_l1_loss(
            pd,td
        )

    return loss


@torch.no_grad()
def evaluate_macro(model,dataset,stats):

    model.eval()

    predictions = defaultdict(list)

    for start in range(0,len(dataset.rows),64):

        ids = np.arange(
            start,min(start+64,len(dataset.rows))
        )

        b = dataset.batch(ids,stats)

        p,_ = model.macro_rollout(
            b["initial"],b["u"],b["target"]
        )

        for name in (
            "count","local_peak",
            "episode_peak","episode_final",
        ):

            predictions[name].extend(
                expected(p[name]).cpu().tolist()
            )

        predictions["duration"].extend(
            p["duration"].cpu().tolist()
        )

    metrics = {}

    for name,values in predictions.items():

        pred = f32(values)

        actual = f32([
            r[name] for r in dataset.rows
        ])

        mae = float(
            np.abs(pred-actual).mean()
        )

        if name == "duration":
            mae *= 1795.

        metrics[name+"_mae"] = mae

    if len(dataset.groups):

        p = f32(
            predictions["episode_peak"]
        )[dataset.groups]

        y = np.asarray([
            r["episode_peak"]
            for r in dataset.rows
        ])[dataset.groups]

        chosen = p.argmax(1)

        selected = y[
            np.arange(len(y)),chosen
        ]

        baseline = y[:,0]
        oracle = y.max(1)

        tri = np.triu_indices(
            y.shape[1],k=1
        )

        pd = p[:,tri[0]]-p[:,tri[1]]
        td = y[:,tri[0]]-y[:,tri[1]]

        informative = td != 0

        correct = np.where(
            np.abs(pd)<1e-6,
            .5,
            (pd*td>0).astype(float),
        )

        metrics["matched_planning"] = {
            "groups":len(y),
            "informative_groups":int(
                (y.max(1)!=y.min(1)).sum()
            ),
            "informative_pairs":int(
                informative.sum()
            ),
            "pairwise_accuracy":(
                float(correct[informative].mean())
                if informative.any() else None
            ),
            "reference_peak":float(baseline.mean()),
            "selected_peak":float(selected.mean()),
            "oracle_peak":float(oracle.mean()),
            "gain":float(
                (selected-baseline).mean()
            ),
            "wins":int((selected>baseline).sum()),
            "losses":int((selected<baseline).sum()),
            "choice_histogram":np.bincount(
                chosen,minlength=y.shape[1]
            ).tolist(),
        }

    return metrics


@torch.no_grad()
def evaluate_fine(model,dataset,stats):

    model.eval()

    rng = np.random.default_rng(12345)

    starts = rng.choice(
        dataset.starts,
        min(768,len(dataset.starts)),
        replace=False,
    )

    result = defaultdict(list)

    for i in range(0,len(starts),BATCH):

        o,a,y,q = fine_batch(
            dataset,starts[i:i+BATCH],stats
        )

        p = model.rollout(o,a,q)

        for h in (1,4,8,16):

            pos = torch.linalg.vector_norm(
                p["x"][:,h]-y["x"][:,h],
                dim=-1,
            )*100

            count = (
                expected(p["count"][:,h])
                - y["count"][:,h]
            ).abs()

            result[f"position_mm_h{h}"].extend(
                pos.cpu().flatten().tolist()
            )

            result[f"count_mae_h{h}"].extend(
                count.cpu().tolist()
            )

    metrics = {
        key:float(np.mean(value))
        for key,value in result.items()
    }

    if len(dataset.pairs):

        o,a,y,q = fine_batch(
            dataset,
            dataset.pairs.reshape(-1),
            stats,
        )

        p = model.rollout(o,a,q)

        for h in (1,4,8,16):

            pd = v1.pair_delta(p["x"][:,h])
            td = v1.pair_delta(y["x"][:,h])

            metrics[f"cf_position_mm_h{h}"] = float(
                torch.linalg.vector_norm(
                    pd-td,dim=-1
                ).mean()*100
            )

            metrics[f"zero_effect_mm_h{h}"] = float(
                torch.linalg.vector_norm(
                    td,dim=-1
                ).mean()*100
            )

    return metrics


def selftest(model,ft,mt,stats):

    o,a,y,q = fine_batch(
        ft,ft.starts[:2],stats
    )

    p = model.rollout(o,a,q)

    assert p["x"].shape == (2,H+1,4,3)

    b = mt.batch(
        np.arange(2),stats
    )

    r,s = model.macro_rollout(
        b["initial"],b["u"],b["target"]
    )

    assert r["x"].shape == (2,4,3)
    assert r["episode_peak"].shape == (2,5)

    loss = (
        v1.dynamics_loss(p,y)
        + macro_loss(model,b)
    )

    assert torch.isfinite(loss)
    loss.backward()

    if model.hierarchical:

        for module in (
            model.object_transition,
            model.edge_transition,
            model.assembly_transition,
            model.global_transition,
            model.goal_encoder,
        ):

            assert any(
                w.grad is not None
                and w.grad.abs().sum()>0
                for w in module.parameters()
            )

    if model.masked:

        with torch.no_grad():

            p2 = model.rollout(o,-a,-q)

            for key in p:

                torch.testing.assert_close(
                    p[key],p2[key],atol=0,rtol=0
                )

            r2,_ = model.macro_rollout(
                b["initial"],
                -b["u"],
                (b["target"]+1)%4,
            )

            for key in r:

                torch.testing.assert_close(
                    r[key],r2[key],atol=0,rtol=0
                )

    model.zero_grad(set_to_none=True)

    print("[PASS SELFTEST]",model.mode,flush=True)


def train(mode,ft,fv,mt,mv,stats):

    torch.manual_seed(SEED)

    rng = np.random.default_rng(SEED)

    model = MultiscaleContactWM(mode).to(DEVICE)

    selftest(model,ft,mt,stats)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    history = []

    for epoch in range(1,EPOCHS+1):

        model.train()

        logs = []

        for step in range(UPDATES):

            ids = rng.choice(
                ft.starts,BATCH,replace=True
            )

            if len(ft.events):

                n = BATCH//3

                ids[:n] = rng.choice(
                    ft.events,n,replace=True
                )

            o,a,y,q = fine_batch(
                ft,ids,stats
            )

            p = model.rollout(o,a,q)

            fine_loss = v1.dynamics_loss(p,y)

            if not model.masked:

                fine_loss = (
                    fine_loss
                    + .25*F.smooth_l1_loss(
                        p["command"],q
                    )
                )

            ids = rng.integers(
                len(mt.rows),size=2*BATCH
            )

            b = mt.batch(ids,stats)

            coarse_loss = macro_loss(model,b)

            loss = fine_loss + coarse_loss

            cf = loss.new_zeros(())

            if step%4==0 and len(ft.pairs):

                ids = rng.choice(
                    len(ft.pairs),
                    min(2,len(ft.pairs)),
                    replace=False,
                )

                o,a,y,q = fine_batch(
                    ft,ft.pairs[ids].reshape(-1),stats
                )

                cf = cf + v1.counterfactual_loss(
                    model.rollout(o,a,q),y
                )

            if len(mt.groups):

                ids = rng.choice(
                    len(mt.groups),
                    min(4,len(mt.groups)),
                    replace=False,
                )

                groups = mt.groups[ids]

                b = mt.batch(
                    groups.reshape(-1),stats
                )

                cf = cf + matched_macro_loss(
                    model,b,groups.shape[1]
                )

            loss = loss + cf

            assert torch.isfinite(loss)

            optimizer.zero_grad(set_to_none=True)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),5.
            )

            optimizer.step()

            logs.append([
                float(fine_loss.detach()),
                float(coarse_loss.detach()),
                float(cf.detach()),
            ])

        means = np.mean(logs,axis=0)

        row = {
            "epoch":epoch,
            "fine_loss":float(means[0]),
            "macro_loss":float(means[1]),
            "counterfactual_loss":float(means[2]),
        }

        history.append(row)

        print("[EPOCH]",mode,json.dumps(row),flush=True)

    metrics = {
        "mode":mode,
        "training":history,
        "fine_validation":evaluate_fine(
            model,fv,stats
        ),
        "macro_validation":evaluate_macro(
            model,mv,stats
        ),
        "closed_loop_planning_tested":False,
    }

    path = OUT / f"{mode}.pt"
    temporary = path.with_suffix(".pt.tmp")

    torch.save({
        "mode":mode,
        "state_dict":model.state_dict(),
        "normalization":{
            k:tuple(v.cpu() for v in s)
            for k,s in stats.items()
        },
        "node_dim":31,
        "goal_dim":58,
        "model_version":"multiscale_v2",
    },temporary)

    os.replace(temporary,path)

    metrics["checkpoint_sha256"] = sha(path)

    write(OUT / f"{mode}.json",metrics)

    print(
        "\n[RESULT]",mode,
        json.dumps(metrics,indent=2),
        flush=True,
    )

    return metrics


def main():

    fp = read(FINE / "protocol.json")
    mp = read(MACRO / "protocol.json")

    reserved = set(mp["reserved_seeds"])

    seeds = sorted(mp["training_seeds"])

    assert len(seeds)==72
    assert len(reserved)==24

    fine_seeds = set(
        fp["train"]+fp["validation"]
    )

    assert not set(seeds)&reserved
    assert not fine_seeds&reserved
    assert not fine_seeds&set(seeds)

    # Development split, not the reserved
    # generalization test.

    rng = np.random.default_rng(SEED)

    seeds = rng.permutation(seeds).tolist()

    tr,va = seeds[:54],seeds[54:]

    assert not set(tr)&set(va)

    options = mp["options"]

    assert len(options)==4
    assert options[0]=="priority0"

    OUT.mkdir(parents=True,exist_ok=True)

    config = {
        "macro_train":tr,
        "macro_validation":va,
        "fine_train":fp["train"],
        "fine_validation":fp["validation"],
        "reserved":sorted(reserved),
        "epochs":EPOCHS,
        "updates":UPDATES,
        "batch":BATCH,
        "seed":SEED,
        "script_sha256":sha(Path(__file__)),
        "fine_protocol_sha256":sha(
            FINE / "protocol.json"
        ),
        "macro_protocol_sha256":sha(
            MACRO / "protocol.json"
        ),
    }

    p = OUT / "configuration.json"

    if p.exists():
        assert read(p)==config
    else:
        write(p,config)

    print("[DEVICE]",DEVICE,flush=True)

    ft = prepare_fine("train",fp)
    fv = prepare_fine("validation",fp)

    mt = MacroDataset(tr,options,"train")
    mv = MacroDataset(va,options,"validation")

    assert len(mt.groups)>0,(
        "No verified matched training groups"
    )

    assert len(mv.groups)>0,(
        "No verified matched validation groups"
    )

    stats = v1.get_stats(ft)

    summary = {}

    for mode in MODES:

        model_path = OUT / f"{mode}.pt"
        result_path = OUT / f"{mode}.json"

        if model_path.exists() and result_path.exists():

            result = read(result_path)

            assert sha(model_path)==result[
                "checkpoint_sha256"
            ]

            print("[RESUME]",mode,flush=True)

        else:

            result = train(
                mode,ft,fv,mt,mv,stats
            )

        summary[mode] = {
            "fine_validation":result["fine_validation"],
            "macro_validation":result["macro_validation"],
        }

        write(
            OUT / "partial_summary.json",
            summary,
        )

        if DEVICE.type=="cuda":
            torch.cuda.empty_cache()

    write(OUT / "summary.json",summary)

    print("\n========== MULTISCALE RESULTS ==========")
    print(json.dumps(summary,indent=2))

    print("[PASS] Shared fine/macro transition cells")
    print("[PASS] Scene-disjoint development splits")
    print("[PASS] Matched initial-state verification")
    print("[PASS] Motor and macro action masking")
    print("[PASS] Reserved trajectories unopened")
    print("[STATUS] Offline option ranking only")
    print("[SAVED]",OUT)


if __name__=="__main__":
    main()
