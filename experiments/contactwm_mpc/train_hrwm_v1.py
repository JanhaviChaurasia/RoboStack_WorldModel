import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path("experiments/contactwm_mpc/runs")
DATA = ROOT / "hrwm_full_episode_dataset_v1"
OUT = ROOT / "hrwm_joint_dynamics_v1"

H = 16
HORIZONS = [1, 4, 8, 16]

D = 64
E = 32
G = 128

EPOCHS = int(os.environ.get("HRWM_EPOCHS", "12"))
STEPS = int(os.environ.get("HRWM_STEPS", "48"))
BATCH = int(os.environ.get("HRWM_BATCH", "64"))

SEED = 2026121013

MODES = [
    "flat",
    "relational",
    "hierarchical",
    "hierarchical_masked",
]

METHODS = [
    "nominal",
    "explore_a",
    "explore_b",
]

DEVICE = torch.device(
    os.environ.get(
        "HRWM_DEVICE",
        "cuda" if torch.cuda.is_available() else "cpu",
    )
)

torch.set_num_threads(4)


def read(p):
    return json.loads(p.read_text())


def write(p, data):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, p)


def sha(p):
    h = hashlib.sha256()

    with p.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def f32(a):
    return np.asarray(a, dtype=np.float32)


def binary_object(a, n):
    return np.asarray(a).reshape(
        n, 4, -1
    ).astype(bool).any(-1).astype(np.float32)


class Dataset:

    def __init__(self, partition, protocol):

        self.partition = partition

        chunks = {}
        starts = []
        events = []
        pairs = []
        episode_meta = []
        offset = 0

        for seed in protocol[partition]:

            directory = DATA / partition / str(seed)

            group = read(directory / "group.json")

            assert group["verified"]
            assert group["seed"] == seed

            anchors = []

            for method in METHODS:

                meta = read(
                    directory / f"{method}.json"
                )

                path = directory / f"{method}.npz"

                assert sha(path) == meta["npz_sha256"]
                assert meta["executed_actions_verified"]
                assert meta["official_episode_score_verified"]

                identity = meta["identity"]

                assert identity[
                    "geometrically_confident"
                ]

                perm = np.asarray(
                    identity["estimated_to_physical"],
                    dtype=int,
                )

                assert sorted(perm.tolist()) == list(
                    range(4)
                )

                with np.load(
                    path, allow_pickle=False
                ) as a:

                    ticks = a["tick"]
                    n = len(ticks)

                    assert n > H
                    assert np.all(np.diff(ticks) == 5)

                    hist = f32(a["obs_history"])
                    obsx = f32(a["obs_x"])

                    assert hist.shape == (
                        n, 8, 4, 164
                    )

                    assert obsx.shape == (n, 4, 3)

                    obs_edge = f32(
                        a["obs_object_support"]
                    )

                    assert obs_edge.shape == (
                        n, 4, 4
                    )

                    obs_node = np.concatenate([
                        obsx,
                        f32(a["obs_p"]).reshape(n,4,-1),
                        f32(a["obs_v"]).reshape(n,4,-1),
                        f32(a["obs_size"]).reshape(n,4,-1),

                        f32(a["obs_visible"]).reshape(
                            n,4,-1
                        ),

                        f32(a["obs_ages"]).reshape(
                            n,4,-1
                        ),

                        f32(
                            a["obs_object_bounds"]
                        ).reshape(n,4,-1) / .1,

                        obs_edge,
                        obs_edge.transpose(0,2,1),

                        binary_object(
                            a["obs_object_hand_contacts"],n
                        )[...,None],

                        binary_object(
                            a["obs_object_table_support"],n
                        )[...,None],

                        binary_object(
                            a["obs_object_ground_contacts"],n
                        )[...,None],

                    ], axis=-1)

                    pose = f32(
                        a["label_object_pose"]
                    )[:,perm]

                    x = pose[...,:3] / .1

                    edge = f32(
                        a["label_object_support"]
                    )[:,perm][:,:,perm]

                    contacts = np.stack([
                        binary_object(
                            a["label_object_hand_contacts"],n
                        )[:,perm],

                        binary_object(
                            a["label_object_table_support"],n
                        )[:,perm],

                        binary_object(
                            a["label_object_ground_contacts"],n
                        )[:,perm],

                    ], axis=-1)

                    member = f32(
                        a["label_support_proxy"]
                    )[:,perm]

                    count = a[
                        "label_current_count"
                    ].astype(np.int64)

                    peak = a[
                        "label_running_peak"
                    ].astype(np.int64)

                    reward = a[
                        "label_peak_reward"
                    ].astype(np.int64)

                    # Return under the behavior
                    # policy that generated this episode.
                    #
                    # Never use it as an input.

                    value = f32(
                        int(meta["peak"]) - peak
                    ) / 4.

                    action = f32(
                        a["action_block"]
                    )

                    q = f32(a["obs_q"])

                    time = f32(
                        a["remaining_ticks"]
                    ).reshape(n,1) / 1795.

                    assert action.shape == (n,5,25)
                    assert q.shape == (n,25)
                    assert edge.shape == (n,4,4)
                    assert member.shape == (n,4)

                    for label in (count,peak,reward):

                        assert label.shape == (n,)
                        assert label.min() >= 0
                        assert label.max() <= 4

                    assert value.min() >= 0
                    assert value.max() <= 1

                    assert np.all(
                        np.diff(peak) >= 0
                    )

                    np.testing.assert_array_equal(
                        peak[1:] - peak[:-1],
                        reward[:-1],
                    )

                    actual = a["executed_actions"]

                    np.testing.assert_array_equal(
                        actual[
                            ticks[:,None]
                            + np.arange(5)[None,:]
                        ],
                        action,
                    )

                    fields = {
                        "hist": hist,
                        "node": obs_node,
                        "obsx": obsx,
                        "obs_edge": obs_edge,
                        "q": q,
                        "time": time,
                        "action": action,
                        "x": x,
                        "edge": edge,
                        "contacts": contacts,
                        "member": member,
                        "count": count,
                        "peak": peak,
                        "reward": reward,
                        "value": value,
                    }

                    for k, v in fields.items():

                        if v.dtype.kind == "f":
                            assert np.isfinite(v).all(), k

                        chunks.setdefault(
                            k, []
                        ).append(v)

                    local = np.arange(n-H)

                    starts.extend(
                        (offset+local).tolist()
                    )

                    # Training-only sampling aid:
                    # prioritize windows containing
                    # count or support transitions.

                    changed = (
                        (count[1:] != count[:-1])
                        |
                        np.any(
                            edge[1:] != edge[:-1],
                            axis=(1,2),
                        )
                        |
                        np.any(
                            contacts[1:] != contacts[:-1],
                            axis=(1,2),
                        )
                    )

                    cs = np.r_[
                        0, np.cumsum(changed)
                    ]

                    event = (
                        cs[local+H]
                        - cs[local]
                    ) > 0

                    events.extend(
                        (offset+local[event]).tolist()
                    )

                    anchor = meta["anchor_tick"]

                    ix = np.flatnonzero(
                        ticks == anchor
                    )

                    if len(ix) and ix[0]+H < n:
                        anchors.append(
                            offset+int(ix[0])
                        )

                    offset += n

                    episode_meta.append(meta)

            if len(anchors) == 3:
                pairs.append(anchors)

        self.data = {
            k: torch.from_numpy(
                np.concatenate(v, axis=0)
            )
            for k,v in chunks.items()
        }

        self.starts = np.asarray(
            starts, dtype=np.int64
        )

        self.events = np.asarray(
            events, dtype=np.int64
        )

        self.pairs = np.asarray(
            pairs, dtype=np.int64
        ).reshape(-1,3)

        self.meta = episode_meta

        print(
            "[DATASET]", partition,
            "episodes", len(episode_meta),
            "boundaries", offset,
            "windows", len(self.starts),
            "event_windows", len(self.events),
            "matched_groups", len(self.pairs),
            flush=True,
        )

    def batch(self, starts, stats):

        s = torch.as_tensor(
            starts, dtype=torch.long
        )

        ix = s[:,None] + torch.arange(H+1)

        initial = {}

        for k in (
            "hist", "node", "obsx",
            "obs_edge", "q", "time",
        ):

            v = self.data[k][s].to(DEVICE)

            if k in stats:

                mean, std = stats[k]

                v = (v-mean)/std

            initial[k] = v

        actions = self.data[
            "action"
        ][ix[:,:-1]].to(DEVICE)

        targets = {}

        for k in (
            "x", "edge", "contacts",
            "member", "count", "peak",
            "reward", "value",
        ):

            targets[k] = self.data[
                k
            ][ix].to(DEVICE)

        return initial,actions,targets


def get_stats(train):

    stats = {}

    for k, dims in (
        ("hist",(0,1,2)),
        ("node",(0,1)),
        ("q",(0,)),
    ):

        std, mean = torch.std_mean(
            train.data[k],
            dim=dims,
            unbiased=False,
        )

        stats[k] = (
            mean.to(DEVICE),
            std.clamp_min(.01).to(DEVICE),
        )

    return stats


def mlp(i,o,h=128):

    return nn.Sequential(
        nn.Linear(i,h),
        nn.LayerNorm(h),
        nn.SiLU(),
        nn.Linear(h,o),
    )


def pair_nodes(n):

    b,k,d = n.shape

    i = n[:,:,None,:].expand(b,k,k,d)
    j = n[:,None,:,:].expand(b,k,k,d)

    return torch.cat([i,j],dim=-1)


def spread(x):

    return x[:,None,:].expand(-1,4,-1)


def edge_spread(x):

    return x[:,None,None,:].expand(
        -1,4,4,-1
    )


def expected(logits):

    values = torch.arange(
        logits.shape[-1],
        device=logits.device,
        dtype=logits.dtype,
    )

    return (
        logits.softmax(-1)*values
    ).sum(-1)


class ContactWM(nn.Module):

    def __init__(self, mode, node_dim):

        super().__init__()

        self.mode = mode

        self.relational = mode != "flat"

        self.hierarchical = mode.startswith(
            "hierarchical"
        )

        self.masked = mode.endswith("masked")

        self.history_encoder = nn.GRU(
            164,D,batch_first=True
        )

        self.object_encoder = mlp(
            node_dim+D,D
        )

        self.hand_encoder = mlp(25+D,D)

        self.action_encoder = mlp(125+1,D)

        self.edge_encoder = mlp(
            2*D+3+1,E
        )

        self.edge_transition = nn.GRUCell(
            2*D+3+2*D+G,E
        )

        self.message = mlp(D+E,D)

        self.flat_context = mlp(D,D)

        self.edge_pool = mlp(E,D)

        self.membership_head = mlp(D,1)

        self.assembly_encoder = mlp(
            3*D+1,D
        )

        self.assembly_transition = nn.GRUCell(
            4*D+G+1,D
        )

        self.global_encoder = mlp(
            4*D+1,G
        )

        self.global_transition = nn.GRUCell(
            5*D+1,G
        )

        self.hand_transition = nn.GRUCell(
            2*D+G,D
        )

        self.object_transition = nn.GRUCell(
            4*D+G+3,D
        )

        self.initial_position = nn.Linear(D,3)
        self.motion = nn.Linear(D,3)

        nn.init.zeros_(
            self.initial_position.weight
        )

        nn.init.zeros_(
            self.initial_position.bias
        )

        nn.init.normal_(
            self.motion.weight,std=.001
        )

        nn.init.zeros_(self.motion.bias)

        self.contact_head = mlp(D,3)

        self.support_head = mlp(
            2*D+E+3,1
        )

        self.task_head = mlp(
            3*D+G+1,16
        )

    def memberships(self,n):

        p = self.membership_head(
            n
        ).squeeze(-1).sigmoid()

        return torch.stack([p,1-p],dim=-1)

    def pool(self,n,e):

        weights = self.memberships(n)

        pooled = torch.einsum(
            "bik,bid->bkd",weights,n
        )

        mass = weights.sum(1)

        pooled = pooled / mass.clamp_min(
            .1
        )[...,None]

        edge_features = self.edge_pool(
            e.mean((1,2))
        )

        edge_features = edge_features[
            :,None
        ].expand(-1,2,-1)

        return (
            pooled,
            edge_features,
            mass[...,None]/4.,
            weights,
        )

    def encode(self,o):

        b = len(o["node"])

        hist = o["hist"].transpose(
            1,2
        ).reshape(b*4,8,164)

        _,h = self.history_encoder(hist)

        h = h[-1].reshape(b,4,D)

        n = self.object_encoder(
            torch.cat([o["node"],h],-1)
        )

        hand = self.hand_encoder(
            torch.cat([
                o["q"],n.mean(1)
            ],-1)
        )

        x = (
            o["obsx"]
            + self.initial_position(n)
        )

        delta = x[:,None,:,:]-x[:,:,None,:]

        if self.relational:

            e = self.edge_encoder(
                torch.cat([
                    pair_nodes(n),
                    delta,
                    o["obs_edge"][...,None],
                ],-1)
            )

        else:

            e = n.new_zeros(b,4,4,E)

        if self.hierarchical:

            pooled,ep,mass,_ = self.pool(n,e)

            c = self.assembly_encoder(
                torch.cat([
                    pooled,
                    ep,
                    hand[:,None,:].expand(-1,2,-1),
                    mass,
                ],-1)
            )

            g = self.global_encoder(
                torch.cat([
                    c.flatten(1),
                    n.mean(1),
                    hand,
                    o["time"],
                ],-1)
            )

        else:

            c = n.new_zeros(b,2,D)
            g = n.new_zeros(b,G)

        return (
            n,hand,e,c,g,x,o["time"]
        )

    def step(self,state,action):

        n,hand,e,c,g,x,time = state

        b = len(n)

        # Historical commands remain observable.
        # Mask only proposed future actions.

        if self.masked:
            action = torch.zeros_like(action)

        a = self.action_encoder(
            torch.cat([
                action.flatten(1),
                time,
            ],-1)
        )

        dx = x[:,None,:,:]-x[:,:,None,:]

        if self.relational:

            edge_input = torch.cat([
                pair_nodes(n),
                dx,
                edge_spread(a),
                edge_spread(hand),
                edge_spread(g),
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

            message = spread(
                self.flat_context(
                    n.mean(1)
                )
            )

        if self.hierarchical:

            weights = self.memberships(n)

            assembly_context = torch.einsum(
                "bik,bkd->bid",
                weights,c,
            )

        else:

            assembly_context = torch.zeros_like(n)

        hand = self.hand_transition(
            torch.cat([
                a,n.mean(1),g
            ],-1),
            hand,
        )

        node_input = torch.cat([
            spread(hand),
            spread(a),
            message,
            assembly_context,
            spread(g),
            x,
        ],-1)

        n = self.object_transition(
            node_input.reshape(b*4,-1),
            n.reshape(b*4,D),
        ).reshape(b,4,D)

        x = x + self.motion(n)

        time = (
            time-5./1795.
        ).clamp_min(0.)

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

    def decode(self,state):

        n,hand,e,c,g,x,time = state

        dx = x[:,None,:,:]-x[:,:,None,:]

        edge = self.support_head(
            torch.cat([
                pair_nodes(n),
                e,dx,
            ],-1)
        ).squeeze(-1)

        task = self.task_head(
            torch.cat([
                n.mean(1),
                hand,
                c.mean(1),
                g,
                time,
            ],-1)
        )

        return {
            "x": x,
            "edge": edge,
            "contacts": self.contact_head(n),
            "member": self.membership_head(
                n
            ).squeeze(-1),
            "count": task[:,:5],
            "peak": task[:,5:10],
            "reward": task[:,10:15],
            "value": task[:,15].sigmoid(),
        }

    def rollout(self,initial,actions):

        state = self.encode(initial)

        predictions = [self.decode(state)]

        # No posterior resets or true state inputs.
        # Every future state comes from the
        # previous imagined state.

        for k in range(actions.shape[1]):

            state = self.step(
                state,actions[:,k]
            )

            predictions.append(
                self.decode(state)
            )

        return {
            key:torch.stack([
                p[key] for p in predictions
            ],dim=1)
            for key in predictions[0]
        }


def ce(p,y):

    return F.cross_entropy(
        p.reshape(-1,5),
        y.reshape(-1),
    )


def dynamics_loss(p,y):

    offdiag = ~torch.eye(
        4,dtype=torch.bool,device=DEVICE
    )

    loss = {

        "position": F.smooth_l1_loss(
            p["x"],y["x"],beta=.1
        ),

        "support": F.binary_cross_entropy_with_logits(
            p["edge"][...,offdiag],
            y["edge"][...,offdiag],
        ),

        "contacts": F.binary_cross_entropy_with_logits(
            p["contacts"],y["contacts"]
        ),

        "membership": F.binary_cross_entropy_with_logits(
            p["member"],y["member"]
        ),

        "count": ce(
            p["count"],y["count"]
        ),

        "peak": ce(
            p["peak"],y["peak"]
        ),

        # Action at t predicts the reward
        # produced during t -> t+1.

        "reward": ce(
            p["reward"][:,1:],
            y["reward"][:,:-1],
        ),

        "value": F.smooth_l1_loss(
            p["value"],y["value"],beta=.1
        ),
    }

    total = (
        4.*loss["position"]
        + loss["support"]
        + loss["contacts"]
        + loss["membership"]
        + loss["count"]
        + .5*loss["peak"]
        + loss["reward"]
        + 2.*loss["value"]
    )

    return total


def pair_delta(x):

    x = x.reshape(
        -1,3,*x.shape[1:]
    )

    return torch.stack([
        x[:,1]-x[:,0],
        x[:,2]-x[:,0],
        x[:,2]-x[:,1],
    ],dim=1)


def counterfactual_loss(p,y):

    h = HORIZONS

    px = pair_delta(p["x"][:,h])
    tx = pair_delta(y["x"][:,h])

    pe = pair_delta(
        p["edge"][:,h].sigmoid()
    )

    te = pair_delta(y["edge"][:,h])

    pc = pair_delta(
        expected(p["count"][:,h])
    )

    tc = pair_delta(
        y["count"][:,h].float()
    )

    pp = pair_delta(
        expected(p["peak"][:,h])
    )

    tp = pair_delta(
        y["peak"][:,h].float()
    )

    return (
        4.*F.smooth_l1_loss(
            px,tx,beta=.05
        )
        + F.mse_loss(pe,te)
        + F.smooth_l1_loss(
            pc/4.,tc/4.
        )
        + F.smooth_l1_loss(
            pp/4.,tp/4.
        )
    )


@torch.no_grad()
def evaluate(model,data,stats):

    model.eval()

    rng = np.random.default_rng(987123)

    starts = rng.choice(
        data.starts,
        min(1024,len(data.starts)),
        replace=False,
    )

    predictions = []
    targets = []
    initials = []

    for i in range(0,len(starts),BATCH):

        o,a,y = data.batch(
            starts[i:i+BATCH],
            stats,
        )

        p = model.rollout(o,a)

        predictions.append({
            k:v.cpu() for k,v in p.items()
        })

        targets.append({
            k:v.cpu() for k,v in y.items()
        })

        initials.append(
            o["obsx"].cpu()
        )

    p = {
        k:torch.cat([v[k] for v in predictions])
        for k in predictions[0]
    }

    y = {
        k:torch.cat([v[k] for v in targets])
        for k in targets[0]
    }

    x0 = torch.cat(initials)

    metrics = {}

    for h in HORIZONS:

        pos = torch.linalg.vector_norm(
            p["x"][:,h]-y["x"][:,h],dim=-1
        )

        persist = torch.linalg.vector_norm(
            x0-y["x"][:,h],dim=-1
        )

        edge = (
            p["edge"][:,h].sigmoid()>.5
        )

        truth = y["edge"][:,h].bool()

        offdiag = ~torch.eye(
            4,dtype=torch.bool
        )

        edge = edge[:,offdiag]
        truth = truth[:,offdiag]

        tp = int((edge&truth).sum())

        fp = int((edge&~truth).sum())

        fn = int((~edge&truth).sum())

        count = expected(p["count"][:,h])
        peak = expected(p["peak"][:,h])

        count_changed = (
            y["count"][:,h] != y["count"][:,0]
        )

        metrics[str(h)] = {

            "position_mm": float(
                pos.mean()*100
            ),

            "position_persistence_mm": float(
                persist.mean()*100
            ),

            "support_f1": (
                2*tp/max(2*tp+fp+fn,1)
            ),

            "count_mae": float(
                (count-y["count"][:,h]).abs().mean()
            ),

            "peak_mae": float(
                (peak-y["peak"][:,h]).abs().mean()
            ),

            "remaining_peak_value_mae_boxes": float(
                (
                    p["value"][:,h]
                    - y["value"][:,h]
                ).abs().mean()*4.
            ),

            "count_changed_windows": int(
                count_changed.sum()
            ),

            "count_change_direction_accuracy": (
                float(
                    (
                        torch.sign(
                            count[count_changed]
                            -
                            expected(
                                p["count"][
                                    count_changed,0
                                ]
                            )
                        )
                        ==
                        torch.sign(
                            (
                                y["count"][:,h]
                                -y["count"][:,0]
                            )[count_changed]
                        )
                    ).float().mean()
                )
                if count_changed.any()
                else None
            ),
        }

    return metrics


@torch.no_grad()
def evaluate_pairs(model,data,stats):

    model.eval()

    if not len(data.pairs):
        return {}

    o,a,y = data.batch(
        data.pairs.reshape(-1),
        stats,
    )

    p = model.rollout(o,a)

    output = {}

    for h in HORIZONS:

        dx = pair_delta(
            p["x"][:,h]
        )

        tx = pair_delta(
            y["x"][:,h]
        )

        dc = pair_delta(
            expected(p["count"][:,h])
        )

        tc = pair_delta(
            y["count"][:,h].float()
        )

        dp = pair_delta(
            expected(p["peak"][:,h])
        )

        tp = pair_delta(
            y["peak"][:,h].float()
        )

        de = pair_delta(
            p["edge"][:,h].sigmoid()
        )

        te = pair_delta(
            y["edge"][:,h]
        )

        def ranking(pred,target):

            mask = target.abs()>1e-6

            if not mask.any():

                return {
                    "informative_pairs": 0,
                    "accuracy": None,
                }

            pred = pred[mask]
            target = target[mask]

            correct = (
                pred*target>0
            ).float()

            ties = (
                pred.abs()<1e-6
            ).float()

            correct = torch.where(
                ties.bool(),
                torch.full_like(correct,.5),
                correct,
            )

            return {
                "informative_pairs": int(mask.sum()),
                "accuracy": float(correct.mean()),
            }

        output[str(h)] = {

            "independent_scene_groups": len(
                data.pairs
            ),

            "position_effect_error_mm": float(
                torch.linalg.vector_norm(
                    dx-tx,dim=-1
                ).mean()*100
            ),

            "zero_effect_position_error_mm": float(
                torch.linalg.vector_norm(
                    tx,dim=-1
                ).mean()*100
            ),

            "support_effect_mae": float(
                (de-te).abs().mean()
            ),

            "zero_effect_support_mae": float(
                te.abs().mean()
            ),

            "count_effect_mae": float(
                (dc-tc).abs().mean()
            ),

            "zero_effect_count_mae": float(
                tc.abs().mean()
            ),

            "peak_effect_mae": float(
                (dp-tp).abs().mean()
            ),

            "zero_effect_peak_mae": float(
                tp.abs().mean()
            ),

            "count_ranking": ranking(dc,tc),

            "peak_ranking": ranking(dp,tp),
        }

    return output


def selftest(node_dim):

    for mode in MODES:

        model = ContactWM(
            mode,node_dim
        ).to(DEVICE)

        o = {
            "hist":torch.randn(
                2,8,4,164,device=DEVICE
            ),
            "node":torch.randn(
                2,4,node_dim,device=DEVICE
            ),
            "obsx":torch.randn(
                2,4,3,device=DEVICE
            ),
            "obs_edge":torch.zeros(
                2,4,4,device=DEVICE
            ),
            "q":torch.randn(
                2,25,device=DEVICE
            ),
            "time":torch.ones(
                2,1,device=DEVICE
            ),
        }

        a = torch.randn(
            2,4,5,25,device=DEVICE
        ).clamp(-1,1)

        p = model.rollout(o,a)

        assert p["x"].shape == (2,5,4,3)
        assert p["edge"].shape == (2,5,4,4)
        assert p["count"].shape == (2,5,5)

        assert all(
            torch.isfinite(v).all()
            for v in p.values()
        )

        loss = sum(
            v.square().mean()
            for v in p.values()
        )

        loss.backward()

        if model.masked:

            with torch.no_grad():

                q = model.rollout(o,-a)

                for key in p:

                    torch.testing.assert_close(
                        p[key],q[key],
                        atol=0,rtol=0,
                    )

        if model.hierarchical:

            for component in (
                model.edge_transition,
                model.assembly_transition,
                model.global_transition,
                model.object_transition,
            ):

                assert any(
                    v.grad is not None
                    and v.grad.abs().sum()>0
                    for v in component.parameters()
                )

        print(
            "[PASS SELFTEST]",mode,
            flush=True,
        )

        del model


def train_model(mode,train,val,stats):

    torch.manual_seed(SEED)

    rng = np.random.default_rng(SEED)

    node_dim = train.data["node"].shape[-1]

    model = ContactWM(
        mode,node_dim
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    print(
        "\n========== TRAIN ==========",
        mode,
        "parameters",
        sum(
            p.numel()
            for p in model.parameters()
        ),
        flush=True,
    )

    history = []

    for epoch in range(1,EPOCHS+1):

        model.train()

        losses = []
        cf_losses = []

        for update in range(STEPS):

            n_event = (
                BATCH//3
                if len(train.events) else 0
            )

            samples = rng.choice(
                train.starts,
                BATCH-n_event,
                replace=True,
            )

            if n_event:

                samples = np.r_[
                    samples,
                    rng.choice(
                        train.events,
                        n_event,
                        replace=True,
                    ),
                ]

            o,a,y = train.batch(
                samples,stats
            )

            p = model.rollout(o,a)

            loss = dynamics_loss(p,y)

            if (
                update%6==0
                and len(train.pairs)
            ):

                groups = rng.choice(
                    len(train.pairs),
                    min(2,len(train.pairs)),
                    replace=False,
                )

                co,ca,cy = train.batch(
                    train.pairs[
                        groups
                    ].reshape(-1),
                    stats,
                )

                cp = model.rollout(co,ca)

                cf = counterfactual_loss(
                    cp,cy
                )

                loss = loss + cf

                cf_losses.append(
                    float(cf.detach())
                )

            optimizer.zero_grad(
                set_to_none=True
            )

            assert torch.isfinite(loss)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),5.
            )

            optimizer.step()

            losses.append(
                float(loss.detach())
            )

        row = {
            "epoch": epoch,
            "train_loss": float(
                np.mean(losses)
            ),
            "counterfactual_loss": (
                float(np.mean(cf_losses))
                if cf_losses else None
            ),
        }

        history.append(row)

        print(
            "[EPOCH]",mode,
            json.dumps(row),
            flush=True,
        )

    metrics = {

        "mode": mode,

        "parameter_count": sum(
            p.numel()
            for p in model.parameters()
        ),

        "training": history,

        "validation_rollouts":
            evaluate(model,val,stats),

        "train_counterfactual":
            evaluate_pairs(model,train,stats),

        "validation_counterfactual":
            evaluate_pairs(model,val,stats),

        "jointly_trained": True,

        "deterministic_latent_dynamics": True,

        "closed_loop_planner_tested": False,
    }

    path = OUT / f"{mode}.pt"

    temporary = path.with_suffix(".pt.tmp")

    torch.save({
        "mode":mode,
        "node_dim":node_dim,
        "state_dict":model.state_dict(),
        "normalization":{
            k:tuple(v.cpu() for v in s)
            for k,s in stats.items()
        },
        "horizon":H,
        "history_length":8,
        "object_dim":D,
        "edge_dim":E,
        "global_dim":G,
    },temporary)

    os.replace(temporary,path)

    metrics["checkpoint_sha256"] = sha(path)

    write(
        OUT / f"{mode}.json",
        metrics,
    )

    print(
        "\n========== VALIDATION ==========",
        mode,
        json.dumps(metrics,indent=2),
        flush=True,
    )

    return metrics


def main():

    protocol = read(DATA / "protocol.json")

    source_summary = read(
        DATA / "summary.json"
    )

    assert source_summary["completed"]

    tr = set(protocol["train"])
    va = set(protocol["validation"])
    reserved = set(protocol["reserved_seeds"])

    assert len(tr)==24
    assert len(va)==8
    assert not tr&va
    assert not (tr|va)&reserved

    OUT.mkdir(
        parents=True,exist_ok=True
    )

    configuration = {
        "source_protocol_sha256":sha(
            DATA / "protocol.json"
        ),
        "training_script_sha256":sha(
            Path(__file__)
        ),
        "epochs":EPOCHS,
        "steps_per_epoch":STEPS,
        "batch_size":BATCH,
        "horizon":H,
        "seed":SEED,
        "modes":MODES,
    }

    config_path = OUT / "configuration.json"

    if config_path.exists():

        assert read(
            config_path
        ) == configuration, (
            "Existing run configuration differs"
        )

    else:

        write(config_path,configuration)

    print("[DEVICE]",DEVICE,flush=True)

    train = Dataset("train",protocol)
    val = Dataset("validation",protocol)

    assert len(train.meta)==72
    assert len(val.meta)==24

    assert len(train.pairs)>0
    assert len(val.pairs)>0

    stats = get_stats(train)

    selftest(
        train.data["node"].shape[-1]
    )

    summary = {}

    for mode in MODES:

        checkpoint = OUT / f"{mode}.pt"
        metric_path = OUT / f"{mode}.json"

        if (
            checkpoint.exists()
            and metric_path.exists()
        ):

            result = read(metric_path)

            assert sha(checkpoint)==result[
                "checkpoint_sha256"
            ]

            print(
                "[RESUME COMPLETE MODEL]",
                mode,flush=True,
            )

        else:

            result = train_model(
                mode,train,val,stats
            )

        summary[mode] = {
            "parameter_count":
                result["parameter_count"],
            "validation_rollouts":
                result["validation_rollouts"],
            "validation_counterfactual":
                result["validation_counterfactual"],
        }

        write(
            OUT / "partial_summary.json",
            summary,
        )

        if DEVICE.type=="cuda":

            torch.cuda.empty_cache()

    write(
        OUT / "summary.json",
        summary,
    )

    print("\n========== HRWM FINAL COMPARISON ==========")

    print(json.dumps(summary,indent=2))

    print("[PASS] Scene-disjoint training and validation")
    print("[PASS] Reserved trajectories unopened")
    print("[PASS] Observation-derived model inputs")
    print("[PASS] Joint hierarchical dynamics training")
    print("[PASS] Action masking selftest")
    print("[PASS] Autonomous multistep latent rollouts")
    print("[STATUS] No closed-loop planning claim yet")
    print("[SAVED]",OUT)


if __name__=="__main__":
    main()
