"""
Augmented hierarchical ContactWM.

Preserves original structured transition architecture,
contact transition matrices, support graph recurrence,
supervision, recursive loss, and planning objective.

Frozen auxiliary components:
    endpoint position correction
    transition position correction
    endpoint assembly readout

No controller changes or simulator execution.
"""

import json
import math
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import hrwm_branch_compositional_v1 as v
from . import hrwm_structured_contact_v1 as s
from . import hrwm_boundary_belief_correction_v1 as bc
from . import hrwm_assembly_readout_v1 as ar


ROOT = Path("experiments/contactwm_mpc/runs")

BASE = ROOT / "hrwm_structured_contact_v1"
CORR = ROOT / "hrwm_boundary_belief_correction_v1"
READ = ROOT / "hrwm_assembly_readout_v1"
DECISION = ROOT / "hrwm_assembly_decision_v1"

OUT = ROOT / "hrwm_augmented_structured_v1"

DEV = torch.device("cpu")
EPOCHS = 60
WIDTH = 64

MODES = ("augmented", "augmented_masked")

PERMS = torch.as_tensor(
    list(itertools.permutations(range(4))),
    dtype=torch.long
)


def dump(path, obj):
    with path.open("x") as f:
        json.dump(
            obj, f,
            indent=2,
            allow_nan=False
        )


def manifest():

    protected = {}

    for directory in (
        BASE, CORR, READ, DECISION
    ):

        for p in directory.iterdir():

            if p.is_file():
                protected[str(p)] = v.sha(p)

        protocol = directory / "protocol.json"

        if protocol.exists():

            previous = v.read(protocol)

            for path, expected in previous.get(
                "source_hashes", {}
            ).items():

                assert v.sha(path) == expected, path

                protected[path] = expected

    for module in (v,s,bc,ar):

        p = Path(module.__file__)
        protected[str(p)] = v.sha(p)

    return protected


def verify_manifest(protected):

    for path, expected in protected.items():

        assert v.sha(path) == expected, path


def freeze(model):

    model.eval()

    for p in model.parameters():
        p.requires_grad_(False)

    return model


def load_auxiliary(fold, train, held):

    corrections = {}

    for mode in ("endpoint", "transition"):

        ck = torch.load(
            CORR / f"fold{fold}_{mode}.pt",
            map_location=DEV,
            weights_only=True
        )

        assert ck["fold"] == fold
        assert ck["mode"] == mode

        assert set(
            ck["training_seeds"]
        ) == train

        assert set(
            ck["heldout_seeds"]
        ) == held

        model = bc.BoundaryCorrection(
            mode, w=ck["width"]
        ).to(DEV)

        model.load_state_dict(
            ck["state_dict"],
            strict=True
        )

        corrections[mode] = freeze(model)

    ck = torch.load(
        READ / f"fold{fold}_endpoint.pt",
        map_location=DEV,
        weights_only=True
    )

    assert ck["mode"] == "endpoint"
    assert ck["fold"] == fold

    assert set(
        ck["training_seeds"]
    ) == train

    assert set(
        ck["heldout_seeds"]
    ) == held

    readout = ar.AssemblyReadout(
        w=ck["width"]
    ).to(DEV)

    readout.load_state_dict(
        ck["state_dict"],
        strict=True
    )

    return (
        corrections["endpoint"],
        corrections["transition"],
        freeze(readout)
    )


def expand_linear(module, extra):

    """
    Expand the first Linear layer while preserving
    every original parameter exactly.

    New input weights initially equal zero.
    """

    for name, child in module.named_children():

        if isinstance(child, nn.Linear):

            new = nn.Linear(
                child.in_features + extra,
                child.out_features,
                bias=child.bias is not None,
                device=child.weight.device,
                dtype=child.weight.dtype
            )

            with torch.no_grad():

                new.weight.zero_()

                new.weight[
                    :, :child.in_features
                ].copy_(child.weight)

                if child.bias is not None:
                    new.bias.copy_(child.bias)

            setattr(module, name, new)

            return

        if any(
            isinstance(q, nn.Linear)
            for q in child.modules()
        ):

            expand_linear(child, extra)
            return

    raise RuntimeError("Linear layer not found")


class AugmentedModel(s.Model):

    def __init__(
        self, mode,
        endpoint, transition, readout
    ):

        assert mode in MODES

        original = (
            "masked"
            if mode == "augmented_masked"
            else "structured"
        )

        super().__init__(original, w=WIDTH)

        self.research_mode = mode

        # Frozen modules are registered so their
        # state is preserved in the new checkpoint.
        self.endpoint_correction = endpoint
        self.transition_correction = transition
        self.assembly_readout = readout

        expand_linear(self.enc, 6)
        expand_linear(self.scene, 6)

        values = torch.arange(
            5, dtype=torch.float32
        )

        cost = (
            2 * (
                values[:,None] -
                values[None,:]
            ).clamp_min(0)
            + (
                values[None,:] -
                values[:,None]
            ).clamp_min(0)
        )

        self.register_buffer(
            "count_cost", cost
        )

    def train(self, mode=True):

        super().train(mode)

        # Parent .train() must never change the
        # frozen auxiliary inference behavior.
        self.endpoint_correction.eval()
        self.transition_correction.eval()
        self.assembly_readout.eval()

        return self

    @torch.no_grad()
    def auxiliary(
        self, x, g, history=None
    ):

        batch_size = len(x)

        dummy = torch.zeros(
            batch_size,
            dtype=torch.long,
            device=x.device
        )

        # Endpoint model ignores previous state
        # and manipulation target by construction.
        endpoint_pos = (
            self.endpoint_correction(
                x,g,x,g,dummy
            )
        )

        pos = endpoint_pos

        if history is not None:

            previous_x, previous_g, previous_a = history

            # For the masked model, the history
            # action is also made invariant.
            #
            # A constant token is used because the
            # frozen transition correction requires
            # a valid categorical action input.
            if self.masked:
                previous_a = torch.zeros_like(
                    previous_a
                )

            pos = self.transition_correction(
                previous_x,
                previous_g,
                x,g,
                previous_a
            )

        # Count readout always receives the same
        # endpoint geometry type used in training.
        probabilities = self.assembly_readout(
            x,g,endpoint_pos
        ).softmax(-1)

        expected_cost = (
            probabilities @ self.count_cost.T
        )

        conservative = (
            expected_cost.argmin(-1)
        )

        # Preserve original zero-count decision.
        # Hard count is an auxiliary feature only.
        stable_count = (
            x[:,:,12] >= .5
        ).sum(-1)

        conservative = torch.where(
            stable_count == 0,
            torch.zeros_like(conservative),
            conservative
        )

        visible = x[:,:,13] >= .5

        assert torch.equal(
            pos[visible],
            x[:,:,:3][visible]
        )

        node_extra = torch.cat([
            pos,
            pos-x[:,:,:3]
        ], -1)

        global_extra = torch.cat([
            probabilities,
            conservative.float()[:,None]/4
        ], -1)

        assert node_extra.shape == (
            batch_size,4,6
        )

        assert global_extra.shape == (
            batch_size,6
        )

        assert torch.isfinite(
            node_extra
        ).all()

        assert torch.isfinite(
            global_extra
        ).all()

        return node_extra, global_extra

    def forward(
        self, x, g, a,
        graph=None,
        history=None
    ):

        node_extra, global_extra = (
            self.auxiliary(
                x,g,history=history
            )
        )

        # Extend exactly the original encoder and
        # scene input. All subsequent operations
        # are inherited from s.Model.forward.
        #
        # Temporary pre-hooks avoid copying the
        # structured dynamics implementation.

        def node_hook(module, inputs):

            assert len(inputs) == 1

            return (
                torch.cat([
                    inputs[0], node_extra
                ], -1),
            )

        def scene_hook(module, inputs):

            assert len(inputs) == 1

            return (
                torch.cat([
                    inputs[0], global_extra
                ], -1),
            )

        hn = self.enc.register_forward_pre_hook(
            node_hook
        )

        hg = self.scene.register_forward_pre_hook(
            scene_hook
        )

        try:

            return super().forward(
                x,g,a,graph=graph
            )

        finally:

            hn.remove()
            hg.remove()


def one(m,b):

    return m(
        b["x"],b["g"],b["a"]
    )


def two(m,b,o,child_action):

    if isinstance(m,AugmentedModel):

        return m(
            o["y"],
            o["z"],
            child_action,
            graph=o["graph"],
            history=(
                b["x"],
                b["g"],
                b["a"]
            )
        )

    return m(
        o["y"],
        o["z"],
        child_action,
        graph=o["graph"]
    )


@torch.no_grad()
def initialization_check(m,records,ids,fold):

    mode = (
        "masked" if m.masked
        else "structured"
    )

    # Reconstruct the original initial model.
    torch.manual_seed(v.SEED + fold)

    reference = s.Model(mode).to(DEV).eval()

    b = v.batch(
        records,
        ids[:16],
        DEV
    )

    a = one(reference,b)
    c = one(m,b)

    for key in a:

        torch.testing.assert_close(
            a[key], c[key],
            atol=2e-6,
            rtol=2e-6
        )

    print(
        "[PASS] Zero-augmentation initialization",
        fold,m.research_mode,
        flush=True
    )


def fit(
    records,seq,pairs,
    train,held,
    mode,fold
):

    endpoint, transition, readout = (
        load_auxiliary(
            fold,train,held
        )
    )

    torch.manual_seed(v.SEED+fold)

    rng = np.random.default_rng(
        v.SEED+fold
    )

    m = AugmentedModel(
        mode,
        endpoint,
        transition,
        readout
    ).to(DEV)

    ids = np.asarray([
        i for i,r in enumerate(records)
        if r["seed"] in train
    ])

    seq = [
        (i,j) for i,j in seq
        if records[i]["seed"] in train
    ]

    groups = [
        group for group in pairs
        if records[group[0]]["seed"] in train
    ]

    assert seq and groups

    initialization_check(
        m,records,ids,fold
    )

    parameters = [
        p for p in m.parameters()
        if p.requires_grad
    ]

    opt = torch.optim.AdamW(
        parameters,
        lr=8e-4,
        weight_decay=1e-3
    )

    for ep in range(EPOCHS):

        m.train()

        logs = []

        for ix in np.array_split(
            rng.permutation(ids),
            math.ceil(len(ids)/64)
        ):

            b = v.batch(
                records,ix,DEV
            )

            o = one(m,b)

            total = s.loss(o,b)

            # Original recursive training.
            ss = [
                seq[k]
                for k in rng.integers(
                    len(seq),
                    size=len(ix)
                )
            ]

            a = v.batch(
                records,
                [i for i,j in ss],
                DEV
            )

            c = v.batch(
                records,
                [j for i,j in ss],
                DEV
            )

            q = one(m,a)

            # No actual successor state enters
            # this recursive prediction.
            rollout = two(
                m,a,q,c["a"]
            )

            total += .5*s.loss(
                rollout,c
            )

            # Original counterfactual training.
            pp = [
                rng.choice(
                    groups[k],2,
                    replace=False
                )
                for k in rng.integers(
                    len(groups),
                    size=len(ix)
                )
            ]

            l = v.batch(
                records,
                [p[0] for p in pp],
                DEV
            )

            r = v.batch(
                records,
                [p[1] for p in pp],
                DEV
            )

            lo = one(m,l)
            ro = one(m,r)

            cf = sum(
                F.smooth_l1_loss(
                    v.expected(lo[key])
                    - v.expected(ro[key]),
                    (l[key]-r[key]).float()
                )
                for key in ("peak","count")
            )

            cf += F.smooth_l1_loss(
                lo["duration"]
                -ro["duration"],
                l["duration"]
                -r["duration"]
            )

            valid = l["valid"]*r["valid"]

            effect = (
                lo["y"][:,:,:3]
                -ro["y"][:,:,:3]
                -l["y"][:,:,:3]
                +r["y"][:,:,:3]
            ).abs().mean((1,2))

            cf += (
                effect*valid
            ).sum()/valid.sum().clamp_min(1)

            total += .5*cf

            assert torch.isfinite(total)

            opt.zero_grad(
                set_to_none=True
            )

            total.backward()

            nn.utils.clip_grad_norm_(
                parameters,5
            )

            opt.step()

            logs.append(
                float(total.detach())
            )

        if ep==0 or (ep+1)%10==0:

            print(
                "[EPOCH]",fold,mode,
                ep+1,
                round(np.mean(logs),6),
                flush=True
            )

    for module in (
        endpoint,transition,readout
    ):

        assert all(
            p.grad is None
            for p in module.parameters()
        )

    print(
        "[PASS] Auxiliary parameters frozen",
        fold,mode,
        flush=True
    )

    return m.eval()


@torch.no_grad()
def predict(
    m,x,g,actions,
    graph=None,
    history=None
):

    if not actions:
        return []

    n = len(actions)

    xx = torch.as_tensor(
        x,dtype=torch.float32,
        device=DEV
    )[None].expand(n,-1,-1)

    gg = torch.as_tensor(
        g,dtype=torch.float32,
        device=DEV
    )[None].expand(n,-1)

    aa = torch.as_tensor(
        actions,dtype=torch.long,
        device=DEV
    )

    ss = (
        None if graph is None
        else torch.as_tensor(
            graph,dtype=torch.float32,
            device=DEV
        )[None].expand(n,-1,-1)
    )

    if isinstance(m,AugmentedModel):

        hh = None

        if history is not None:

            px,pg,pa = history

            hh = (
                torch.as_tensor(
                    px,dtype=torch.float32,
                    device=DEV
                )[None].expand(n,-1,-1),

                torch.as_tensor(
                    pg,dtype=torch.float32,
                    device=DEV
                )[None].expand(n,-1),

                torch.full(
                    (n,),int(pa),
                    dtype=torch.long,
                    device=DEV
                )
            )

        o = m(
            xx,gg,aa,
            graph=ss,
            history=hh
        )

    else:

        o = m(
            xx,gg,aa,graph=ss
        )

    o["peak"] = v.expected(o["peak"])
    o["count"] = v.expected(o["count"])

    results = [
        {
            k:value[i].cpu().numpy()
            for k,value in o.items()
        }
        for i in range(n)
    ]

    if m.masked:

        for other in results[1:]:

            for key in results[0]:

                np.testing.assert_allclose(
                    other[key],
                    results[0][key],
                    atol=1e-5,rtol=1e-6
                )

        # All candidate outputs have passed
        # the numerical invariance check.
        # Canonicalize to the first prediction
        # to prevent roundoff-driven decisions.
        results = [
            {
                key: np.array(value, copy=True)
                for key, value in results[0].items()
            }
            for _ in actions
        ]

    return results


def values(m,x,g,actions,depth):

    predictions = predict(
        m,x,g,actions
    )

    prefix = float(
        x[:,12].sum()
    )

    vals = []
    planned = []

    for action,o in zip(
        actions,predictions
    ):

        best = v.score(
            max(prefix,o["peak"]),
            o["count"],
            o["duration"]
        )

        child = None

        if depth==2:

            aa = v.next_targets(
                o["y"],o["z"]
            )

            if aa:

                qq = predict(
                    m,o["y"],o["z"],
                    aa,
                    graph=o["graph"],
                    history=(x,g,action)
                )

                scores = [
                    v.score(
                        max(
                            prefix,
                            o["peak"],
                            u["peak"]
                        ),
                        u["count"],
                        o["duration"]
                        +u["duration"]
                    )
                    for u in qq
                ]

                k = int(
                    np.argmax(scores)
                )

                best = scores[k]
                child = aa[k]

        vals.append(float(best))
        planned.append(child)

    if m.masked:

        assert np.ptp(vals)<1e-6

    return vals,planned


def choose(m,records,tree,depth):

    roots = sorted(
        r for r,z in tree if z==0
    )

    first = [
        tree[r,0] for r in roots
    ]

    initial = records[
        first[0]["ids"][0]
    ]

    aa = first[0]["candidates"][0]

    assert aa == [
        r["targets"][0] for r in first
    ]

    vals,planned = values(
        m,initial["x"],
        initial["g"],
        aa,depth
    )

    k = s.pick(vals)
    root = roots[k]

    children = sorted(
        j for r,j in tree
        if r==root
    )

    child = children[0]

    if len(children)>1:

        rows = [
            tree[root,j]
            for j in children
        ]

        start = records[
            rows[0]["ids"][1]
        ]

        ca = rows[0]["candidates"][1]

        assert ca == [
            row["targets"][1]
            for row in rows
        ]

        # Observed replanning uses endpoint
        # augmentation, just like the root.
        cv,_ = values(
            m,start["x"],start["g"],
            ca,1
        )

        child = children[
            s.pick(cv)
        ]

    row = tree[root,child]

    matches = [
        j for j in children
        if len(
            tree[root,j]["targets"]
        )>1
        and tree[root,j]["targets"][1]
            == planned[k]
    ]

    open_child = (
        matches[0]
        if matches
        else children[0]
    )

    open_row = tree[root,open_child]

    return dict(
        peak=row["peak"],
        final=row["final"],
        choice=[root,child],
        open_peak=open_row["peak"],
        open_final=open_row["final"],
        unavailable=bool(
            planned[k] is not None
            and not matches
        ),
        root_values=vals,
        predicted_child=planned[k]
    )


def mean_set_error(pred,target):

    targets = target[:,PERMS,:]

    distances = torch.linalg.vector_norm(
        pred[:,None,:,:]-targets,
        dim=-1
    )

    return (
        distances.sum(-1).min(-1).values
        /4*100
    )


@torch.no_grad()
def prediction_diagnostic(
    m,records,seq,pairs,seed
):

    result = {}

    ids = [
        i for i,r in enumerate(records)
        if r["seed"]==seed
    ]

    transitions = [
        (i,j) for i,j in seq
        if records[i]["seed"]==seed
    ]

    def collect(o,b):

        valid = b["valid"]>.5

        pos = torch.linalg.vector_norm(
            o["y"][:,:,:3]
            -b["y"][:,:,:3],
            dim=-1
        ).mean(-1)*100

        physical = mean_set_error(
            o["physical"],
            b["physical"]
        )

        peak = (
            v.expected(o["peak"])
            -b["peak"]
        ).abs()

        count = (
            v.expected(o["count"])
            -b["count"]
        ).abs()

        graph_valid = (
            b["support_valid"]>.5
        )

        mask = (
            1-torch.eye(
                4,device=DEV
            )
        )[None]

        graph_error = (
            (
                o["graph"]
                -b["support_target"]
            ).square()*mask
        ).sum((1,2))/12

        return dict(
            belief_mm=(
                float(pos[valid].mean())
                if valid.any()
                else None
            ),
            physical_set_mm=float(
                physical.mean()
            ),
            peak_mae=float(
                peak.mean()
            ),
            count_mae=float(
                count.mean()
            ),
            graph_brier=(
                float(
                    graph_error[
                        graph_valid
                    ].mean()
                )
                if graph_valid.any()
                else None
            ),
            edges=len(peak)
        )

    b = v.batch(records,ids,DEV)
    o = one(m,b)

    result["one_step"] = collect(
        o,b
    )

    if transitions:

        a = v.batch(
            records,
            [i for i,j in transitions],
            DEV
        )

        c = v.batch(
            records,
            [j for i,j in transitions],
            DEV
        )

        q = one(m,a)

        r = two(
            m,a,q,c["a"]
        )

        result["two_step"] = collect(
            r,c
        )

    else:

        result["two_step"] = None

    # Matched alternatives: compare predicted
    # action effects against observed effects.
    cf = defaultdict(list)

    for group in pairs:

        if records[group[0]]["seed"]!=seed:
            continue

        b = v.batch(
            records,group,DEV
        )

        o = one(m,b)

        for i,j in itertools.combinations(
            range(len(group)),2
        ):

            for key in ("peak","count"):

                predicted = (
                    v.expected(o[key])[i]
                    -v.expected(o[key])[j]
                ).item()

                actual = float(
                    b[key][i]-b[key][j]
                )

                cf[key+"_effect_mae"].append(
                    abs(predicted-actual)
                )

                if abs(actual)>1e-8:

                    rank = (
                        .5 if abs(predicted)<1e-6
                        else float(
                            predicted*actual>0
                        )
                    )

                    cf[key+"_rank"].append(rank)

            if (
                b["valid"][i]>.5
                and b["valid"][j]>.5
            ):

                difference = (
                    o["y"][i,:,:3]
                    -o["y"][j,:,:3]
                    -b["y"][i,:,:3]
                    +b["y"][j,:,:3]
                )

                cf["position_effect_mm"].append(
                    float(
                        torch.linalg.vector_norm(
                            difference,dim=-1
                        ).mean()*100
                    )
                )

    result["counterfactual"] = {
        k:float(np.mean(a))
        for k,a in cf.items()
    }

    return result


def aggregate_diagnostics(rows,mode):

    output = {}

    for section in (
        "one_step",
        "two_step",
        "counterfactual"
    ):

        values = [
            r[mode+"_diagnostic"][section]
            for r in rows
            if r[mode+"_diagnostic"][section]
                is not None
        ]

        keys = sorted({
            k for a in values for k in a
        })

        output[section] = {}

        for key in keys:

            a = [
                r[key]
                for r in values
                if r.get(key) is not None
            ]

            if not a:
                continue

            output[section][key] = dict(
                mean=float(np.mean(a)),
                scenes=len(a)
            )

    return output


def verify_frozen_auxiliary(m,fold):

    for mode,module in (
        ("endpoint",m.endpoint_correction),
        ("transition",m.transition_correction)
    ):

        ck = torch.load(
            CORR/f"fold{fold}_{mode}.pt",
            map_location=DEV,
            weights_only=True
        )

        for key,value in module.state_dict().items():

            assert torch.equal(
                value,
                ck["state_dict"][key]
            ),key

    ck = torch.load(
        READ/f"fold{fold}_endpoint.pt",
        map_location=DEV,
        weights_only=True
    )

    for key,value in (
        m.assembly_readout.state_dict().items()
    ):

        assert torch.equal(
            value,ck["state_dict"][key]
        ),key

    print(
        "[PASS] Auxiliary checkpoint equality",
        fold,m.research_mode,
        flush=True
    )


def main():

    torch.set_num_threads(2)

    resuming = OUT.exists()

    protected = manifest()

    verify_manifest(protected)

    try:

        records,trees,seq,pairs,seeds = s.load()

        protocol = v.read(
            BASE/"protocol.json"
        )

        folds = protocol["folds"]

        assert folds == v.read(
            CORR/"protocol.json"
        )["folds"]

        assert folds == v.read(
            READ/"protocol.json"
        )["folds"]

        assert protocol["epochs"]==EPOCHS

        flattened = sum(folds,[])

        assert len(flattened)==46
        assert len(set(flattened))==46
        assert set(flattened)==set(seeds)

        assert len(records)==1026

        cfg = v.read(v.CFG)
        proto = v.read(v.PROTO)

        forbidden = (
            set(cfg["macro_validation"])
            |set(proto["reserved_seeds"])
        )

        assert not set(seeds)&forbidden

        previous = {
            r["seed"]:r
            for r in v.read(
                BASE/"rows.json"
            )
        }

        assert set(previous)==set(seeds)

        assert v.read(
            CORR/"summary.json"
        )["component_gates"][
            "transition"
        ]["component_pass"]

        assert v.read(
            DECISION/"summary.json"
        )["component_gates"][
            "endpoint_combined"
        ]["component_pass"]

        print(
            "[PASS] Frozen component gates"
        )

        print(
            "[PASS] Protected scene overlap: 0"
        )

        OUT.mkdir(
            parents=True,exist_ok=True
        )

        protocol_path = (
            OUT/"resume_protocol.json"
            if resuming
            else OUT/"protocol.json"
        )

        dump(protocol_path,dict(
            folds=folds,
            modes=list(MODES),
            epochs=EPOCHS,
            width=WIDTH,
            source_hashes=protected,
            script_sha256=v.sha(__file__),
            graph_weight=s.GRAPH_WEIGHT,
            recursive_weight=.5,
            counterfactual_weight=.5,
            original_objective=True,
            original_state_outputs=True,
            root_correction="endpoint",
            recursive_correction="transition",
            assembly_readout="endpoint",
            conservative_count_rule="combined",
            auxiliary_frozen=True,
            simulator_runs=0,
            training_scope="development_only"
        ))

        rows = {
            seed:dict(
                seed=seed,
                nominal={
                    key:trees[seed][0,0][key]
                    for key in ("peak","final")
                }
            )
            for seed in seeds
        }

        newly_trained = 0

        for fold,held_list in enumerate(folds):

            held = set(held_list)
            train = set(seeds)-held

            assert not train&held

            # Reuse exact trained structured
            # baseline instead of training again.
            baseline = s.Model(
                "structured"
            ).to(DEV).eval()

            baseline.load_state_dict(
                torch.load(
                    BASE/f"fold{fold}_structured.pt",
                    map_location=DEV,
                    weights_only=True
                ),
                strict=True
            )

            for seed in sorted(held):

                for depth in (1,2):

                    old = s.choose(
                        baseline,
                        records,
                        trees[seed],
                        DEV,
                        depth
                    )

                    expected = previous[seed][
                        f"structured_d{depth}"
                    ]

                    for key in (
                        "choice",
                        "peak","final",
                        "open_peak","open_final"
                    ):

                        assert (
                            old[key]==expected[key]
                        ),(
                            seed,depth,key
                        )

                    # Verify our planning wrapper
                    # reproduces original behavior.
                    new = choose(
                        baseline,
                        records,
                        trees[seed],
                        depth
                    )

                    for key in (
                        "choice",
                        "peak","final",
                        "open_peak","open_final"
                    ):

                        assert (
                            new[key]==old[key]
                        ),(
                            "Planner regression",
                            seed,depth,key
                        )

                    rows[seed][
                        f"baseline_d{depth}"
                    ]=old

                rows[seed][
                    "baseline_diagnostic"
                ]=prediction_diagnostic(
                    baseline,
                    records,seq,pairs,seed
                )

            print(
                "[PASS] Historical baseline "
                "and planner regression",
                fold,
                flush=True
            )

            for mode in MODES:

                checkpoint = (
                    OUT/f"fold{fold}_{mode}.pt"
                )

                if checkpoint.exists():

                    ck = torch.load(
                        checkpoint,
                        map_location=DEV,
                        weights_only=True
                    )

                    assert ck["mode"] == mode
                    assert ck["fold"] == fold
                    assert ck["width"] == WIDTH

                    assert set(
                        ck["training_seeds"]
                    ) == train

                    assert set(
                        ck["heldout_seeds"]
                    ) == held

                    endpoint, transition, readout = (
                        load_auxiliary(
                            fold,train,held
                        )
                    )

                    m = AugmentedModel(
                        mode,
                        endpoint,
                        transition,
                        readout
                    ).to(DEV)

                    m.load_state_dict(
                        ck["state_dict"],
                        strict=True
                    )

                    m.eval()

                    print(
                        "[RESUME EXISTING CHECKPOINT]",
                        fold,mode,
                        flush=True
                    )

                else:

                    m = fit(
                        records,seq,pairs,
                        train,held,mode,fold
                    )

                    assert not checkpoint.exists()

                    torch.save(
                        dict(
                            state_dict=m.state_dict(),
                            mode=mode,
                            fold=fold,
                            training_seeds=sorted(train),
                            heldout_seeds=sorted(held),
                            width=WIDTH
                        ),
                        checkpoint
                    )

                    newly_trained += 1

                verify_frozen_auxiliary(
                    m,fold
                )

                for seed in sorted(held):

                    for depth in (1,2):

                        rows[seed][
                            f"{mode}_d{depth}"
                        ]=choose(
                            m,
                            records,
                            trees[seed],
                            depth
                        )

                    rows[seed][
                        mode+"_diagnostic"
                    ]=prediction_diagnostic(
                        m,
                        records,seq,pairs,seed
                    )

                # Masked model must not respond
                # to candidate actions or select
                # a nonnominal branch.
                if m.masked:

                    for seed in held:

                        for depth in (1,2):

                            r=rows[seed][
                                f"{mode}_d{depth}"
                            ]

                            assert r["choice"]==[0,0]

                    print(
                        "[PASS] Masked planning invariance",
                        fold,
                        flush=True
                    )

                print(
                    "[PASS FOLD]",
                    fold,mode,
                    "train",len(train),
                    "held",len(held),
                    flush=True
                )

                partial = (
                    OUT/f"partial_fold{fold}_{mode}.json"
                )

                if partial.exists():

                    partial = (
                        OUT/
                        f"resumed_partial_fold{fold}_{mode}.json"
                    )

                dump(
                    partial,
                    list(rows.values())
                )

        rows = list(rows.values())

        names = (
            ["nominal"]
            +[
                f"{mode}_d{depth}"
                for mode in (
                    "baseline",
                    "augmented",
                    "augmented_masked"
                )
                for depth in (1,2)
            ]
        )

        summary = {}

        print(
            "\n========== TASK RESULTS =========="
        )

        for name in names:

            summary[name]=dict(
                peak=float(np.mean([
                    r[name]["peak"] for r in rows
                ])),
                final=float(np.mean([
                    r[name]["final"] for r in rows
                ])),
                four_final=float(np.mean([
                    r[name]["final"]==4
                    for r in rows
                ]))
            )

            print(
                name,
                json.dumps(summary[name])
            )

        comparisons = (
            ("augmented_d1","baseline_d1"),
            ("augmented_d2","baseline_d2"),
            ("augmented_d2","augmented_d1"),
            ("augmented_d2","nominal"),
            ("augmented_d2","augmented_masked_d2"),
            ("baseline_d2","baseline_d1")
        )

        summary["comparisons"]={}

        print(
            "\n========== PAIRED TASK EFFECTS =========="
        )

        for left,right in comparisons:

            result=v.metrics(
                rows,left,right
            )

            key=f"{left}_vs_{right}"

            summary["comparisons"][key]=result

            print(
                key,json.dumps(result)
            )

        print(
            "\n========== PREDICTION DIAGNOSTICS =========="
        )

        summary["diagnostics"]={}

        for mode in (
            "baseline",
            "augmented",
            "augmented_masked"
        ):

            result=aggregate_diagnostics(
                rows,mode
            )

            summary["diagnostics"][mode]=result

            print(
                mode,
                json.dumps(result,indent=2)
            )

        print(
            "\n========== OPEN-LOOP PLANNING =========="
        )

        summary["open_loop"]={}

        for mode in (
            "baseline",
            "augmented",
            "augmented_masked"
        ):

            name=mode+"_d2"

            report=dict(
                peak=float(np.mean([
                    r[name]["open_peak"]
                    for r in rows
                ])),
                final=float(np.mean([
                    r[name]["open_final"]
                    for r in rows
                ])),
                unavailable=sum(
                    r[name]["unavailable"]
                    for r in rows
                )
            )

            summary["open_loop"][mode]=report

            print(mode,json.dumps(report))

        print(
            "\n========== SCENE-LEVEL CHANGES =========="
        )

        changed=[]

        for r in rows:

            a=r["baseline_d2"]
            b=r["augmented_d2"]

            if a["choice"]!=b["choice"]:

                item=dict(
                    seed=r["seed"],
                    original_choice=a["choice"],
                    augmented_choice=b["choice"],
                    original_peak=a["peak"],
                    augmented_peak=b["peak"],
                    original_final=a["final"],
                    augmented_final=b["final"]
                )

                changed.append(item)

                print(json.dumps(item))

        summary["changed_scenes"]=changed

        summary.update(
            scenes=len(rows),
            unique_edges=len(records),
            training_runs=8,
            newly_trained_this_invocation=newly_trained,
            reused_augmented_checkpoints=8-newly_trained,
            existing_baseline_reused=True,
            simulator_runs=0,
            protected_scene_overlap=0,
            controller_modified=False,
            live_control_tested=False,
            limitations=[
                "Repeated development scenes.",
                "Auxiliary training uses outer-fold training scenes.",
                "In-sample auxiliary features during hierarchical training.",
                "Held-out scene predictions exclude those scenes from all fitted components.",
                "Root and observed replanning use endpoint correction.",
                "Imagined successors use transition correction.",
                "Frozen correction features are detached.",
                "Imagined beliefs can be outside auxiliary training distribution.",
                "Masked recursive correction receives a constant action token.",
                "Correction does not certify persistent identity.",
                "No actual four-box successor examples in readout training.",
                "Original controller and planner objective are unchanged.",
                "Branch replay is not independent live evaluation."
            ]
        )

        verify_manifest(protected)

        dump(OUT/"rows.json",rows)
        dump(OUT/"summary.json",summary)

        print(
            "\n========== COMPLETE =========="
        )

        print("[PASS] Existing artifacts unchanged")
        print("[PASS] Total model inventory: 8")
        print("[PASS] Newly trained:", newly_trained)
        print("[PASS] Reused checkpoints:", 8-newly_trained)
        print("[PASS] Simulator runs: 0")
        print("[PASS] Protected scene overlap: 0")
        print("[SAVED]",OUT/"summary.json")

    finally:

        verify_manifest(protected)

        print(
            "[PASS] All protected hashes verified"
        )


if __name__=="__main__":
    main()
