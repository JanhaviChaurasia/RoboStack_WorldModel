"""Submission adapter for ContactWM hierarchical planning.

The official evaluator owns the environment, scene selection,
episode loop, timing, metrics and JSON generation.

Only agent construction is extended.
"""

import hashlib
import json
from pathlib import Path

from assignment.training.planning import evaluate as official


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    ROOT / "experiments/contact_tdmpc/runs/expanded_hrwm_v9"
)

MODES = {
    "hierarchical-one-step": (1, False),
    "hierarchical-two-step": (2, False),
    "hierarchical-recovery": (1, True),
}

ORIGINAL_FACTORY = official.make_agent
ORIGINAL_INITIALIZER = official.init_worker

_MODELS = None
_AGENTS = {}


def load_models():
    """Load only the final trained hierarchical ensemble."""

    global _MODELS

    if _MODELS is not None:
        return _MODELS

    import torch
    from experiments.contactwm_mpc import (
        hrwm_probabilistic_v1 as probabilistic,
    )

    protocol = MODEL_DIR / "protocol.json"

    digest = hashlib.sha256(
        protocol.read_bytes()
    ).hexdigest()

    models = []

    for fold in range(4):

        path = MODEL_DIR / f"fold{fold}_expanded_220.pt"

        ck = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        assert ck["arm"] == "expanded_220"
        assert ck["fold"] == fold
        assert ck["updates"] == 600
        assert ck["protocol_sha256"] == digest

        model = probabilistic.Model("compact1")

        model.load_state_dict(
            ck["model"],
            strict=True,
        )

        model.to("cpu")
        model.eval()
        model.requires_grad_(False)

        models.append(model)

    _MODELS = models

    return _MODELS


class HierarchicalPlanningAgent:
    """Observation-conditioned macro-action ranking."""

    def __init__(self, depth, recovery_aware):

        import torch

        from experiments.contactwm_mpc import (
            hrwm_live_compact_eval_v1 as live,
        )

        self.live = live
        self.h = live.h
        self.wm = self.h.wm

        self.depth = int(depth)
        self.recovery_aware = bool(recovery_aware)
        self.device = torch.device("cpu")

        self.wm.load_components()

        self.models = load_models()

        self.base = self.wm.StructuredOfficialAgent()

        self.decisions = []


    def reset(self, seed):

        import torch

        self.decisions = []

        with torch.inference_mode():

            return self.base.reset(seed)


    def step(self, frame):

        import numpy as np
        import torch

        original_select = self.wm.DeploymentPolicy.select

        def select(policy, detached):

            assert isinstance(
                detached, self.wm.ImaginedEnv
            )

            # Same two-decision budget as the evaluated
            # hierarchical planner.
            if len(self.decisions) >= 2:
                return original_select(policy, detached)

            belief = self.h.f.capture_belief(
                self.base, policy, detached
            )

            if not self.decisions and not self.h.root_ok(belief):
                return original_select(policy, detached)

            if (
                self.decisions
                and belief["step"] <= self.decisions[-1]["step"]
            ):
                return original_select(policy, detached)

            k = len(self.decisions)

            candidates = self.h.choices(
                belief,
                self.h.ROOT_MIN if k == 0 else self.h.CHILD_MIN,
            )

            if k == 1 and not 1 <= len(belief["stable"]) <= 2:
                candidates = []

            priority = 0

            record = dict(
                step=belief["step"],
                stable=list(belief["stable"]),
                candidates=list(candidates),
                priority=0,
                recovery_blocked=False,
            )

            if len(candidates) > 1:

                values, members = self.live.ensemble_scores(
                    self.models,
                    belief,
                    candidates,
                    self.depth,
                    self.device,
                )

                raw_priority = int(
                    self.live.p.pick(values)
                )

                priority = raw_priority

                # Do not redirect the controller during
                # recovery unless stable assembly has grown.
                if self.recovery_aware and k == 1:

                    previous = set(
                        self.decisions[0]["stable"]
                    )

                    current = set(belief["stable"])

                    if not previous < current:
                        priority = 0

                record.update(
                    raw_priority=raw_priority,
                    recovery_blocked=(
                        priority != raw_priority
                    ),
                    priority=priority,
                    values=values.tolist(),
                    per_model_values=members.tolist(),
                )

            if priority:

                target = candidates[priority]

                order = list(belief["order"])
                cursor = int(belief["cursor"])

                old = policy.order

                new = (
                    order[:cursor]
                    + [target]
                    + [
                        i for i in order[cursor:]
                        if i != target
                    ]
                )

                policy.order = (
                    np.asarray(new, dtype=old.dtype)
                    if isinstance(old, np.ndarray)
                    else tuple(new)
                    if isinstance(old, tuple)
                    else new
                )

            self.decisions.append(record)

            result = original_select(policy, detached)

            record["controller_stop"] = bool(policy.done)

            if not policy.done:

                target = int(
                    self.h.f.goal_descriptor(
                        policy, detached
                    )["object"]
                )

                record["target"] = target

                if candidates:
                    assert target == candidates[priority]

            else:
                assert not priority

            return result

        # Controller-local hook only.
        # The simulator and official evaluator are not hooked.
        self.wm.DeploymentPolicy.select = select

        try:

            with torch.inference_mode():

                return self.base.step(frame)

        finally:

            self.wm.DeploymentPolicy.select = original_select


def make_agent(kind, checkpoint, world_model, config):

    planner = config.get("planner")

    if planner == "contactwm":

        if kind != "df" or set(config) != {"planner"}:
            raise ValueError("Unexpected ContactWM configuration")

        return ORIGINAL_FACTORY(
            kind,
            checkpoint,
            world_model,
            {"planner": "structured_frozen"},
        )

    if planner not in MODES:

        return ORIGINAL_FACTORY(
            kind, checkpoint, world_model, config
        )

    if kind != "df" or set(config) != {"planner"}:

        raise ValueError("Unexpected hierarchical configuration")

    if planner not in _AGENTS:

        _AGENTS[planner] = HierarchicalPlanningAgent(
            *MODES[planner]
        )

    return _AGENTS[planner]


def init_worker(counter, gpus):

    ORIGINAL_INITIALIZER(counter, gpus)

    official.make_agent = make_agent


def main():

    official.make_agent = make_agent
    official.init_worker = init_worker

    official.main()


if __name__ == "__main__":

    # Canonical module identity for multiprocessing spawn.
    from experiments.contact_tdmpc.submission_evaluate import (
        main as entrypoint,
    )

    entrypoint()
