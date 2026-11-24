"""Hybrid, object-centric probabilistic world model.

Predicts physical state distributions over manipulation phases.

Learned from recorded transitions:
    phase outcomes and durations

Structured physical prior:
    pickup -> held
    transport -> moved toward goal
    release -> supported on stack

Observation failure is NOT assumed to be a physical drop.

This is the first integration baseline, not the final model.
"""

import json
from dataclasses import dataclass, replace
from collections import Counter
from pathlib import Path

import numpy as np


SOURCE = Path(
    "experiments/phase_world_model/"
    "learning_data/outcome_model/transitions.jsonl"
)

PHASES = ("pickup", "transport", "release")
OUTCOMES = (
    "completed",
    "observation_failure",
    "other_failure",
)

LIMIT = 1800


@dataclass(frozen=True)
class ObjectState:
    object_id: int
    xyz: tuple
    height: float
    status: str = "ground"
    confidence: float = 1.0


@dataclass(frozen=True)
class WorldState:
    objects: tuple
    held_id: int | None
    stack_ids: tuple
    remaining_steps: int
    observation_uncertain: bool = False

    def get(self, object_id):
        return next(
            obj for obj in self.objects
            if obj.object_id == object_id
        )

    def update_object(self, new_object):
        return replace(
            self,
            objects=tuple(
                new_object if obj.object_id == new_object.object_id
                else obj
                for obj in self.objects
            ),
        )

    def stable_height(self):
        return sum(
            self.get(i).height for i in self.stack_ids
        )


@dataclass(frozen=True)
class PhaseAction:
    phase: str
    object_id: int
    goal_xy: tuple = (0.15, 0.0)


@dataclass(frozen=True)
class Transition:
    probability: float
    next_state: WorldState
    outcome: str
    duration_steps: int


class HybridWorldModel:
    def __init__(self, records):
        self.records = records
        self.stats = {}

        for phase in PHASES:
            rows = [
                r for r in records
                if r["input"]["phase"] == phase
            ]

            if not rows:
                raise ValueError(f"No data for {phase}")

            counts = Counter(
                r["label"]["outcome"] for r in rows
            )

            # Laplace-smoothed categorical outcome model.
            denominator = len(rows) + len(OUTCOMES)

            probabilities = {
                outcome: (counts[outcome] + 1) / denominator
                for outcome in OUTCOMES
            }

            durations = [
                int(r["label"]["duration_steps"])
                for r in rows
            ]

            self.stats[phase] = {
                "probabilities": probabilities,
                "duration": int(round(np.mean(durations))),
                "duration_std": float(np.std(durations)),
                "samples": len(rows),
            }

    @classmethod
    def from_file(cls, path=SOURCE, split="development"):
        records = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]

        if split is not None:
            records = [
                r for r in records
                if r["split"] == split
            ]

        return cls(records)

    @staticmethod
    def valid(state, action):
        obj = state.get(action.object_id)

        if action.phase == "pickup":
            return (
                state.held_id is None
                and obj.status == "ground"
            )

        if action.phase == "transport":
            return (
                state.held_id == action.object_id
                and not state.observation_uncertain
            )

        if action.phase == "release":
            return (
                state.held_id == action.object_id
                and obj.status == "at_goal"
                and not state.observation_uncertain
            )

        return False

    def outcome_probabilities(self, state, action):
        """Override in action-conditioned world models."""
        return self.stats[action.phase]["probabilities"]

    def transition(self, state, action):
        """Predict a distribution over NEXT PHYSICAL STATES."""

        if not self.valid(state, action):
            return []

        obj = state.get(action.object_id)
        stats = self.stats[action.phase]
        duration = stats["duration"]

        if duration > state.remaining_steps:
            return []

        remaining = state.remaining_steps - duration
        transitions = []

        for outcome, probability in self.outcome_probabilities(
            state, action
        ).items():

            next_state = replace(
                state,
                remaining_steps=remaining,
            )

            if outcome == "completed":
                if action.phase == "pickup":
                    # Held-state hypothesis after pickup.
                    next_obj = replace(
                        obj,
                        status="held",
                    )
                    next_state = replace(
                        next_state.update_object(next_obj),
                        held_id=action.object_id,
                    )

                elif action.phase == "transport":
                    # Nominal object-centric transport.
                    next_obj = replace(
                        obj,
                        xyz=(
                            float(action.goal_xy[0]),
                            float(action.goal_xy[1]),
                            float(obj.xyz[2]),
                        ),
                        status="at_goal",
                    )
                    next_state = (
                        next_state.update_object(next_obj)
                    )

                elif action.phase == "release":
                    base_height = state.stable_height()

                    next_obj = replace(
                        obj,
                        xyz=(
                            float(action.goal_xy[0]),
                            float(action.goal_xy[1]),
                            base_height + obj.height / 2,
                        ),
                        status="supported",
                    )

                    next_state = replace(
                        next_state.update_object(next_obj),
                        held_id=None,
                        stack_ids=(
                            state.stack_ids
                            + (action.object_id,)
                        ),
                    )

            elif outcome == "observation_failure":
                # Critical: loss of observation does not
                # prove the grasp failed or object dropped.
                next_state = replace(
                    next_state,
                    observation_uncertain=True,
                )

            else:
                # Unresolved physical failure.
                # Keep last known pose, lower confidence.
                next_obj = replace(
                    obj,
                    status="uncertain",
                    confidence=obj.confidence * 0.5,
                )
                next_state = replace(
                    next_state.update_object(next_obj),
                    observation_uncertain=True,
                )

            transitions.append(
                Transition(
                    probability=float(probability),
                    next_state=next_state,
                    outcome=outcome,
                    duration_steps=duration,
                )
            )

        assert abs(
            sum(t.probability for t in transitions) - 1
        ) < 1e-9

        return transitions

    def evaluate_plan(self, state, actions):
        """Enumerate probabilistic future states.

        Report expected final supported height.
        Failed/unobservable branches retain their last
        known support structure and stop this rollout.
        """

        frontier = [(1.0, state)]

        for action in actions:
            next_frontier = []

            for probability, current in frontier:
                transitions = self.transition(
                    current, action
                )

                if not transitions:
                    next_frontier.append(
                        (probability, current)
                    )
                    continue

                for t in transitions:
                    weight = probability * t.probability

                    if t.outcome == "completed":
                        next_frontier.append(
                            (weight, t.next_state)
                        )
                    else:
                        # Terminal fallback for this first
                        # model. Recovery branches come next.
                        next_frontier.append(
                            (weight, t.next_state)
                        )

            frontier = next_frontier

        return {
            "expected_height_cm": sum(
                p * s.stable_height() * 100
                for p, s in frontier
            ),
            "expected_remaining_steps": sum(
                p * s.remaining_steps
                for p, s in frontier
            ),
            "terminal_states": len(frontier),
        }


def plan_for_object(object_id):
    return [
        PhaseAction("pickup", object_id),
        PhaseAction("transport", object_id),
        PhaseAction("release", object_id),
    ]


def main():
    model = HybridWorldModel.from_file(
        split="development"
    )

    print("========== LEARNED PHASE STATISTICS ==========")

    for phase, stats in model.stats.items():
        print(
            phase,
            "n=", stats["samples"],
            "duration=", stats["duration"],
            "outcomes=", {
                k: round(v, 4)
                for k, v in stats["probabilities"].items()
            },
        )

    # Interface smoke test only. These are synthetic
    # objects, NOT actual unseen-scene observations.
    state = WorldState(
        objects=(
            ObjectState(
                0, (-0.25, 0.10, 0.0275), 0.055
            ),
            ObjectState(
                1, (-0.20, -0.10, 0.0425), 0.085
            ),
        ),
        held_id=None,
        stack_ids=(),
        remaining_steps=LIMIT,
    )

    print("\n========== PREDICTED FUTURES ==========")

    for object_id in (0, 1):
        result = model.evaluate_plan(
            state,
            plan_for_object(object_id),
        )
        print(
            f"object={object_id}",
            "expected_height_cm=",
            round(result["expected_height_cm"], 3),
            "expected_remaining_steps=",
            round(result["expected_remaining_steps"], 1),
            "predicted_states=",
            result["terminal_states"],
        )

    # Tests of physically meaningful transitions.
    pickup = model.transition(
        state, PhaseAction("pickup", 0)
    )
    successful = next(
        t for t in pickup
        if t.outcome == "completed"
    )

    assert successful.next_state.held_id == 0
    assert successful.next_state.get(0).status == "held"

    observation_failure = next(
        t for t in pickup
        if t.outcome == "observation_failure"
    )

    assert observation_failure.next_state.observation_uncertain
    assert observation_failure.next_state.get(0).status == "ground"

    print("\n[TESTS PASSED] physical-state transition contract")


if __name__ == "__main__":
    main()
