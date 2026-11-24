"""Empirical physical-transition MPC for four-object stacking.

Training:
    Offline hands-off support measurements from development data.

Inference:
    Observed/provisional stack and candidate object geometry only.

The original empirical phase MPC and the manipulation controller
are unchanged.
"""

import itertools
import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import median

from experiments.phase_world_model.attempt_transition_model import (
    AttemptOutcome,
    AttemptTransitionModel,
    rollout_attempt_order,
)

DATA = Path(
    "experiments/phase_world_model/learning_data/"
    "upper_layer_rgb_collection/"
    "rgb_physical_transitions_combined.jsonl"
)

CLASSES = (
    "successful_addition",
    "no_addition",
    "support_loss",
)


@lru_cache(maxsize=1)
def training_rows():
    rows = [
        json.loads(line)
        for line in DATA.read_text().splitlines()
        if line.strip()
    ]

    if len(rows) != 81:
        raise ValueError(
            f"Expected 81 development transitions, got {len(rows)}"
        )

    if len({r["scene"] for r in rows}) != 12:
        raise ValueError("Unexpected training scene count")

    return rows


def sample_weight(row, state, object_id):
    """Similarity in decision-time observable geometry."""
    x = row["input"]

    train_depth = len(
        row["input"]["provisional_stack_ids"]
    )
    depth = len(state.stack_ids)

    train_height = float(x["size_m"][2])
    candidate_height = float(state.get(object_id).height)

    train_support_height = float(
        x["support_height_estimate_m"]
    )
    support_height = float(state.stable_height())

    distance = (
        2.5 * abs(depth - train_depth)
        + abs(candidate_height - train_height) / 0.018
        + abs(support_height - train_support_height) / 0.08
    )

    return math.exp(-distance)


def outcome_distribution(state, object_id):
    """Weighted empirical physical outcomes with weak smoothing."""
    weights = {
        outcome: 0.15
        for outcome in CLASSES
    }

    durations = []

    for row in training_rows():
        w = sample_weight(row, state, object_id)

        label = row["target"]["outcome_class"]
        weights[label] += w

        duration = int(
            row["target"]["duration_steps"]
        )

        if duration > 0:
            durations.append((w, duration))

    total = sum(weights.values())

    probabilities = {
        key: value / total
        for key, value in weights.items()
    }

    # Physical loss requires existing physical support.
    if not state.stack_ids:
        probabilities["support_loss"] = 0.0
        total = sum(probabilities.values())
        probabilities = {
            k: v / total
            for k, v in probabilities.items()
        }

    # Conservative, observable-depth-conditioned duration.
    # Use the median of most relevant training attempts.
    durations.sort(key=lambda x: -x[0])
    best = [duration for _, duration in durations[:12]]
    estimated_duration = int(median(best))

    return probabilities, estimated_duration


def loss_distribution(state):
    """Empirical physical support-loss patterns.

    Map training examples onto the currently predicted stack.
    This does not use physical ground-truth labels at inference.
    """
    stack = tuple(state.stack_ids)

    if not stack:
        return [(1.0, ())]

    # Training data contains three top-object losses and
    # one complete collapse. These are DEVELOPMENT statistics.
    losses = [
        r for r in training_rows()
        if r["target"]["outcome_class"] == "support_loss"
    ]

    full = sum(
        not r["target"]["after_supported_ids"]
        for r in losses
    )
    partial = len(losses) - full

    # Laplace smoothing for the two supported loss types.
    p_full = (full + 1.0) / (len(losses) + 2.0)
    p_partial = (partial + 1.0) / (len(losses) + 2.0)

    if len(stack) == 1:
        return [(1.0, ())]

    return [
        (p_partial, stack[:-1]),
        (p_full, ()),
    ]


def conditional_durations(state, object_id, outcome_class):
    """Three weighted empirical duration quantiles."""
    samples = []

    for row in training_rows():
        if row["target"]["outcome_class"] != outcome_class:
            continue

        d = int(row["target"]["duration_steps"])
        if d > 0:
            samples.append((
                d,
                sample_weight(row, state, object_id),
            ))

    if not samples:
        raise ValueError(f"No examples for {outcome_class}")

    samples.sort(key=lambda item: item[0])
    total = sum(weight for _, weight in samples)

    durations = []
    for q in (1/6, 1/2, 5/6):
        cumulative = 0.0
        selected = samples[-1][0]

        for duration, weight in samples:
            cumulative += weight
            if cumulative >= q * total:
                selected = duration
                break

        durations.append((1/3, int(selected)))

    return durations


def predictor(state, object_id):
    """Joint physical-outcome and attempt-duration predictor."""
    import os

    probabilities, _ = outcome_distribution(state, object_id)
    remaining = int(state.remaining_steps)
    stack = tuple(state.stack_ids)

    if remaining <= 0:
        raise ValueError("No remaining execution budget")

    timeout_model = os.environ.get(
        "ROBO_TIMEOUT_SUPPORT_MODEL", "lose_top"
    )
    if timeout_model not in ("lose_top", "preserve"):
        raise ValueError("Invalid timeout support model")

    outcomes = []

    for label in CLASSES:
        class_prob = probabilities[label]
        if class_prob <= 0:
            continue

        for duration_prob, duration in conditional_durations(
            state, object_id, label
        ):
            p = class_prob * duration_prob

            if duration > remaining:
                # Explicit conservative timeout assumption.
                # No physical timeout labels are available.
                surviving = (
                    stack[:-1]
                    if timeout_model == "lose_top"
                    else stack
                )

                outcomes.append(AttemptOutcome(
                    probability=p,
                    supported_ids=surviving,
                    duration_steps=remaining,
                    execution_result="budget_timeout",
                    continue_planning=False,
                ))
                continue

            if label == "successful_addition":
                outcomes.append(AttemptOutcome(
                    probability=p,
                    supported_ids=stack + (object_id,),
                    duration_steps=duration,
                    execution_result="physical_addition",
                    continue_planning=True,
                ))

            elif label == "no_addition":
                outcomes.append(AttemptOutcome(
                    probability=p,
                    supported_ids=stack,
                    duration_steps=duration,
                    execution_result="no_physical_addition",
                    continue_planning=False,
                ))

            elif label == "support_loss":
                for pattern_prob, surviving in loss_distribution(state):
                    outcomes.append(AttemptOutcome(
                        probability=p * pattern_prob,
                        supported_ids=surviving,
                        duration_steps=duration,
                        execution_result="physical_support_loss",
                        continue_planning=False,
                    ))

    total = sum(o.probability for o in outcomes)

    if abs(total - 1.0) > 1e-8:
        raise RuntimeError(f"Probability mass: {total}")

    return outcomes


def choose_physical_plans(state, observations):
    """Distributional one/two-attempt physical MPC."""
    if state.remaining_steps <= 0:
        return []

    available = tuple(
        int(row["id"])
        for row in observations
        if int(row["id"]) not in state.stack_ids
    )

    durations = {
        idx: outcome_distribution(state, idx)[1]
        for idx in available
    }

    model = AttemptTransitionModel(predictor)

    orders = [(idx,) for idx in available]
    orders.extend(itertools.permutations(available, 2))

    plans = []

    for order in orders:
        forecast = rollout_attempt_order(
            model, state, order
        )

        plans.append({
            "order": order,
            "expected_height_cm": forecast["expected_height_cm"],
            "expected_steps": forecast["expected_steps"],
            "score_type": "distributional_physical_support",
            "probability_mass": forecast["probability_mass"],
            "predicted_attempt_steps": durations[order[0]],
            "stop_height_cm": 100.0 * state.stable_height(),
        })

    plans.sort(key=lambda p: (
        -p["expected_height_cm"],
        p["expected_steps"],
        p["order"],
    ))

    return plans


def compare_stop_vs_attempt(state, plans):
    """Compare expected physical height against stopping."""
    stop_cm = 100.0 * state.stable_height()

    if not plans:
        return {
            "action": "stop",
            "reason": "no_available_attempt",
            "stop_height_cm": stop_cm,
            "attempt_expected_height_cm": None,
            "expected_gain_cm": None,
            "remaining_steps": state.remaining_steps,
        }

    best = plans[0]
    attempt_cm = float(best["expected_height_cm"])
    gain_cm = attempt_cm - stop_cm

    action = "attempt" if gain_cm > 1e-9 else "stop"

    return {
        "action": action,
        "reason": (
            "positive_expected_height_gain"
            if action == "attempt"
            else "attempt_not_better_than_stopping"
        ),
        "stop_height_cm": stop_cm,
        "attempt_expected_height_cm": attempt_cm,
        "expected_gain_cm": gain_cm,
        "predicted_attempt_steps": best["predicted_attempt_steps"],
        "remaining_steps": state.remaining_steps,
    }
