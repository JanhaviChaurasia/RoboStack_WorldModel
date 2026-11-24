import json

import numpy as np
import pytest

from experiments.phase_world_model.decision_rgb_recorder import (
    normalize_rgb,
    record_decision_rgb,
)


class FakeSim:
    def __init__(self):
        self.render_calls = 0

    def render(self):
        self.render_calls += 1
        return np.zeros(
            (2, 128, 128, 3),
            dtype=np.uint8,
        )


def decision():
    return {
        "step": 100,
        "chosen_id": 2,
        "forced_first_object": 2,
        "planner_mode": "learned_mpc",
        "provisional_stack": [],
        "candidate_observations": [],
        "support_height_m": 0.0,
        "remaining": 1700,
    }


def test_normalize_stereo():
    rgb = normalize_rgb(
        np.zeros((2, 128, 128, 3), dtype=np.uint8)
    )
    assert rgb.shape == (128, 256, 3)


def test_disabled_is_passive(monkeypatch):
    monkeypatch.delenv(
        "ROBO_DECISION_RGB_DIR", raising=False
    )
    sim = FakeSim()

    result = {
        "scene": 100275,
        "decisions": [decision()],
    }

    assert record_decision_rgb(
        sim, result, decision()
    ) is None

    assert sim.render_calls == 0


def test_record_and_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "ROBO_DECISION_RGB_DIR", str(tmp_path)
    )
    sim = FakeSim()

    result = {
        "scene": 100275,
        "decisions": [decision()],
    }

    path = record_decision_rgb(
        sim, result, decision()
    )

    with np.load(path, allow_pickle=False) as data:
        assert data["rgb"].shape == (128, 256, 3)
        metadata = json.loads(
            data["metadata"].item()
        )

    assert metadata["scene"] == 100275
    assert metadata["layer"] == 1
    assert metadata["chosen_id"] == 2
    assert metadata["step"] == 100
    assert len(metadata["rgb_sha256"]) == 64
    assert sim.render_calls == 1

    with pytest.raises(RuntimeError):
        record_decision_rgb(
            sim, result, decision()
        )
