"""Box-centric manipulation supervisor.

Pure decision logic. Does not read privileged state or issue robot
actions. A visual observer and low-level controller must supply events.
"""

from dataclasses import dataclass, field
from enum import Enum, auto


class Phase(Enum):
    SELECT = auto()
    GRASP = auto()
    LIFT = auto()
    ALIGN = auto()
    RELEASE = auto()
    VERIFY = auto()
    DONE = auto()


@dataclass
class Box:
    box_id: int
    width: float
    depth: float
    height: float
    available: bool = True
    stacked: bool = False

    @property
    def footprint(self):
        return self.width * self.depth


@dataclass
class BoxSupervisor:
    boxes: list[Box]
    max_lift_failures: int = 3

    phase: Phase = Phase.SELECT
    target: int | None = None
    lift_failures: dict = field(default_factory=dict)
    deferred: set = field(default_factory=set)
    completed: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def __post_init__(self):
        self.boxes = {b.box_id: b for b in self.boxes}

        for box_id in self.boxes:
            self.lift_failures[box_id] = 0

    def log(self, event, **kwargs):
        self.events.append({
            "event": event,
            "phase": self.phase.name,
            "target": self.target,
            **kwargs,
        })

    def select(self):
        assert self.phase == Phase.SELECT

        candidates = [
            b for b in self.boxes.values()
            if b.available
            and not b.stacked
            and b.box_id not in self.deferred
        ]

        if not candidates:
            self.phase = Phase.DONE
            self.target = None
            self.log("no_available_boxes")
            return None

        # Initial heuristic: broadest available support footprint.
        # This can later incorporate material, mass, reachability,
        # and grasp success probability.
        chosen = max(
            candidates,
            key=lambda b: (b.footprint, -b.box_id),
        )

        self.target = chosen.box_id
        self.phase = Phase.GRASP
        self.log("box_selected")

        return self.target

    def grasp_confirmed(self):
        assert self.phase == Phase.GRASP
        self.phase = Phase.LIFT
        self.log("grasp_confirmed")

    def grasp_failed(self):
        assert self.phase == Phase.GRASP
        self._failed_attempt("grasp_failed")

    def lift_confirmed(self):
        assert self.phase == Phase.LIFT
        # Do not reset the attempt counter here.
        # The box may still drop during transport.
        self.phase = Phase.ALIGN
        self.log("lift_confirmed")

    def lift_failed(self):
        assert self.phase == Phase.LIFT
        self._failed_attempt("lift_failed")

    def _failed_attempt(self, reason):
        box_id = self.target
        self.lift_failures[box_id] += 1

        failures = self.lift_failures[box_id]
        self.log(reason, failures=failures)

        if failures >= self.max_lift_failures:
            self.deferred.add(box_id)
            self.log("box_deferred", failures=failures)
            self.target = None
            self.phase = Phase.SELECT
        else:
            self.phase = Phase.GRASP
            self.log("retry_box", failures=failures)

    def transport_failed(self):
        assert self.phase == Phase.ALIGN
        # One failed complete attempt, regardless of
        # how many frames the box was missing.
        self._failed_attempt("transport_failed")

    def alignment_confirmed(self):
        assert self.phase == Phase.ALIGN
        self.phase = Phase.RELEASE
        self.log("alignment_confirmed")

    def alignment_failed(self):
        assert self.phase == Phase.ALIGN
        self.log("alignment_correction_needed")
        # Stay in ALIGN. The low-level controller must correct it.

    def release_confirmed(self):
        assert self.phase == Phase.RELEASE
        self.phase = Phase.VERIFY
        self.log("release_confirmed")

    def placement_verified(self):
        assert self.phase == Phase.VERIFY

        box_id = self.target
        self.boxes[box_id].stacked = True
        self.completed.append(box_id)

        # Reset only after verified placement.
        self.lift_failures[box_id] = 0
        self.log("placement_verified")

        self.target = None
        self.phase = Phase.SELECT

    def placement_failed(self):
        assert self.phase == Phase.VERIFY

        # No assumption that the failed box is still graspable.
        # Re-observe the scene before trying again.
        self.log("placement_failed")
        self.target = None
        self.phase = Phase.SELECT

    def retry_deferred(self):
        """Re-enable deferred boxes after a scene change/reassessment."""
        self.deferred.clear()
        self.log("deferred_boxes_reenabled")
