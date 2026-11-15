import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

INPUT = Path("experiments/object_recovery/rgb_detections.csv")
OUTPUT = Path("experiments/object_recovery")

SCENES = (100164, 100175)
COLORS = ("blue", "orange", "purple")

# Initial experimental thresholds in image pixels.
# These are not validated deployment thresholds.
MAX_ASSOCIATION_DISTANCE = 20.0
MIN_TRACK_LENGTH = 5
MIN_PREVIOUS_MOTION = 2.0
MIN_DOWNWARD_JUMP = 6.0
MAX_SETTLED_MOTION = 2.0
SETTLE_FRAMES = 3


def load_detections():
    grouped = defaultdict(list)

    with INPUT.open() as f:
        for row in csv.DictReader(f):
            scene = int(row["scene"])
            camera = int(row["camera"])
            step = int(row["step"])
            color = row["color"]

            d = {
                "step": step,
                "x": float(row["cx"]),
                "y": float(row["cy"]),
                "area": int(row["area"]),
            }

            grouped[(scene, camera, color, step)].append(d)

    return grouped


def build_tracks(grouped, scene, camera, color):
    steps = sorted({
        key[3]
        for key in grouped
        if key[:3] == (scene, camera, color)
    })

    tracks = []
    active = []
    next_id = 0

    for step in steps:
        detections = grouped.get(
            (scene, camera, color, step), []
        )

        # Build all possible assignments.
        pairs = []

        for ti, track in enumerate(active):
            last = track["points"][-1]

            for di, det in enumerate(detections):
                distance = np.hypot(
                    det["x"] - last["x"],
                    det["y"] - last["y"],
                )

                area_ratio = (
                    max(det["area"], last["area"])
                    / max(1, min(det["area"], last["area"]))
                )

                if (
                    distance <= MAX_ASSOCIATION_DISTANCE
                    and area_ratio <= 3.0
                ):
                    # Penalize large appearance changes.
                    cost = distance + 2.0 * abs(
                        np.log(area_ratio)
                    )
                    pairs.append((cost, ti, di))

        pairs.sort()

        matched_tracks = set()
        matched_detections = set()

        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_detections:
                continue

            active[ti]["points"].append(detections[di])
            matched_tracks.add(ti)
            matched_detections.add(di)

        # End unmatched tracks.
        new_active = []

        for ti, track in enumerate(active):
            if ti in matched_tracks:
                new_active.append(track)

        # Start new tracks.
        for di, det in enumerate(detections):
            if di not in matched_detections:
                track = {
                    "id": next_id,
                    "scene": scene,
                    "camera": camera,
                    "color": color,
                    "points": [det],
                }
                next_id += 1
                tracks.append(track)
                new_active.append(track)

        active = new_active

    return [
        t for t in tracks
        if len(t["points"]) >= MIN_TRACK_LENGTH
    ]


def detect_events(track):
    pts = track["points"]
    events = []

    # Require two observations before a candidate displacement,
    # followed by three observations used to test settling.
    for i in range(2, len(pts) - SETTLE_FRAMES):
        before = pts[i - 1]
        after = pts[i]

        dy = after["y"] - before["y"]
        dx = after["x"] - before["x"]

        # Image y grows downward.
        if dy < MIN_DOWNWARD_JUMP:
            continue

        # Require the component to have moved previously.
        previous = pts[i - 2]
        previous_motion = np.hypot(
            before["x"] - previous["x"],
            before["y"] - previous["y"],
        )

        if previous_motion < MIN_PREVIOUS_MOTION:
            continue

        future = pts[i:i + SETTLE_FRAMES + 1]

        # Check absolute displacement across the settle window,
        # not individual frame velocities.
        settle_displacement = max(
            np.hypot(
                p["x"] - after["x"],
                p["y"] - after["y"],
            )
            for p in future[1:]
        )

        if settle_displacement > MAX_SETTLED_MOTION:
            continue

        events.append({
            "scene": track["scene"],
            "camera": track["camera"],
            "color": track["color"],
            "track": track["id"],
            "fall_start": before["step"],
            "fall_end": after["step"],
            "confirmed_step": future[-1]["step"],
            "dx": dx,
            "dy": dy,
            "settle_motion": settle_displacement,
            "x": after["x"],
            "y": after["y"],
        })

    return events


def main():
    grouped = load_detections()
    tracks = []
    events = []

    for scene in SCENES:
        for camera in (0, 1):
            for color in COLORS:
                current = build_tracks(
                    grouped, scene, camera, color
                )

                tracks.extend(current)

                for track in current:
                    events.extend(detect_events(track))

    events.sort(
        key=lambda e: (
            e["scene"], e["fall_start"], e["camera"]
        )
    )

    print(f"[TRACKS] {len(tracks)} total")
    print(f"[EVENTS] {len(events)} single-camera candidates")

    for scene in SCENES:
        print(f"\n{'=' * 65}")
        print(f"SCENE {scene}")
        print(f"{'=' * 65}")

        scene_events = [
            e for e in events if e["scene"] == scene
        ]

        for e in scene_events:
            print(
                f"camera={e['camera']} "
                f"color={e['color']:7s} "
                f"track={e['track']:3d} "
                f"fall={e['fall_start']:4d}"
                f"->{e['fall_end']:4d} "
                f"confirmed={e['confirmed_step']:4d} "
                f"dy={e['dy']:5.1f} "
                f"settle={e['settle_motion']:4.1f}"
            )

        # Two-camera confirmation requires the same color and
        # approximately synchronized displacement. It does not
        # yet establish unique object identity.
        stereo = []

        for a in scene_events:
            if a["camera"] != 0:
                continue

            for b in scene_events:
                if b["camera"] != 1:
                    continue

                if a["color"] != b["color"]:
                    continue

                if abs(
                    a["fall_end"] - b["fall_end"]
                ) > 5:
                    continue

                stereo.append((a, b))

        print("\nTWO-CAMERA CANDIDATES:")

        if not stereo:
            print("  None")
        else:
            seen = set()

            for a, b in stereo:
                key = (
                    a["color"],
                    a["fall_end"],
                    b["fall_end"],
                )

                if key in seen:
                    continue
                seen.add(key)

                print(
                    f"  color={a['color']} "
                    f"camera0={a['fall_start']}"
                    f"->{a['fall_end']} "
                    f"camera1={b['fall_start']}"
                    f"->{b['fall_end']} "
                    f"confirmed_by="
                    f"{max(a['confirmed_step'], b['confirmed_step'])}"
                )

    out = OUTPUT / "drop_candidates.csv"

    if events:
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(events[0].keys())
            )
            writer.writeheader()
            writer.writerows(events)

    print(f"\n[SAVED] {out}" if events else
          "\n[INFO] No candidates found.")


if __name__ == "__main__":
    main()
