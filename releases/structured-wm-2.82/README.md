# RoboStack: Structured World Model — Official 2.82 Release

## Results

| Metric | Reproduced baseline | Structured agent |
|---|---:|---:|
| Mean peak boxes | 1.3789 | 2.82 |
| Mean final count | 1.14 | 2.17 |
| Reached four boxes | 2.22% | 23.67% |
| Full success | 1.56% | 20.33% |
| Mean agent time (seconds) | 25.4453 | 3.6916 |

Released baselines: 1.27 without planning and 1.41 with planning.

Official evaluation: 300 validation scenes, sampling seeds 0, 2, 3,
target count 4, horizon 1795. Total 900 episodes.

The deterministic method ignores the sampling seed, so the three
evaluations cover the same 300 distinct scenes.

The archived compute ratio is provisional until comparable
baseline hardware and execution conditions are confirmed.

## Installation

From the repository root:

```bash
bash scripts/setup.sh
source .venv/bin/activate
export MUJOCO_GL=egl
```

The five custom trained models and fixed calibration are included.
Load checkpoints only from trusted sources.

For comparison with the released baseline, download the official
models and goals using assignment/training/README.md.

## Verify

```bash
sha256sum -c releases/structured-wm-2.82/SHA256SUMS
MUJOCO_GL=egl PYTHONPATH="$PWD" .venv/bin/python releases/structured-wm-2.82/regression.py
```

The exact action regression is intended for the original evaluation
environment. Different numerical libraries or rendering backends
may produce differences.

## Reproduce the official benchmark

```bash
GPU=0 WORKERS=2 bash releases/structured-wm-2.82/evaluate.sh
```

The custom agent does not load the released JEPA or diffusion
checkpoints. Their arguments preserve the official CLI convention.

## Method and disclosures

Two RGB views, action history, stereo object tracking,
contact-conditioned world-model dynamics, temporal residual
prediction, learned stack verification, stack-preserving recovery
and early-lift failure detection.

The controller uses scripted manipulation primitives operating on
estimated physical state. Model training uses privileged supervision.
Fixed robot and camera calibration was generated offline using
non-evaluation calibration scenes. There is no live simulator access,
scene reconstruction from seeds or archived result access in inference.

Only the official evaluator's agent factory is modified.

The world model contributes to belief prediction; successful
candidate ranking remains an open research experiment.

## Limitations

Occlusion, identity ambiguity, failed grasps, inaccurate contact
estimation and unstable placements remain important failure modes.

## AI use

ChatGPT assisted with experimental design, implementation, debugging,
analysis and deployment consolidation. The authors execute and
verify experiments and are responsible for reported results.

## Official evidence

Method: experiments/official_structured_frozen/20261129T030408Z/

Baseline: experiments/overnight_baseline_300/
