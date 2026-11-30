# ContactWM — Contact-Conditioned Object-Centric World Models for Visual Robotic Manipulation

> Research project for CIS 6280, University of Pennsylvania. Working project name; add team authors, repository URL and approved distribution terms before publication.

ContactWM investigates how learned, action-conditioned physical dynamics can support long-horizon visual manipulation. In a simulated four-object stacking task, the frozen structured agent achieves **2.82 mean peak boxes**, compared with **1.379** for the original diffusion-policy/JEPA planning baseline. The agent operates from two RGB cameras and executed commands; it does not consume simulator object state at inference. It combines learned dynamics with a calibrated scripted feedback controller, rather than claiming an end-to-end learned policy.

![Architecture of ContactWM](docs/architecture.png)



## Demonstrations

### Four-object stacking

The following selected demonstrations use the frozen
ContactWM agent. Both episodes reproduce their archived
official evaluation outcomes and retain all four boxes
at termination. Videos are accelerated 8x.

| Scene 101310 | Scene 102307 |
|:---:|:---:|
| ![](docs/demos/contactwm_scene_101310.gif) | ![](docs/demos/contactwm_scene_102307.gif) |
| Peak: 4, Final: 4 | Peak: 4, Final: 4 |

### Comparison on the same scene

| Original baseline | ContactWM |
|:---:|:---:|
| ![](docs/demos/baseline_scene_100057.gif) | ![](docs/demos/contactwm_scene_100057.gif) |
| Peak: 1, Final: 1 (archived baseline) | Peak: 3, Final: 3 |

These are selected qualitative examples, not aggregate
evaluation statistics.

[ContactWM replay verification manifest](docs/demos/manifest.json)


## Results

| Metric | Archived original baseline | Frozen structured agent |
|---|---:|---:|
| Mean peak boxes | 1.379 | **2.820** |
| Mean final boxes | 1.140 | **2.170** |
| Reached at least 3 boxes | 9.78% | **64.33%** |
| Reached 4 boxes | 2.22% | **23.67%** |

Official protocol: 300 validation scenes, sampling seeds 0, 2 and 3, target count 4, horizon 1795 ticks. The structured method produced identical outcomes across the three sampling seeds, so the 900 evaluations are not 900 independent scenes. Peak count and final count are distinct. The relative increase in mean peak count over the archived original baseline is approximately 104.5%. Course rubric reference scores (1.27 and 1.41) are separate from this archived comparison.

## Method

1. Detect stereo candidates from tiled 128×256 RGB observations; initialize object slots, approximate sizes and material labels from RGB after scripted homing.
2. Predict object positions and three contact-mode probabilities (supported, held, free) using an action-conditioned backbone and temporal residual. The held motion expert incorporates commanded hand displacement.
3. Associate candidates using predicted locations, color penalties and stereo residuals; fuse associated observations with the predicted state. Unassociated objects propagate under the model.
4. Build estimated poses, bounds, contacts and support relations, with a learned membership verifier at the selection interface.
5. Supply the estimated physical state to a calibrated scripted feedback controller with stack-protecting recovery and early failed-lift detection. Execute five 25-dimensional actions per block.

The deployment path uses the separate structured dynamics and measurement checkpoints, not JEPA latent candidate ranking or diffusion policy sampling, even though the official evaluator command retains those checkpoint arguments. Training uses simulated supervision; the privileged teacher is a diagnostic/training resource only. Document the exact data provenance and checkpoint rights before external distribution.

## Controlled dynamics ablation

On a separate 30-scene final-stable-height diagnostic, with the controller and other components held fixed:

| Dynamics variant | Mean final stable height (cm) |
|---|---:|
| Full temporal model | **16.30** |
| Contact-conditioned backbone | 10.60 |
| Action masked | 3.63 |
| Persistence | 0.00 |

Action masking is a model-input intervention and may be out of distribution. This diagnostic is not the official peak-box metric. The evidence supports a causal role for dynamics in the tested feedback system, not a claim that every improvement over the original planner comes solely from the world model.

## Reproduce the frozen release

The repository's existing setup and course simulator requirements must be satisfied. Keep the original README/setup instructions until they have been reviewed and merged into this document. Run from repository root:

```bash
GPU=0 WORKERS=2 bash releases/structured-wm-2.82/evaluate.sh
```

The launcher runs the unmodified evaluator for the official protocol and summarizes against the archived baseline. It expects the original relative checkpoint paths, calibration assets and experiment-model locations. Do not relocate these files without updating and regression-testing a separate release. Checkpoints, simulator assets and evaluation data may require authorized access and separate downloads; availability and license must be verified.

### Evidence and implementation paths (existing repository)

| Path | Purpose |
|---|---|
| `assignment/training/planning/structured_agent.py` | Frozen structured inference and controller interface |
| `assignment/training/planning/structured_calibrate.py` | Calibration implementation |
| `assignment/training/planning/structured_calibration.json` | Calibration parameters |
| `releases/structured-wm-2.82/` | Versioned launcher, metadata, regression and summary tooling |
| `experiments/official_structured_frozen/20261129T030408Z/` | Official method results |
| `experiments/overnight_baseline_300/` | Archived baseline results |
| `experiments/task_aligned_planning/final_performance_benchmark/structured_wm/frozen_dynamics_ablation_v1/20261128T171052Z/` | Dynamics ablation |

## Limitations

The system uses a calibrated scripted executor and simulation-supervised learned components. It is not a general-purpose robot policy. Missing associated observations are a major failure mode: earlier natural-history captures show mean localization errors of 0.76 cm with associated measurements and 14.99 cm without them. These are separate diagnostic trajectories, not official evaluation statistics. Association failure is not synonymous with physical occlusion. Rejected verifier, contact-refresh, fusion and anchoring interventions were retained as negative results rather than promoted.

## Acknowledgments and distribution

Add the complete team author list, course staff/benchmark attribution, citations to the original policy and world-model baselines, and permitted licenses. Do not publish course solutions, assets, credentials, proprietary weights or datasets without authorization. No license is granted by this draft. AI assistance was used for code exploration, experiment scripting, analysis and documentation; team members should review, verify and amend this disclosure to accurately reflect the project.


## Original setup instructions

See [README.course.md](README.course.md).

The frozen evaluated implementation is preserved at
commit `ef86596`. Its original integrity manifest includes
the original README, preserved in that commit.
