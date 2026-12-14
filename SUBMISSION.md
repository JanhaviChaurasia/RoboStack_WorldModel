# ContactWM: Contact-Conditioned Hierarchical World Models for Robotic Stacking

CIS 6280 — Fall 2026, University of Pennsylvania

**Authors:** Janhavi Chaurasia, Sumukh Shrote and Yohan Vinu

**Track:** Training

## Overview

ContactWM combines persistent object-centric visual belief estimation,
contact-conditioned learned dynamics, temporal correction, relational
stack verification, and closed-loop manipulation.

The hierarchical extension ranks candidate manipulation options using
learned predictions of macro-action outcomes. Recovery-aware planning
restricts repeated interventions unless estimated stable assembly grows.

## Benchmark results

300 validation scenes, sampling seeds 0, 2 and 3,
900 episodes per configuration.

| Method | Mean peak | Mean final | Agent seconds/episode | Compute ratio |
|---|---:|---:|---:|---:|
| Course policy reference | 1.2700 | - | - | - |
| Course planning reference | 1.4100 | - | - | - |
| Reproduced course planner | 1.3789 | 1.1400 | 25.4453 | 1.000 |
| Contact-Conditioned Belief Control | 2.8200 | 2.1700 | 3.6916 | 0.145 |
| One-Step Hierarchical Planning | 2.7600 | 2.2133 | 1.2481 | 0.049 |
| Two-Step Hierarchical Planning | 2.7367 | 2.1500 | 1.2473 | 0.049 |
| Recovery-Aware Hierarchical Planning | 2.8000 | 2.2233 | 1.2430 | 0.049 |

Contact-Conditioned Belief Control achieves the highest peak count.
Recovery-Aware Hierarchical Planning achieves the highest final count.

The final recovery-aware evaluation was performed using the official
evaluation loop, scene selection, metrics and JSON writer, extending
only agent construction.

All nine checked episode outcome metrics agree exactly with the
earlier research-wrapper evaluation across all 900 episodes.

The one-step and two-step results were obtained using research
wrappers around the official episode evaluator.

All reported evaluations were performed on the same workstation
with an NVIDIA GeForce RTX 5060 Laptop GPU (8 GB).
Compute ratios use the reproduced course planner's measured mean
agent time of 25.4453 seconds per episode. All proposed configurations
satisfy the course's 3x compute limit.

## Installation

Follow the course repository environment installation instructions.

Download the externally distributed course checkpoints if necessary:

    hf download YongYong/cis6280-stack-world-models-v2 \
        policy/df-smwm-c1-sigma04/policy.pt \
        jepa/smwm-c3/model.pt \
        --local-dir checkpoints

Our trained ContactWM and hierarchical model checkpoints are included.
No additional training is required for inference.

## Verify frozen release

    sha256sum -c releases/structured-wm-2.82/SHA256SUMS

## Evaluation

Activate the project Python environment and run from the repository root.

    P=checkpoints/policy/df-smwm-c1-sigma04/policy.pt
    W=checkpoints/jepa/smwm-c3/model.pt

### Contact-Conditioned Belief Control

    python -m assignment.training.planning.evaluate "$P" \
        --world-model "$W" \
        --scenes 300 --target-count 4 --horizon 1795 \
        --sample-seeds 0 2 3 --gpus 0 --workers 2 \
        --configs '{"planner":"structured_frozen"}' \
        --out-dir submission_runs/reproduce-belief-control

### Recovery-Aware Hierarchical Planning

    python -m experiments.contact_tdmpc.submission_evaluate "$P" \
        --world-model "$W" \
        --scenes 300 --target-count 4 --horizon 1795 \
        --sample-seeds 0 2 3 --gpus 0 --workers 2 \
        --configs '{"planner":"hierarchical-recovery"}' \
        --out-dir submission_runs/reproduce-recovery-aware

The submission adapter also supports hierarchical-one-step and
hierarchical-two-step as planner configurations. Use separate
output directories for each configuration.

### Reproduced course planning baseline

    hf download YongYong/cis6280-stack-datasets-v2 \
        --repo-type dataset --local-dir dataset \
        --include 'goals/scripted-val300-every80/*'

    python -m assignment.training.planning.evaluate "$P" \
        --world-model "$W" --kind goal \
        --goals dataset/goals/scripted-val300-every80/goals.npz \
        --scenes 300 --target-count 4 --horizon 1795 \
        --sample-seeds 0 2 3 --gpus 0 --workers 2 \
        --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
        --out-dir submission_runs/reproduce-baseline

## Evaluation evidence

- [Final recovery-aware official results](submission_runs/recovery-aware-hierarchical/)
- [Original belief-control results](experiments/official_structured_frozen/20261129T030408Z/official_method/)
- [Reproduced course baseline](experiments/overnight_baseline_300/)
- [One-step hierarchical results](experiments/contact_tdmpc/runs/official_expanded_hrwm_d1_v9_final/)
- [Two-step hierarchical results](experiments/contact_tdmpc/runs/official_expanded_hrwm_d2_v9_final/)
- [Archived recovery-aware results](experiments/contact_tdmpc/runs/official_expanded_hrwm_d1_recovery_v11/)

Each benchmark contains separate reports for sampling seeds 0, 2 and 3.

## Implementation

- `assignment/training/planning/structured_agent.py`: visual belief controller.
- `experiments/contact_tdmpc/submission_evaluate.py`: hierarchical planner.
- `experiments/contactwm_mpc/hrwm_probabilistic_v1.py`: macro-action world model.
- `experiments/contact_tdmpc/expanded_hrwm_v9.py`: hierarchical model training.
- `experiments/contact_tdmpc/runs/expanded_hrwm_v9/`: trained ensemble.
- `releases/structured-wm-2.82/`: frozen original release.

Historical training and diagnostic scripts are retained. Some require
additional locally collected trajectory archives not included in Git.

## Integrity and limitations

Deployment uses RGB camera observations, previous commands and internal
bookkeeping. The agent reset ignores the episode seed.

Privileged physical quantities were used during offline training,
data collection and diagnostic oracle experiments.

The manipulation controller is scripted and operates on estimated
physical state. Hierarchical planning uses learned macro-action
predictions rather than an internal physics simulator.

Later hierarchical variants were developed adaptively after inspection
of earlier validation results. The reported validation benchmark is
not an independent generalization test.

## AI use

OpenAI ChatGPT assisted with research brainstorming, experimental
design, implementation, debugging, terminal scripts, analysis and
report preparation. Experiments were executed on the local workstation,
and reported measurements come from saved evaluation artifacts.

