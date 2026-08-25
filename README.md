# Reproducing an Imitation Learning Baseline on PushT

Reproducing and evaluating a **Diffusion Policy** on the **PushT** manipulation
benchmark using [LeRobot](https://github.com/huggingface/lerobot). The goal is
not novelty but understanding: train a robot policy from human demonstrations,
measure whether it actually completes the task on unseen start states, and
diagnose *why* it fails.

> Project 2 of a summer robotics program. Pipeline:
> **dataset → policy → training → evaluation → failure analysis.**

## The task

PushT: a round pusher must push a T-shaped block onto a fixed target region
within 300 simulation steps. An episode **succeeds** when the block covers
≥ 95% of the target. Simple to state, but it captures the essence of
manipulation — contact dynamics, multiple valid strategies, and errors that
compound over time.

- **Observations:** 96×96 RGB image + 2D pusher position (multimodal, no language)
- **Actions:** a chunk of 16 future 2D pusher targets (8 executed before re-planning)
- **Policy:** Diffusion Policy (ResNet-18 encoder + U-Net diffusion head), the
  SOTA imitation baseline on PushT
- **Objective:** denoising diffusion loss (DDPM, ε-prediction) — behavior
  cloning realized as conditional action generation

## Current results

50 held-out episodes per policy (evaluation seeds 1000+, training seed 42).

| Policy | Success rate | Avg best coverage | Median coverage |
|---|---|---|---|
| Reference (500k steps) | 48% | 0.924 | 1.000 |
| Ours (40k steps) | 18% | 0.623 | 0.658 |
| Ours (80k steps) | 24% | 0.669 | 0.736 |
| Ours (200k steps) | *in progress* | — | — |

![Success rate](outputs/figures/fig1_success_rate.png)

![Success vs. training steps](outputs/figures/fig4_compute_curve.png)

**Reading the results:** the reference scoring a plausible 48% validates the
evaluation harness, so our numbers are real measurements. Training clearly helps
(18% → 24%, median coverage 0.658 → 0.736). The remaining gap is compute — our
models saw a fraction of the reference's 500k steps on identical data, protocol,
and seeds. See the [failure analysis](reports/phase4_failure_analysis.md) for
the taxonomy (dominant failure = compounding error; a distinct undertrained
"wrong-goal" mode; a shared near-miss precision ceiling).

## Repository structure

```
tools/          Deterministic Python tools (setup, data, train, eval, figures)
notebooks/      phase3_evaluation_colab.ipynb — GPU training & evaluation on Colab
workflows/      The SOP this project follows
reports/        Report draft (.docx) + Phase 4 failure analysis
outputs/figures/  Generated figures (result bars, strip plot, compute curve, frame strips)
PROGRESS_LOG.md   Full dated log of every step, decision, and bug fixed
CLAUDE.md         Project operating instructions (WAT architecture)
```

## How to reproduce

The local machine is CPU-only; all GPU work runs on Google Colab, with
checkpoints mirrored to Google Drive during training.

1. **Environment & data** (local):
   ```bash
   python tools/setup_robotics_env.py --track lerobot
   python tools/download_dataset.py
   ```
2. **Train & evaluate** (Colab): open `notebooks/phase3_evaluation_colab.ipynb`,
   set runtime to a **T4 GPU**, and run top to bottom. It evaluates the reference
   checkpoint, trains/resumes our model, evaluates it, and downloads
   `phase3_results.zip`.
3. **Aggregate results & figures** (local):
   ```bash
   python tools/evaluate_policy.py --from-json <eval_info.json> --label <name>
   python tools/generate_figures.py
   ```

Pinned for reproducibility: `lerobot==0.5.1`, `gym-pusht`, `pymunk<7`; training
seed 42, eval seeds 1000+, batch 64. (Checkpoints and rollout videos live on
Google Drive, not in this repo — see `.gitignore`.)

## Status

- ✅ Environment & data pipeline; training to 80k; evaluation of reference, 40k, 80k; failure taxonomy for 40k
- 🔄 Training 80k → 200k; evaluation of the 200k checkpoint to complete the compute curve
- ⬜ Refresh failure taxonomy on the 200k model; final report and presentation

## Acknowledgements

Built on [LeRobot](https://github.com/huggingface/lerobot),
[gym-pusht](https://github.com/huggingface/gym-pusht), and the
[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) method (Chi et al., 2023).
