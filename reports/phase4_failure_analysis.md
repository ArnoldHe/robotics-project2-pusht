# Phase 4 — Failure Analysis (ours, 40k-step Diffusion Policy)

**Task:** PushT. **Eval:** 50 episodes, held-out seeds (1000+), success = ≥95% target coverage within 300 steps.
**Result:** 18% success (9/50). This document classifies *why* the other 41 episodes failed.

Evidence: 10 rendered rollout videos (episodes 0–9), plus the per-episode
coverage records for all 50 episodes. Failure buckets defined by best coverage
reached: **total** (<0.3), **partial** (0.3–0.9), **near-miss** (≥0.9).

---

## Table 1 — Per-video classification (the 10 rendered rollouts)

| Episode | Outcome | Best coverage | Failure type | What happened on screen |
|---|---|---|---|---|
| ep3 | Success | 1.00 | — | Approaches T, rotates and nudges it fully onto target. Clean multi-step manipulation. |
| ep5 | Success | 1.00 | — | Controlled push to full coverage. |
| ep7 | Success | 1.00 | — | Controlled push to full coverage. |
| ep1 | Fail | 0.00 | **Wrong-goal (undertrained)** | Pusher engages the block but drives it *up and away* from the target, which sits untouched. Confident motion, wrong direction. |
| ep4 | Fail | 0.41 | **Compounding error** | Gets partial overlap, then oscillates in place without completing the alignment. |
| ep9 | Fail | 0.52 | **Compounding error** | Pushes and over-rotates the block; ends partially on target but mis-oriented, can't recover. |
| ep6 | Fail | 0.58 | **Compounding error** | Works the block around but over-rotates it; final pose misaligned. |
| ep0 | Fail | 0.62 | **Compounding error** | Real progress toward target, then final position/orientation drifts off; stalls partway. |
| ep2 | Fail | 0.98 | **Near-miss (precision)** | Reaches near-full coverage, cannot close the final ~2%. |
| ep8 | Fail | 0.99 | **Near-miss (precision)** | Near-perfect alignment, tiny sustained residual keeps it under the bar. |

**Video sample:** 7 failures — 1 wrong-goal, 4 compounding error, 2 near-miss.

---

## Table 2 — Population failure profile (all 50 episodes, from coverage records)

| Bucket | Ours (40k) | Reference (500k) |
|---|---|---|
| Near-miss (≥0.9) | 12 | 20 |
| Partial (0.3–0.9) | 16 | 4 |
| **Total failure (<0.3)** | **13** | **2** |
| (Successes) | 9 | 24 |

The 10-video sample mirrors this population profile (mostly partial + a
distinct total-failure mode + some near-misses), so it is representative.

---

## Table 3 — Matched-seed evidence (same start state, both policies)

On the **13 episodes where our model totally fails** (<0.3 coverage), the
reference's coverage on the *identical* start states:

`[1.0, 1.0, 1.0, 0.63, 1.0, 1.0, 0.56, 0.96, 1.0, 1.0, 0.9, 0.96, 0.17]`

→ The reference solves ~11 of 13. Coverage correlation across all 50 matched
seeds is only **r = 0.24** (weak) — the two policies do *not* find the same
episodes hard.

---

## Conclusions (the failure taxonomy)

**Dominant failure mode:** *compounding error* — the largest failure bucket
(16/50 partial) shows the policy making real progress, then over-rotating or
mis-aligning the block into a state it can't recover from. This is the
signature weakness of imitation learning: the policy's own small errors carry
it into configurations absent from the human demonstrations, where it has no
learned corrective response.

**Distinctive failure mode vs. the reference:** a *"totally lost" / wrong-goal*
mode — 13 episodes under 0.3 coverage (vs. the reference's 2), exemplified by
ep1, where the policy confidently pushes the block the wrong direction. The
matched-seed analysis shows the reference solves these same start states, so
these are **not intrinsically hard tasks** — they are regions of the state
space the 40k-step model has not yet learned. Root cause: undertraining, not
task difficulty or a broken method.

**A ceiling shared with the reference:** *near-miss / precision failures*
(ep2, ep8 at 0.98–0.99). The reference fails the same way (its ep0/ep8 are
0.97–0.98 near-misses). Because both policies plateau just under the threshold,
this reflects the demonstration data (humans stopped refining once the block
looked "done") and the strict ≥95% success bar — **not** a flaw unique to our
model. More training will not fix these; more/finer demonstrations might.

**Research questions raised:**
1. Is the ≥95% coverage threshold measuring policy skill or a demonstration
   habit? The reference reaches ≥0.9 coverage on 44/50 episodes but "succeeds"
   on only 24.
2. Would additional demonstrations of recovery and fine-alignment states help
   more than additional training steps? The compounding-error and near-miss
   buckets point to a data-coverage limit, not just a compute limit.

**Prediction for the 80k checkpoint:** more training should first eliminate the
"totally lost" episodes (converting the 13 sub-0.3 failures into partial/near-
miss), so median coverage should rise faster than the binary success rate. If
the total-failures persist instead, that indicates a data-coverage problem more
steps won't solve.
