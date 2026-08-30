# Project 2 — Progress Log & Explainer

> **What this document is:** a running log of every step we take on Project 2
> (Imitation Learning Baseline, Track B: LeRobot), *why* we took it, and what we
> learned. Read top-to-bottom to follow the whole project; each entry is dated.

---

## The big picture (read this first)

Project 2's goal is to move from "I can use a simulator" to "I can **train and
evaluate a robot policy**." The full pipeline we're reproducing is:

```
dataset/benchmark  →  policy  →  training  →  evaluation  →  failure analysis
   (Phase 1)                      (Phase 2)     (Phase 3)      (Phase 4)
```

**Our concrete setup:**
- **Framework:** LeRobot 0.5.1 (HuggingFace's robotics ML library)
- **Task:** PushT — a 2D manipulation task where a round pusher must push a
  T-shaped block onto a target zone. An episode "succeeds" when the block
  overlaps the target region enough (≥95% coverage) within 300 steps.
- **Dataset:** `lerobot/pusht` — ~200 human teleoperation demonstrations
  (image + agent position observations, 2D action = target pusher position)
- **Policy:** Diffusion Policy — the state-of-the-art imitation learning
  baseline on PushT. Instead of predicting one action directly, it learns to
  *denoise* a chunk of future actions, which handles multimodal demonstrations
  well (two humans might push the block along different but equally valid paths).

**Hardware reality (important):** the local machine is **CPU-only**. Training
and evaluation rollouts are compute-heavy, so all heavy compute now runs on
**Google Colab (free GPU)**. The local machine's job is: prepare tools and
configs, and aggregate/analyze results that come back from Colab.

---

## Where things stood before today (recap of Phases 1–2)

**2026-06-25 — Phase 1: Environment & data pipeline (done)**
- `tools/setup_robotics_env.py` verified: Python 3.13.5, torch 2.10 (CPU),
  lerobot 0.5.1, HuggingFace Hub connectivity. Recorded in `.tmp/env_check.json`.
- `tools/download_dataset.py` pulled `lerobot/pusht` and documented its
  structure in `.tmp/dataset_summary.json`.

**2026-06-25 — Phase 2: Baseline training (dry run only)**
- `tools/train_baseline.py` was debugged through three failed attempts (wrong
  CLI format for lerobot 0.5.x, output-dir collision, missing `push_to_hub`
  flag) — each fix is documented in the workflow's troubleshooting section.
  This is the self-improvement loop working as intended.
- The 4th run **succeeded**: 50 steps, batch 8, seed 42, CPU, loss 0.840.
- **Crucial caveat:** that run was a *pipeline verification*, not real training.
  It used `--save_checkpoint=false`, so **we have no trained model weights**.
  A real Diffusion Policy run needs ~80k–200k steps — roughly 8–12 hours on
  this CPU, but well under an hour per 20k steps on a Colab GPU.

---

## 2026-07-03 — Phase 3 kickoff: Standardized Evaluation

### What "evaluation" means here, and why it's its own phase

Training loss tells you the policy imitates the dataset well *on the dataset*.
It tells you almost nothing about whether the robot **completes the task**.
Evaluation closes that gap: we load a policy checkpoint, drop it into the live
PushT simulator with **fresh random initial conditions** it never saw during
training, and measure what actually happens over many episodes.

The metrics we collect (required by the workflow SOP):
- **Success rate (%)** — the headline number: fraction of episodes where the
  block reaches the target. This is `pc_success` in lerobot's output.
- **Average max reward** — PushT's reward is target-coverage (0 to 1), so this
  shows *how close* the policy gets even when it fails. A policy with 40%
  success but 0.9 avg coverage is very different from one at 40% / 0.5.
- **Rollout videos** — lerobot renders episodes to MP4 so we can *watch*
  failures. This feeds Phase 4 (failure taxonomy).
- **Held-out generalization** — we use a different seed family for evaluation
  (seed 1000+) than training (seed 42), so every start state is unseen.

### Decisions made today, and the reasoning

1. **All rollouts run on Google Colab.** Confirmed the local machine is
   CPU-only *and* is missing `gym_pusht` (the simulator package). Rather than
   fight a slow local install, we standardize: **Colab = compute, local =
   orchestration & analysis.** This mirrors how real labs separate
   workstations from cluster jobs.

2. **We evaluate TWO policies, not one:**
   - **Reference:** `lerobot/diffusion_pusht` — the official pretrained
     checkpoint published by the LeRobot team (trained ~200k steps). Evaluating
     it first (a) validates our evaluation pipeline against a known-good model,
     and (b) gives us the "paper number" our own model should approach.
   - **Ours:** trained from scratch on Colab (Phase 2 completion, 20k–80k
     steps). Comparing ours vs. reference quantifies the gap from our smaller
     compute budget.

   *Why this order matters:* if we evaluated only our own model and got 5%
   success, we couldn't tell whether the model is bad or the evaluation is
   broken. The reference checkpoint disambiguates that.

3. **Verified the exact eval CLI from lerobot 0.5.1 source** (not docs, which
   drift): `python -m lerobot.scripts.lerobot_eval --policy.path=<hub-id-or-dir>
   --env.type=pusht --eval.n_episodes=50 --eval.batch_size=10 --seed=1000`.
   Results land in `<output_dir>/eval_info.json` with per-episode records and
   an `aggregated` block. Constraint discovered: `batch_size` must be ≤
   `n_episodes` (it's the number of parallel simulator instances).

### What was built today

| Artifact | Purpose |
|---|---|
| `PROGRESS_LOG.md` | This document — updated at every step |
| `tools/evaluate_policy.py` | Phase 3 tool: runs eval locally if possible, builds the exact Colab command otherwise, and aggregates any `eval_info.json` into `.tmp/evaluation_results.md` (the SOP's required results table) |
| `notebooks/phase3_evaluation_colab.ipynb` | The Colab notebook: installs lerobot on GPU, evaluates the reference checkpoint, optionally trains our own baseline, evaluates it, and packages results for download |
| Workflow update | Phase 3 section rewritten to reflect the Colab split + verified CLI |

### How the pieces fit (the round trip)

```
┌─ LOCAL (this machine) ─────────────┐   ┌─ GOOGLE COLAB (GPU) ─────────────┐
│ 1. evaluate_policy.py --dry-run    │   │ 2. Run phase3_evaluation_colab   │
│    → prints the exact command      │──▶│    .ipynb top to bottom          │
│                                    │   │    → eval_info.json + videos     │
│ 4. evaluate_policy.py              │   │ 3. Download results zip          │
│    --from-json <downloaded file>   │◀──│    (or save to Google Drive)     │
│    → .tmp/evaluation_results.md    │   └──────────────────────────────────┘
└────────────────────────────────────┘
```

### Your action items (the Colab run)

1. Open [colab.research.google.com](https://colab.research.google.com), upload
   `notebooks/phase3_evaluation_colab.ipynb`.
2. Runtime → Change runtime type → **T4 GPU**.
3. Run cells top to bottom. Part A (reference eval, ~15–25 min) is required;
   Part B (train our own baseline, ~1–4 h depending on steps) is the Phase 2
   completion — run it if your Colab session allows.
4. The last cell produces `phase3_results.zip`. Download it and drop its
   contents into `.tmp/colab_results/` in this project.
5. Back here, run:
   `python tools/evaluate_policy.py --from-json .tmp/colab_results/<...>/eval_info.json --label <name>`
   for each result — that populates the official results table.

### Verification done before handing this to you

You should never trust an untested tool — so before writing this entry:
- `evaluate_policy.py --dry-run` was run locally: it prints the exact,
  source-verified eval command. ✅
- `evaluate_policy.py --from-json` was tested against a synthetic
  `eval_info.json` shaped exactly like lerobot's real output: it produced a
  correct `.tmp/evaluation_results.md` table (then the test entry was removed
  so your real results start clean). ✅
- Local *execution* mode correctly refuses to run (gym_pusht missing) and
  prints the Colab instructions instead of crashing. ✅ (by design)

**Status: Phase 3 infrastructure complete. The ball is in Colab's court** —
next entry gets written when your results zip comes back.

---

## 2026-07-03 — First Colab run: one bug found and fixed

**What broke:** Part A crashed immediately with
`OSError: libtorchaudio.abi3.so: undefined symbol: torch_dtype_float4_e2m1fn_x2`.

**Why (the lesson worth remembering):** compiled Python packages (torch,
torchaudio, torchvision) link against each other at *build* time. Installing
lerobot upgraded torch to 2.10, but Colab's preinstalled torchaudio was still
the one compiled against the older torch — so its C++ library asked for a
symbol the new torch no longer exports. The crash surfaced far from the cause:
lerobot → transformers → an audio loss function → `import torchaudio` → boom.
This "ABI mismatch" pattern is one of the most common failure modes in
GPU/Python environments; the tell is `undefined symbol` in a `.so` file.

**First fix attempt (failed):** `pip install -U torchaudio` — a reasonable
idea (bring the compiled stack back in sync) that turned out to be a no-op:
torchaudio's newest release is *older* than our torch, because the torchaudio
project stopped tracking torch versions. Lesson: `-U` silently does nothing
when there's nothing newer — always verify the version actually changed.

**Actual fix:** `pip uninstall -y torchaudio`. Nothing in our pipeline touches
audio; transformers imports torchaudio only *because it's installed* and skips
it cleanly when absent. Removing a broken optional dependency beats trying to
repair it. Baked into the notebook's install cell and the workflow's
troubleshooting section.

---

## 2026-07-03 — Second Colab bug: same disease, different limb

**What broke:** with torchaudio gone, the import chain got further and died in
lerobot's GR00T policy module: `TypeError: non-default argument 'backbone_cfg'
follows default argument`.

**Why:** Colab preinstalls `transformers`, and its version is newer than the
one lerobot 0.5.1 optionally pins (5.3.0). lerobot eagerly imports *every*
policy at startup — including GR00T, a policy we never use — and GR00T's config
dataclass is incompatible with the newer transformers.

**The diagnostic move that cracked it:** check the *known-good* environment.
The local machine runs lerobot fine — and it turns out transformers isn't
installed there at all. It's an optional dependency (only VLA-style policies
like GR00T/pi0/SmolVLA need it; Diffusion Policy doesn't), and lerobot skips
those modules cleanly when it's absent. So the fix that exactly reproduces the
verified-working configuration is: `pip uninstall -y transformers`.

**Pattern worth naming:** both Colab failures were *preinstalled packages we
don't use* colliding with lerobot's imports. On a shared image like Colab,
"remove the unused optional dep" beats version-juggling — it converges the
environment toward the minimal one you've already validated.

---

## 2026-07-03 — Third Colab issue: the official checkpoint is in an obsolete format

**What broke:** with the environment finally clean, eval got much further —
config printed, simulators built, model weights downloaded and loaded — then:
`FileNotFoundError: Could not find 'policy_preprocessor.json' on the
HuggingFace Hub at 'lerobot/diffusion_pusht'`.

**Why:** lerobot 0.5.x restructured checkpoints. Normalization statistics used
to live *inside* the model file; now they live in separate "processor" files
(`policy_preprocessor.json` + weights). The official PushT checkpoint was
published before that change and was never updated — we checked every branch
of the Hub repo via the API; none has the processor files. The earlier warning
about "unexpected keys: normalize_inputs.buffer_..." was the tell: those are
the old-style stats the new code no longer reads.

**Fix:** searched the Hub for PushT diffusion checkpoints *with* processor
files and found `danielsanjosepro/diffusion_pusht_v1` — same dataset
(`lerobot/pusht`), same architecture, 500k training steps, new format. Swapped
it in as the reference (one-line change in Part A).

**Honest trade-off, recorded for the report:** the reference is now a
community checkpoint, not the LeRobot team's. That slightly weakens the
"reproduce the published number" claim — but the eval numbers themselves will
validate it, and our *own* Part B checkpoint is unaffected (models trained
with 0.5.x write processor files natively). This is a common reality of fast-
moving ML frameworks: official artifacts lag the code. Worth a paragraph in
the final report's reproducibility section.

---

## 2026-07-03 — Fourth (and hopefully final) Colab issue: physics engine API break

**What broke:** the eval loop *started* this time (model + processors loaded,
"Stepping through eval batches: 0/5") and died at the very first simulator
reset: `AttributeError: 'Space' object has no attribute 'add_collision_handler'`.

**Why:** the PushT simulator (`gym_pusht`) is built on pymunk, a 2D physics
engine. pymunk 7.0 removed the 6.x collision-handler API, and gym-pusht
declares no upper version bound — so a fresh `pip install gym-pusht` happily
grabs the incompatible pymunk 7. This isn't Colab-specific; it would bite any
fresh install anywhere.

**Fix:** `pip install "pymunk<7"` — plus a version assert in the notebook's
install cell so it can't silently regress.

**Why the June setup never hit this:** the local machine installed its stack
in June, when pip still resolved pymunk to 6.x. Fresh environments drift;
pinned ones don't. This is *the* argument for lock files in reproducible
research — worth a line in the final report.

**Progress check across the four failures** — each died strictly deeper in
the stack, which is what converging on a working pipeline looks like:
1. torchaudio ABI → died at *import*
2. transformers version → died at *import*, one module later
3. old checkpoint format → died at *model loading*
4. pymunk 7 → died at *first simulator step* of the actual eval loop

---

## 2026-07-03 — Training reached 57k steps, then Colab's usage limit killed the session

**What happened:** Part B (our own training run) ran successfully for **57,000
steps** — nearly 3× the 20k default — before the free-tier GPU usage limit cut
the session. Because checkpoints lived only on the Colab VM's local disk, and
that disk is wiped when a session ends, the checkpoint was lost.

**The good news buried in this:** the training pipeline works end-to-end on
GPU (Phase 2's remaining question), and we now know empirically that a free
session allows roughly 3 hours / ~57k steps of this workload — useful for
planning.

**Fix (notebook reworked to be disconnect-proof):**
1. New Drive-mount cell at the top — everything persistent lives under
   `MyDrive/project2_phase3/`.
2. The training cell now runs training as a subprocess with a **background
   thread that mirrors the newest checkpoint to Drive every 10 minutes**.
   Worst case, a dead session costs 10 minutes of compute, not 3 hours.
3. A `RESUME = True` switch restores the Drive checkpoint onto a fresh VM and
   continues training (`--resume=true --config_path=...`, mechanics verified
   against lerobot 0.5.1 source).
4. Both eval cells rsync their results to Drive immediately after finishing.

**The general principle:** on preemptible compute (free Colab, spot instances,
shared clusters — most of what a researcher ever gets), assume the machine can
disappear at any moment, and design so that it costs you almost nothing when
it does. Checkpoint-and-mirror is the standard pattern.

**Next session plan:** free-tier limits usually reset within ~12–24 h. Re-upload
the reworked notebook, run setup + Part A (if its results weren't saved), then
Part B with `STEPS = 20_000` (safe) or `50_000` (near the observed ceiling).

---

## 2026-07-05 — Audit: the 57k run's checkpoints SURVIVED on Drive

**What we checked:** whether any results from the interrupted training run
still exist. Searched the local project, Downloads, and Google Drive.

**Found:** `MyDrive/Project2/outputs/pusht_diffusion_run2/checkpoints/` holds
complete checkpoints at **20k and 40k steps** — model weights, configs,
processor files, and optimizer state (so training can even resume 40k→80k).
The interrupted run had `output_dir` pointed directly at Drive with
`save_freq=20000`: the limit killed it at 57k, so the 40k checkpoint is the
newest survivor. Net loss: 17k steps of compute, not the whole run.

**Not found anywhere:** evaluation results. Part A (reference eval) never got
saved, and no rollout of our own model has ever run.

**Revised plan — next Colab session is evaluation-only (~40–50 min, safely
inside usage limits), no retraining:**
1. Setup cells (install + Drive mount)
2. Part A — evaluate the reference (`danielsanjosepro/diffusion_pusht_v1`)
3. Part C — evaluate our **40k checkpoint** (notebook now points there;
   Part B marked skip-unless-retraining)
4. Part D — zip + download → import with `tools/evaluate_policy.py --from-json`

**Takeaway:** the "checkpoint straight to Drive" pattern already paid for
itself — it's the difference between losing 17k steps and losing everything.

---

## 2026-07-10 — Deliverable prep: cloud doc + presentation figures

**Published this log as a Google Doc** (per the project convention that
deliverables live in cloud services): "Project 2 — Progress Log & Explainer"
in the Drive `Project2` folder. Source of truth stays here; the Doc is
re-synced at milestones.

**Built `tools/generate_figures.py`** — turns the Phase 3 results into
presentation-ready PNGs in one command (`python tools/generate_figures.py`):
- `fig1_success_rate.png` — the headline bar chart (reference vs. ours)
- `fig2_avg_max_reward.png` — how close each policy gets, even when failing
- `fig3_episode_strip.png` — one dot per rollout (filled = success, hollow =
  failure), which makes the near-miss vs. total-failure story visible at a
  glance — this is the figure that motivates Phase 4's failure taxonomy
- `fig4_training_loss.png` — optional, from a training log (`--train-log`)

Tested end-to-end against synthetic data shaped exactly like lerobot's real
output. Runs locally (no GPU needed — it only reads JSON), after results are
imported via `evaluate_policy.py --from-json`.

**Other presentation assets, once the Colab run lands:** up to 10 rollout MP4s
per evaluated policy (great for slides — show one success and one failure),
plus `.tmp/evaluation_results.md` as the results table for the report.

---

## The road to 200k — multi-session training plan

**State right now:** 40k-step checkpoint on Drive (`Project2/outputs/pusht_diffusion_run2/checkpoints/040000`). Notebook Part B is set to `STEPS = 80_000` and auto-resumes from the newest checkpoint — Drive mirror first, 40k survivor as fallback. Free-tier budget per session: ~3 h GPU ≈ ~57k steps (measured).

**Every session is the same four moves — nothing to edit between sessions:**
1. Upload/open the notebook in Colab, Runtime → T4 GPU.
2. Run Steps 0–2 (GPU check, installs, Drive mount) — ~5 min.
3. Run Part B. Confirm the first log line shows the *continued* step (e.g. `step:40200`), not `step:200`.
4. Let it run until done or until Colab kills the session. The mirror thread saves the newest checkpoint to Drive every 10 min, so a dead session costs ≤10 min.

**Session-by-session forecast:**
| Session | Start → target | What else to run |
|---|---|---|
| 1 (next) | evaluate only: Part A (reference) + Part C (40k model) | Part D zip → import results locally |
| 2 | 40k → 80k (`STEPS=80_000`, ~2 h) | Part C on the 80k model (~20 min) |
| 3 | 80k → ~135k (`STEPS=200_000` from here on) | — |
| 4 | ~135k → ~190k | — |
| 5 | → 200k (short) | Part C on the 200k model, Part D |

**Why evaluate at 40k / 80k / 200k along the way:** three points make a
success-vs-compute curve — a far stronger report result than one number. Each
intermediate eval is ~20 min and drops straight into the results table via
`tools/evaluate_policy.py --from-json`, then `tools/generate_figures.py`.

**Rules that keep this safe:**
- Never point training output at `checkpoints/last` manually — lerobot manages
  `last` as a symlink (resume restores to `resume_source/` for this reason).
- Sessions die without warning; that's priced in. The only real failure mode
  left is forgetting to run Step 2 (Drive mount) — the Part B assert catches it.
- Keep eval protocol frozen: 50 episodes, seed 1000, batch 10 — comparable
  numbers across all checkpoints.

---

## 2026-07-10 — Notebook audit: found corruption, rebuilt from scratch

A pre-flight review of `phase3_evaluation_colab.ipynb` (before the next Colab
session) found the file had been damaged by the long series of incremental
edits: several cells had flipped types (markdown cells containing Python and
vice versa — unrunnable), the Part A intro and video-viewer cells were lost,
and three stale duplicate cells contained outdated commands.

**Fix:** regenerated the entire notebook programmatically (15 cells, correct
order and types), with all accumulated fixes intact: pymunk pin + uninstalls,
Drive mount, mirroring, auto-resume from newest checkpoint, symlink-safe
restore, checkpoint auto-pick in Part C, and a comparison cell that reads
results from disk (safe to run standalone). Validated: JSON well-formed, all
10 code cells compile, no type mismatches.

**Lesson:** after many incremental edits to any artifact, do a full read-back
before shipping it — the same reason code gets reviewed as a whole diff, not
as a series of patches.

---

## 2026-07-16 — FIRST REAL RESULTS: Phase 3 evaluation complete for 40k

The Colab eval session ran clean end-to-end (all four environment fixes held).
Both results imported into `.tmp/evaluation_results.md`; figures generated;
20 rollout videos in `.tmp/colab_results/` for Phase 4.

| Policy | Success | Avg best coverage | Failure profile (of failures) |
|---|---|---|---|
| Reference (500k steps) | **48%** (24/50) | 0.924 | 20 near-miss / 4 partial / 2 total |
| Ours (40k steps) | **18%** (9/50) | 0.623 | 12 near-miss / 16 partial / 13 total |

**Pipeline validated:** the reference scored 48% — solidly in the plausible
band for this checkpoint (not near zero), so the measurement instrument works
and the 30-point gap is a real statement about our model.

**The interesting finding is in the failure shapes, not the headline:**
- The reference's failures are almost all *near-misses* (44/50 episodes reached
  ≥0.9 coverage!) — PushT's ≥95%-coverage success criterion is brutal, and the
  binary success rate understates how competent both policies are.
- Our 40k model has a failure mode the reference barely has: **13 total
  failures (<0.3 coverage)** vs. the reference's 2. An undertrained policy
  isn't uniformly worse — it's *unreliable*: sometimes near-perfect (21/50
  episodes ≥0.9), sometimes completely lost. More training should convert the
  "lost" episodes first; that's the hypothesis the 80k eval will test.

**Tooling fix:** real lerobot 0.5.1 eval_info.json nests episodes under
`per_task[].metrics` (arrays), not `per_episode` (list) — generate_figures.py
now handles both shapes. (Synthetic test data had matched the older shape.)

**Next:** training resumes 40k→80k on Colab; then identical eval protocol on
the 80k checkpoint → success-vs-compute curve gains its second point.

---

## 2026-07-17 — Report draft assembled (Word doc with embedded figures)

Built `reports/Project2_Report_Draft.docx` — a comprehensive draft covering
project logic, methodology (data, policy I/O table, architecture, training
objective, eval protocol), Phase 3 results (tables + Figures 1–3), matched-seed
analysis, the Phase 4 failure taxonomy (per-video table + annotated frame
strips), interpretation/research questions, reproducibility, and status.
80k/200k rows are placeholders to fill as those evals land.

Also generated `outputs/figures/fig4_compute_curve.png` (success vs. steps).

**Format note:** used .docx rather than Google Docs because (a) the Drive/Docs
MCP connection dropped this session and (b) Markdown→Google Doc can't embed
local PNGs — the graphs are the point. Google Docs opens/imports the .docx
directly if a cloud copy is wanted. The two existing Google Docs (Progress Log,
Study Guide) remain the text-only companions.

---

## 2026-08-25 — 80k results: prediction partly confirmed

Evaluated the 80k checkpoint (same protocol: 50 episodes, seed 1000).

| Checkpoint | Success | Avg cov | Median cov | Total-fail (<0.3) |
|---|---|---|---|---|
| 40k | 18% | 0.623 | 0.658 | 13 |
| 80k | 24% | 0.669 | 0.736 | 11 |
| ref 500k | 48% | 0.924 | 1.000 | 2 |

**Prediction test (we forecast: more training rescues 'totally lost' episodes first).**
- Supported: of the 13 episodes the 40k model totally failed, **8 climbed out** of the <0.3 band at 80k; median coverage rose 0.658 -> 0.736.
- Nuance: noisy. 5 episodes that succeeded at 40k regressed at 80k, so net total-failures fell only 13 -> 11 and success rose 18% -> 24%. Expected churn for a single run at 50-episode resolution (±14pp). Good lesson on eval noise — real trends want multiple seeds or a wider step gap (200k).
- Near-miss ceiling flat (consistent with it being a data/threshold limit, not compute).

Updated: results table (`.tmp/evaluation_results.md`), figures (fig1/fig3), the compute curve (fig4 now has real 40k+80k points), and the report draft (`reports/Project2_Report_Draft.docx`) — 80k row, 80k bucket column, prediction-test paragraph. 80k eval + videos preserved in `.tmp/colab_results_80k/`.

**Next:** continue training 80k -> 200k; evaluate 200k to complete the curve.

---

## 2026-08-27 — 120k results: a plateau, and a vivid noise lesson

Evaluated the 120k checkpoint (same protocol).

| Checkpoint | Success | Avg cov | Median cov | Total-fail |
|---|---|---|---|---|
| 40k | 18% | 0.623 | 0.658 | 13 |
| 80k | 24% | 0.669 | 0.736 | 11 |
| 120k | 24% | 0.665 | 0.839 | 11 |
| ref 500k | 48% | 0.924 | 1.000 | 2 |

**Two findings:**
1. **Headline plateau 80k -> 120k.** Success flat (24% -> 24%), avg coverage flat (0.669 -> 0.665), buckets nearly frozen. BUT **median coverage kept rising** (0.736 -> 0.839): the typical episode improves even as the success count stalls, because the mean/success are held down by the persistent total-failure tail + near-miss ceiling.
2. **Evaluation noise made concrete.** 80k and 120k score identically (both 12/50) but **disagree on 16 of 50 episodes** (8 solved->failed, 8 failed->solved, net zero). Even the 'totally lost' set churns while its count stays 11. Direct evidence that <~15pp differences at n=50 can't be trusted — and that the earlier 40k->80k "gain" is only weakly established. The trustworthy comparisons are the wide gaps (to 200k, to the reference).

This validated the earlier call that a 120k eval would be "muddy" — but it turned into a genuinely useful result for the report's methodology/limitations section (why single-seed, 50-episode numbers need caution; cf. Agarwal et al. 2021).

Updated: results table, figures, compute curve (3 real points, visible plateau), report draft (120k row + column, new noise paragraph). 120k eval/videos in `.tmp/colab_results_120k/`.

**Next:** finish training 120k -> 200k; eval 200k for the clean wide-gap comparison.

---

*(Next entries will be appended below as the project advances.)*
