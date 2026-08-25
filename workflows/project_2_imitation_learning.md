# Workflow: Project 2 — Imitation Learning Baseline Reproduction & Analysis

## Objective
[cite_start]The goal of this workflow is to transition a student from basic simulation usage to executing a full robotics Machine Learning pipeline[cite: 119]. [cite_start]The agent will coordinate setting up a benchmark data pipeline, training an imitation learning policy, running standardized evaluations, and performing a rigorous failure analysis[cite: 121, 134].

---

## 1. Required Inputs & Setup
[cite_start]Before execution, the user must specify the target track[cite: 122]:
- [cite_start]**Track A (LIBERO)**: Focused on multitask robot learning, lifelong learning, and task transfer[cite: 123, 125, 126].
- [cite_start]**Track B (LeRobot)**: Focused on standard imitation learning workflows, behavior cloning, and dataset ingestion[cite: 128, 129, 145].

[cite_start]**Hardware/Environment Check:** Ensure Linux, Python, and CUDA environments are verified[cite: 420].

---

## 2. Core Execution Steps (SOP)

### Phase 1: Benchmark & Data Pipeline Setup (Weeks 1–2)
1. [cite_start]**Tool Call**: Execute `tools/setup_robotics_env.py` with the chosen track argument (`--track libero` or `--track lerobot`) to install dependencies and verify simulation backends[cite: 136, 137].
2. [cite_start]**Tool Call**: Run `tools/download_dataset.py` to pull official demonstrations or benchmark datasets[cite: 138].
3. [cite_start]**Agent Action**: Verify that training and evaluation commands run without errors by executing a 1-epoch dry run[cite: 139].
4. **Analysis**: Inspect the dataset structure. Document the following in `.tmp/dataset_summary.json`:
   - [cite_start]Is the input image-based, state-based, or multimodal? [cite: 141]
   - [cite_start]Is there natural language instruction input? [cite: 142]
   - [cite_start]What dimensions and spaces does the policy predict (action space)? [cite: 143]

### Phase 2: Baseline Policy Training (Weeks 3–4)
1. [cite_start]**Tool Call**: Execute `tools/train_baseline.py` using a framework-supported imitation learning baseline (e.g., Behavior Cloning)[cite: 144, 145, 146].
2. [cite_start]**Agent Action**: Track and log metrics to the cloud service dashboard (e.g., TensorBoard/WandB link stored in `.env`)[cite: 91, 167]. [cite_start]Ensure seeds, hyperparameters, and configs are strictly saved for reproducibility[cite: 487, 488].
3. [cite_start]**Ablation Setup (Optional)**: If selected by the advisor, set up a secondary training run to compare one of the following variations[cite: 176, 177]:
   - [cite_start]State-only vs. Image-based observations [cite: 178]
   - [cite_start]Single-task vs. Multitask training [cite: 179]
   - [cite_start]Varying dataset sizes (fewer vs. more demonstrations) [cite: 180]

### Phase 3: Standardized Evaluation (Weeks 5–7)

**Compute constraint (discovered 2026-07-03):** the local machine is CPU-only and lacks `gym_pusht`. All rollouts run on **Google Colab** via `notebooks/phase3_evaluation_colab.ipynb`; the local machine orchestrates and aggregates. Phase 2 also produced no checkpoint (dry run used `--save_checkpoint=false`), so the Colab notebook both trains the real baseline (Part B) and evaluates.

1. **Agent Action**: Evaluate the official pretrained reference (`lerobot/diffusion_pusht`) *before* our own checkpoint — it validates the eval pipeline against a known-good model and provides the target number.
2. **Tool Call**: `tools/evaluate_policy.py` supports three modes:
   - `--dry-run` — print the verified eval command (for copying into Colab)
   - direct execution (only if `gym_pusht` is installed locally)
   - `--from-json <eval_info.json> --label <name>` — import Colab results into the results table (the normal path)
3. [cite_start]**Agent Action**: Aggregate evaluation metrics into a structured markdown table in `.tmp/evaluation_results.md`[cite: 167]. [cite_start]Metrics must include[cite: 149, 151, 152]:
   - Task success rate % (`pc_success`)
   - Rollout trajectory quality (`avg_max_reward` = best target coverage 0–1, plus rendered MP4s)
   - Generalization across held-out initial conditions (eval seed family 1000+ vs. train seed 42)

### Phase 4: Failure Taxonomy & Analysis (Weeks 8–9)
1. **Agent Action**: Audit the failed evaluation rollouts. [cite_start]Do not rely solely on success rates[cite: 478]. 
2. [cite_start]**Taxonomy Classification**: Categorize all logged anomalies into one of the following buckets[cite: 153]:
   - [cite_start]**Perception Failure**: Misjudging object positions or visual features[cite: 154].
   - [cite_start]**Distribution Shift / OOD**: Failing due to unseen initial conditions or poses[cite: 155, 185].
   - [cite_start]**Compounding Error**: Small tracking mistakes blowing up over long horizons[cite: 157].
   - [cite_start]**Action Generation Flaws**: Unsmooth or erratic control outputs[cite: 156].

### Phase 5: Deliverable Generation (Week 10)
1. **Tool Call**: Run `tools/generate_figures.py` to produce presentation PNGs (success-rate bars, coverage bars, per-episode strip plot, optional loss curve) from `.tmp/evaluation_results.json`. Runs locally; add `--train-log <file>` if a Colab training log is available.
2. [cite_start]**Tool Call**: Run `tools/generate_report_skeleton.py` to populate a 6–8 page research report outline in your workspace[cite: 168].
2. [cite_start]**Agent Action**: Draft explanations answering[cite: 170]:
   - [cite_start]Core architecture and objectives[cite: 172, 173].
   - [cite_start]Detailed breakdown of failure modes backed by data evidence[cite: 175, 482].

---

## 3. Expected Deliverables
[cite_start]All final items must be pushed to the designated cloud directories[cite: 91]:
1. [cite_start]**Code Package**: A fully reproducible GitHub repository template containing environment configs and fixed random seeds[cite: 92, 485, 487, 488].
2. [cite_start]**Logs & Data**: Training event logs, evaluation data tables, and rollout telemetry[cite: 167, 489].
3. [cite_start]**Project Report**: A polished 6–8 page markdown document detailing setup, objectives, results, and failure modes[cite: 168, 170].
4. [cite_start]**Presentation Deck Outlines**: Structured slides mapping core milestones and open research questions[cite: 169, 185].

---

## 4. Edge Cases & Troubleshooting

- **lerobot 0.5.x import paths**: `lerobot.common` removed; datasets at `lerobot.datasets.lerobot_dataset`; training at `lerobot.scripts.lerobot_train`; eval at `lerobot.scripts.lerobot_eval`. Policies registered as: `diffusion`, `act`, `tdmpc`, `vqbet`, `sac`, `smolvla`, `pi0`, `pi0_fast`.

- **lerobot 0.5.x draccus arg format**: `--dataset.repo_id=X`, `--policy.type=X`, `--steps=N`, `--batch_size=N`, `--seed=N`. Device is auto-selected by `PreTrainedConfig` — do not pass `--device`. Use `--num_workers=0` on Windows to avoid DataLoader multiprocessing deadlocks.

- **lerobot 0.5.x eval CLI (verified against source 2026-07-03)**: `python -m lerobot.scripts.lerobot_eval --policy.path=<hub-id-or-pretrained_model-dir> --env.type=pusht --eval.n_episodes=N --eval.batch_size=B --seed=S --output_dir=D`. Constraints: `eval.batch_size` = number of parallel vector envs, must be ≤ `n_episodes`; results written to `<output_dir>/eval_info.json` (`per_episode` + `aggregated{pc_success, avg_max_reward, avg_sum_reward, eval_s}`); up to 10 episodes rendered to `<output_dir>/videos/`. Checkpoints live at `<train_output_dir>/checkpoints/last/pretrained_model/`.

- **Colab round-trip pattern**: heavy compute (training, rollouts) runs in `notebooks/phase3_evaluation_colab.ipynb` on a T4 GPU; results return as `phase3_results.zip` → unzip to `.tmp/colab_results/` → `tools/evaluate_policy.py --from-json` per run.

- **Colab sessions are preemptible — persist to Drive DURING the run (learned 2026-07-03, the hard way: 57k training steps lost)**: free-tier usage limits kill the session and wipe the VM disk without warning; observed budget ≈ 3 h GPU / ~57k diffusion training steps per session. The notebook now mounts Drive up front, mirrors the newest checkpoint to `MyDrive/project2_phase3/train_backup/` every 10 min via a background thread, rsyncs eval results to Drive immediately, and supports `RESUME = True` (restores Drive checkpoint, then `--resume=true --config_path=<ckpt>/pretrained_model/train_config.json`). Cell *outputs* survive in the notebook even when the VM dies — printed aggregate metrics can be recovered from there.

- **Colab torch/torchaudio ABI mismatch (hit 2026-07-03)**: Colab's preinstalled torchaudio is compiled against an older torch than the one present after installing lerobot → `OSError: ... libtorchaudio.abi3.so: undefined symbol: torch_dtype_float4_e2m1fn_x2` when lerobot_eval imports transformers. `pip install -U torchaudio` does NOT fix it (no torchaudio release matches newer torch — the project stopped tracking torch versions). Fix: `pip uninstall -y torchaudio` — transformers treats torchaudio as optional and skips it when absent, and nothing in this pipeline uses audio. Now part of the notebook's install cell. No kernel restart needed if the crash occurred in a `!python` subprocess.

- **Colab transformers incompatibility (hit 2026-07-03)**: Colab preinstalls a transformers newer than lerobot 0.5.1's optional pin (`transformers==5.3.0`, extra `transformers-dep`) → `TypeError: non-default argument 'backbone_cfg' follows default argument` in `lerobot/policies/groot/groot_n1.py` at import. transformers is optional for lerobot (only GR00T/pi0/SmolVLA-class policies need it; Diffusion Policy does not) and the local machine runs lerobot with transformers absent. Fix: `pip uninstall -y transformers` (now in the notebook's install cell alongside torchaudio). General rule for Colab: when a preinstalled package we don't use breaks lerobot's eager imports, uninstall it rather than pin-juggle.

- **Official pretrained checkpoint incompatible with 0.5.x eval (hit 2026-07-03)**: `lerobot/diffusion_pusht` on the Hub is pre-0.5.x format — model weights load (with "unexpected keys: normalize_inputs.buffer_..." warnings; normalization moved out of the model into processor pipelines), but eval dies with `FileNotFoundError: policy_preprocessor.json` because no branch of the repo has processor files. Verified via Hub API: all 7 branches lack them. Use `danielsanjosepro/diffusion_pusht_v1` as the reference instead (same dataset `lerobot/pusht`, same diffusion architecture, 500k steps, new format with processor files). Checkpoints we train ourselves with 0.5.x are unaffected — training writes the processor files.

- **pymunk 7 breaks gym-pusht (hit 2026-07-03)**: `AttributeError: 'Space' object has no attribute 'add_collision_handler'` at `env.reset()`. gym-pusht targets the pymunk 6.x collision API and sets no upper version bound, so fresh installs pull pymunk 7.x which removed that method. Fix: `pip install "pymunk<7"` (pinned in the Colab notebook's install cell, with a version assert). Applies to any machine installing gym-pusht fresh, not just Colab.

- **Windows symlink error (WinError 1314)**: HuggingFace Hub uses symlinks by default. Windows blocks these without Developer Mode or admin rights. Fix: enable Developer Mode (Settings → System → For Developers) or run terminal as Administrator. All tools set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` as a fallback, which forces hard copies.

- **Out of Memory (OOM) Errors**: If the simulation or training loop crashes, the agent should automatically refactor `tools/train_baseline.py` to reduce batch size or downsample image observations, noting the performance trade-offs in `.tmp/run_notes.md`.
- **Paying/API Credit Boundaries**: If utilizing remote LLMs for language parsing or cloud compute providers that incur costs, **STOP** and prompt the user for validation before spinning up multi-hour training instances.
- **Simulation Instability**: If rollouts experience clipping or exploded physics gradients, document the specific seed, halt the execution loop, and prompt the user to inspect joint properties.

---

## 5. Weekly Status Tracker
[cite_start]At the end of every operational cycle, append a status entry to `reports/weekly_sync.md` matching this schema[cite: 38, 494]:
- [cite_start]**Completed**: [Tasks accomplished] [cite: 495]
- [cite_start]**Failed**: [Errors or failed runs encountered] [cite: 496]
- [cite_start]**Learned**: [Technical insights regarding policy or benchmark behavior] [cite: 497]
- [cite_start]**Next Week Plan**: [Target goals] [cite: 498]
- [cite_start]**Blockers**: [Critical assistance or infrastructure needed] [cite: 499]