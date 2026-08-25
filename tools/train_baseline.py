"""
Tool: train_baseline.py
Phase: 2 — Baseline Policy Training
Workflow: workflows/project_2_imitation_learning.md

Trains an imitation learning policy on a LeRobot dataset.
Reads dataset_summary.json, builds the training command for the
installed lerobot version, and streams output to stdout + log file.

Usage:
    python tools/train_baseline.py --track lerobot --dataset lerobot/pusht
    python tools/train_baseline.py --track lerobot --dataset lerobot/pusht --dry-run
    python tools/train_baseline.py --track lerobot --dataset lerobot/pusht --policy act
    python tools/train_baseline.py --check-api        # show lerobot's own --help
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TMP_DIR = Path(".tmp")
DATASET_SUMMARY_PATH = TMP_DIR / "dataset_summary.json"
ENV_CHECK_PATH = TMP_DIR / "env_check.json"
OUTPUTS_DIR = Path("outputs")

# Best policy per dataset (from lerobot benchmarks)
RECOMMENDED_POLICIES = {
    "lerobot/pusht": "diffusion",                             # Diffusion Policy is SOTA on PushT
    "lerobot/aloha_sim_transfer_cube_scripted": "act",
    "lerobot/aloha_sim_insertion_scripted": "act",
    "lerobot/xarm_lift_medium": "diffusion",
}

# Dry-run defaults: just enough to verify the pipeline works end-to-end
DRY_RUN_STEPS = 50
DRY_RUN_BATCH = 8

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def ok(msg):   print(f"  [OK]  {msg}")
def warn(msg): print(f"  [WARN] {msg}")
def fail(msg): print(f"  [FAIL] {msg}")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

# ---------------------------------------------------------------------------
# Pre-flight
# ---------------------------------------------------------------------------

def preflight(dataset_id):
    section("Pre-flight Check")

    if not ENV_CHECK_PATH.exists():
        fail("env_check.json not found — run setup first.")
        sys.exit(1)
    ok(f"env_check.json found")

    if not DATASET_SUMMARY_PATH.exists():
        fail("dataset_summary.json not found — run download_dataset.py first.")
        sys.exit(1)

    summary = load_json(DATASET_SUMMARY_PATH)
    if summary["dataset_id"] != dataset_id:
        warn(f"dataset_summary.json is for '{summary['dataset_id']}', "
             f"but --dataset is '{dataset_id}'")
        warn("Re-run download_dataset.py if you changed datasets.")

    ok(f"Dataset summary: {summary['num_episodes']} episodes, "
       f"{summary['num_frames']} frames, "
       f"obs={summary['observation_type']}, "
       f"action_dim={summary['action_dim']}")
    return summary

# ---------------------------------------------------------------------------
# Discover lerobot training API
# ---------------------------------------------------------------------------

def discover_train_api():
    """Return raw help text from lerobot_train. May fail on Windows due to Unicode in output."""
    # Set UTF-8 so colorama doesn't crash on π and similar characters
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        [sys.executable, "-m", "lerobot.scripts.lerobot_train", "--help"],
        capture_output=True, text=True, timeout=30, env=env,
    )
    return result.stdout + result.stderr

# ---------------------------------------------------------------------------
# Build training command
# ---------------------------------------------------------------------------

def build_command(policy, dataset_id, output_dir, batch_size, num_steps, seed, dry_run):
    """
    Build the lerobot 0.5.x draccus training command.

    Verified against TrainPipelineConfig and PreTrainedConfig source:
    - Top-level fields: dataset.repo_id, policy.type, output_dir, steps,
      batch_size, seed, num_workers, eval_freq, log_freq, save_checkpoint
    - policy.device is auto-selected by lerobot if omitted (auto_select_torch_device)
    - num_workers=0 avoids DataLoader multiprocessing deadlocks on Windows
    """
    steps = DRY_RUN_STEPS if dry_run else num_steps
    batch = DRY_RUN_BATCH if dry_run else batch_size

    cmd = [
        sys.executable, "-m", "lerobot.scripts.lerobot_train",
        f"--dataset.repo_id={dataset_id}",
        f"--policy.type={policy}",
        f"--output_dir={output_dir}",
        f"--steps={steps}",
        f"--batch_size={batch}",
        f"--seed={seed}",
        "--num_workers=0",          # Windows: prevents DataLoader multiprocessing deadlocks
        "--policy.push_to_hub=false",  # Don't push to Hub — avoids needing policy.repo_id
        "--log_freq=10",
        "--eval_freq=999999",     # Skip mid-training eval (needs gym env config we haven't set up)
    ]

    if dry_run:
        cmd += ["--save_checkpoint=false"]
    else:
        cmd += ["--save_freq=20000"]

    return cmd

# ---------------------------------------------------------------------------
# Run training
# ---------------------------------------------------------------------------

def run_training(cmd, log_path, dry_run):
    """
    Stream training output to stdout and simultaneously write to log file.
    Returns True if the process exited with code 0.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n  Command: {' '.join(cmd)}\n")

    with open(log_path, "w") as log_file:
        log_file.write(f"Command: {' '.join(cmd)}\n")
        log_file.write(f"Started: {datetime.now().isoformat()}\n\n")

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
            log_file.flush()

        process.wait()
        log_file.write(f"\nFinished: {datetime.now().isoformat()}\n")
        log_file.write(f"Exit code: {process.returncode}\n")

    return process.returncode == 0

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train an imitation learning policy with LeRobot")
    parser.add_argument("--track", choices=["lerobot", "libero"], default="lerobot")
    parser.add_argument("--dataset", default="lerobot/pusht")
    parser.add_argument("--policy", default=None,
                        help="Policy type: diffusion, act, tdmpc2 (auto-selected if not set)")
    parser.add_argument("--steps", type=int, default=80_000,
                        help="Training steps for full run (default: 80000)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto",
                        help="cuda, cpu, or auto (default: auto)")
    parser.add_argument("--dry-run", action="store_true",
                        help=f"Run {DRY_RUN_STEPS} steps with batch={DRY_RUN_BATCH} to verify pipeline")
    parser.add_argument("--check-api", action="store_true",
                        help="Print lerobot's own --help and exit")
    args = parser.parse_args()

    # Show lerobot's help and exit
    if args.check_api:
        section("LeRobot Training API (--help)")
        help_text = discover_train_api()
        print(help_text)
        return

    print(f"\nProject 2 — Baseline Policy Training")
    print(f"Dataset:  {args.dataset}")
    print(f"Mode:     {'DRY RUN' if args.dry_run else 'FULL TRAINING'}")
    print(f"Timestamp: {datetime.now().isoformat()}")

    # Pre-flight
    summary = preflight(args.dataset)

    # Auto-select policy
    policy = args.policy or RECOMMENDED_POLICIES.get(args.dataset, "diffusion")
    ok(f"Policy: {policy} {'(auto-selected)' if not args.policy else ''}")

    # Device is auto-selected by lerobot (auto_select_torch_device in PreTrainedConfig)
    env_check = load_json(ENV_CHECK_PATH)
    has_cuda = env_check.get("cuda", {}).get("available", False)
    ok(f"Device: {'cuda (auto)' if has_cuda else 'cpu (auto)'}")

    if not has_cuda and not args.dry_run:
        warn("Training on CPU — a full run will be very slow (hours).")
        warn("Consider a dry run first: --dry-run")
        warn("Or run on a machine with a GPU.")

    # Set up output directory
    run_id = f"{args.dataset.replace('/', '_')}_{policy}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = OUTPUTS_DIR / run_id
    # Do NOT mkdir here — lerobot creates output_dir itself and raises FileExistsError if it already exists

    log_path = TMP_DIR / "training_logs" / f"{run_id}.log"

    # Save training config for reproducibility
    training_config = {
        "run_id": run_id,
        "dataset": args.dataset,
        "policy": policy,
        "steps": DRY_RUN_STEPS if args.dry_run else args.steps,
        "batch_size": DRY_RUN_BATCH if args.dry_run else args.batch_size,
        "seed": args.seed,
        "device": "cuda" if has_cuda else "cpu",
        "dry_run": args.dry_run,
        "output_dir": str(output_dir),
        "started_at": datetime.now().isoformat(),
    }
    save_json(TMP_DIR / "training_config.json", training_config)
    ok(f"Training config saved to .tmp/training_config.json")
    ok(f"Output dir: {output_dir}")
    ok(f"Log file:   {log_path}")

    # Build command
    section(f"{'Dry Run' if args.dry_run else 'Training'} — {policy} on {args.dataset}")

    if args.dry_run:
        print(f"\n  Dry run: {DRY_RUN_STEPS} steps, batch={DRY_RUN_BATCH} — verifying pipeline only")

    cmd = build_command(
        policy=policy,
        dataset_id=args.dataset,
        output_dir=str(output_dir),
        batch_size=args.batch_size,
        num_steps=args.steps,
        seed=args.seed,
        dry_run=args.dry_run,
    )

    success = run_training(cmd, log_path, args.dry_run)

    # Final status
    section("Training Complete" if success else "Training Failed")
    if success:
        training_config["completed_at"] = datetime.now().isoformat()
        training_config["status"] = "success"
        save_json(TMP_DIR / "training_config.json", training_config)
        if args.dry_run:
            ok("Dry run passed — full pipeline is working.")
            print(f"""
  Next step (full training run):
    python tools/train_baseline.py --track lerobot --dataset {args.dataset} --policy {policy}

  Expected time:
    CPU:  ~8–12 hours for 80k steps
    GPU:  ~30–60 minutes for 80k steps
""")
        else:
            ok(f"Checkpoints saved to: {output_dir}")
            print(f"""
  Next step (evaluation):
    python tools/evaluate_policy.py --track lerobot --checkpoint {output_dir}
""")
    else:
        training_config["status"] = "failed"
        save_json(TMP_DIR / "training_config.json", training_config)
        fail("Training command failed.")
        fail(f"Full output in: {log_path}")
        print(f"""
  Debug steps:
    1. Check the log: {log_path}
    2. See lerobot's actual API: python tools/train_baseline.py --check-api
    3. Paste the error here and we'll fix the command format.
""")
        sys.exit(1)


if __name__ == "__main__":
    main()
