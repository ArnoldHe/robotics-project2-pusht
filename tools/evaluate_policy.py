"""
Tool: evaluate_policy.py
Phase: 3 — Standardized Evaluation
Workflow: workflows/project_2_imitation_learning.md

Evaluates a trained policy in the PushT simulator and aggregates metrics
into .tmp/evaluation_results.md (the SOP's required results table).

The local machine is CPU-only and heavy rollouts run on Google Colab
(notebooks/phase3_evaluation_colab.ipynb). This tool therefore has three modes:

    1. Local eval (only if gym_pusht is installed and you accept CPU speed):
       python tools/evaluate_policy.py --policy lerobot/diffusion_pusht --episodes 2

    2. Dry run — print the exact command to run (e.g., to copy into Colab):
       python tools/evaluate_policy.py --policy lerobot/diffusion_pusht --dry-run

    3. Aggregate results produced elsewhere (the normal path — import the
       eval_info.json files downloaded from Colab):
       python tools/evaluate_policy.py --from-json .tmp/colab_results/pretrained/eval_info.json --label pretrained_diffusion
"""

import argparse
import json
import sys
import subprocess
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TMP_DIR = Path(".tmp")
ENV_CHECK_PATH = TMP_DIR / "env_check.json"
RESULTS_JSON_PATH = TMP_DIR / "evaluation_results.json"
RESULTS_MD_PATH = TMP_DIR / "evaluation_results.md"
EVAL_LOGS_DIR = TMP_DIR / "eval_logs"
OUTPUTS_DIR = Path("outputs")

# Reference checkpoint. NOT the official lerobot/diffusion_pusht: that repo predates
# the 0.5.x format (no policy_preprocessor.json) and the 0.5.x eval CLI can't load it.
# This community checkpoint uses the same dataset/architecture (500k steps, new format).
DEFAULT_REFERENCE_POLICY = "danielsanjosepro/diffusion_pusht_v1"

# ---------------------------------------------------------------------------
# Helpers (house style — same as train_baseline.py)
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
# Checkpoint discovery
# ---------------------------------------------------------------------------

def find_local_checkpoint():
    """Return the newest local pretrained_model dir under outputs/, or None.

    lerobot 0.5.x saves checkpoints at:
        <output_dir>/checkpoints/<step or 'last'>/pretrained_model/
    """
    candidates = sorted(
        OUTPUTS_DIR.glob("*/checkpoints/last/pretrained_model"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None

# ---------------------------------------------------------------------------
# Build eval command (verified against lerobot 0.5.1 EvalPipelineConfig)
# ---------------------------------------------------------------------------

def build_command(policy, env, episodes, batch_size, seed, output_dir, python_exe=None):
    """
    lerobot 0.5.x draccus eval command. Fields verified in
    lerobot/configs/eval.py and lerobot/configs/default.py:
    - policy.path accepts a Hub repo id OR a local pretrained_model dir
    - eval.batch_size = number of parallel vector envs; must be <= n_episodes
    - seed defaults to 1000; we keep the 1000+ family so eval initial
      conditions never overlap the training seed (42)
    """
    exe = python_exe or sys.executable
    return [
        exe, "-m", "lerobot.scripts.lerobot_eval",
        f"--policy.path={policy}",
        f"--env.type={env}",
        f"--eval.n_episodes={episodes}",
        f"--eval.batch_size={batch_size}",
        f"--seed={seed}",
        f"--output_dir={output_dir}",
    ]

# ---------------------------------------------------------------------------
# Aggregation: eval_info.json -> results table
# ---------------------------------------------------------------------------

def extract_aggregated(eval_info):
    """Handle both single-env ({'aggregated': ...}) and multi-suite
    ({'overall': {...}}) shapes of eval_info.json."""
    if "aggregated" in eval_info:
        agg = eval_info["aggregated"]
        n_eps = len(eval_info.get("per_episode", []))
    elif "overall" in eval_info:
        agg = eval_info["overall"]
        n_eps = agg.get("n_episodes", None)
    else:
        raise KeyError("eval_info.json has neither 'aggregated' nor 'overall' key")
    return {
        "pc_success": agg.get("pc_success"),
        "avg_max_reward": agg.get("avg_max_reward"),
        "avg_sum_reward": agg.get("avg_sum_reward"),
        "eval_s": agg.get("eval_s"),
        "n_episodes": n_eps,
    }


def record_result(label, policy, env, seed, eval_info_path):
    """Append a result to evaluation_results.json and regenerate the md table."""
    eval_info = load_json(eval_info_path)
    agg = extract_aggregated(eval_info)

    results = load_json(RESULTS_JSON_PATH) if RESULTS_JSON_PATH.exists() else []
    # Replace an existing entry with the same label (re-imports update in place)
    results = [r for r in results if r["label"] != label]
    results.append({
        "label": label,
        "policy": policy,
        "env": env,
        "seed": seed,
        "recorded_at": datetime.now().isoformat(),
        "source": str(eval_info_path),
        **agg,
    })
    save_json(RESULTS_JSON_PATH, results)
    write_markdown_table(results)
    return agg


def write_markdown_table(results):
    lines = [
        "# Project 2 — Phase 3 Evaluation Results",
        "",
        f"_Last updated: {datetime.now().isoformat()}_",
        "",
        "| Run | Policy | Env | Seed | Episodes | Success % | Avg Max Reward | Avg Sum Reward | Eval Time (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: r["recorded_at"]):
        def fmt(v, spec=".1f"):
            return format(v, spec) if isinstance(v, (int, float)) else "—"
        lines.append(
            f"| {r['label']} | {r['policy']} | {r['env']} | {r['seed']} | "
            f"{r.get('n_episodes') or '—'} | {fmt(r['pc_success'])} | "
            f"{fmt(r['avg_max_reward'], '.3f')} | {fmt(r['avg_sum_reward'], '.1f')} | "
            f"{fmt(r['eval_s'])} |"
        )
    lines += [
        "",
        "**How to read this:** Success % is the headline metric (block reached",
        "target coverage). Avg Max Reward shows how *close* the policy gets on",
        "average (PushT reward = target coverage, 0–1), which separates near",
        "misses from total failures. Seeds 1000+ are held-out initial conditions",
        "never seen in training (train seed = 42).",
    ]
    RESULTS_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_MD_PATH.write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------------------
# Pre-flight for local execution
# ---------------------------------------------------------------------------

def preflight_local():
    section("Pre-flight Check (local execution)")

    if not ENV_CHECK_PATH.exists():
        fail("env_check.json not found — run setup_robotics_env.py first.")
        sys.exit(1)
    env_check = load_json(ENV_CHECK_PATH)
    has_cuda = env_check.get("cuda", {}).get("available", False)
    ok(f"Device: {'cuda' if has_cuda else 'cpu'}")

    try:
        import gym_pusht  # noqa: F401
        ok("gym_pusht simulator available")
    except ImportError:
        fail("gym_pusht is not installed — local rollouts are not possible.")
        print("""
  This machine is CPU-only, so the intended path is Google Colab:
    1. Upload notebooks/phase3_evaluation_colab.ipynb to colab.research.google.com
    2. Run it (Runtime -> T4 GPU), download phase3_results.zip
    3. Unzip into .tmp/colab_results/ and import each result:
       python tools/evaluate_policy.py --from-json .tmp/colab_results/<run>/eval_info.json --label <name>

  (To force a local install anyway: pip install gym-pusht)
""")
        sys.exit(1)

    if not has_cuda:
        warn("CPU-only: a 50-episode diffusion eval can take hours locally.")
        warn("Use --episodes 2 for a smoke test, or run the Colab notebook.")

# ---------------------------------------------------------------------------
# Run eval locally
# ---------------------------------------------------------------------------

def run_eval(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n  Command: {' '.join(cmd)}\n")
    with open(log_path, "w") as log_file:
        log_file.write(f"Command: {' '.join(cmd)}\n")
        log_file.write(f"Started: {datetime.now().isoformat()}\n\n")
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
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
    parser = argparse.ArgumentParser(description="Evaluate a policy and aggregate Phase 3 results")
    parser.add_argument("--policy", default=None,
                        help="Hub repo id or local pretrained_model dir. "
                             "Default: newest local checkpoint, else the "
                             f"reference {DEFAULT_REFERENCE_POLICY}")
    parser.add_argument("--env", default="pusht")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=10,
                        help="Parallel simulator instances (must be <= episodes)")
    parser.add_argument("--seed", type=int, default=1000,
                        help="Eval seed family (1000+ = held-out; train used 42)")
    parser.add_argument("--label", default=None,
                        help="Name for this run in the results table")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the eval command without running it")
    parser.add_argument("--from-json", default=None, metavar="EVAL_INFO_JSON",
                        help="Skip execution; import an existing eval_info.json "
                             "(e.g., downloaded from Colab) into the results table")
    args = parser.parse_args()

    print(f"\nProject 2 — Phase 3: Standardized Evaluation")
    print(f"Timestamp: {datetime.now().isoformat()}")

    # ---- Mode 3: import results produced elsewhere (normal Colab round-trip)
    if args.from_json:
        section("Importing External Results")
        src = Path(args.from_json)
        if not src.exists():
            fail(f"File not found: {src}")
            sys.exit(1)
        label = args.label or src.parent.name
        agg = record_result(label, args.policy or "(from Colab)", args.env,
                            args.seed, src)
        ok(f"Imported '{label}': success={agg['pc_success']:.1f}%  "
           f"avg_max_reward={agg['avg_max_reward']:.3f}  "
           f"episodes={agg['n_episodes']}")
        ok(f"Results table updated: {RESULTS_MD_PATH}")
        return

    # ---- Resolve policy
    policy = args.policy
    if policy is None:
        local_ckpt = find_local_checkpoint()
        if local_ckpt:
            policy = str(local_ckpt)
            ok(f"Using newest local checkpoint: {policy}")
        else:
            policy = DEFAULT_REFERENCE_POLICY
            warn("No local checkpoint found under outputs/*/checkpoints/last/.")
            warn(f"Falling back to the official reference: {policy}")

    if args.batch_size > args.episodes:
        args.batch_size = args.episodes
        warn(f"batch_size lowered to {args.batch_size} (must be <= episodes)")

    run_id = f"eval_{args.env}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = OUTPUTS_DIR / "eval" / run_id
    cmd = build_command(policy, args.env, args.episodes, args.batch_size,
                        args.seed, str(output_dir))

    # ---- Mode 2: dry run (print command, e.g., to copy into Colab)
    if args.dry_run:
        section("Dry Run — command that would execute")
        print(f"\n  {' '.join(cmd)}\n")
        print("  On Colab, the same command applies with python -m unchanged")
        print("  (see notebooks/phase3_evaluation_colab.ipynb).")
        return

    # ---- Mode 1: local execution
    preflight_local()
    section(f"Evaluating {policy} on {args.env} "
            f"({args.episodes} episodes, seed {args.seed})")
    log_path = EVAL_LOGS_DIR / f"{run_id}.log"
    success = run_eval(cmd, log_path)

    if not success:
        section("Evaluation Failed")
        fail(f"Full output in: {log_path}")
        sys.exit(1)

    section("Evaluation Complete")
    eval_info_path = output_dir / "eval_info.json"
    if eval_info_path.exists():
        label = args.label or run_id
        agg = record_result(label, policy, args.env, args.seed, eval_info_path)
        ok(f"Success rate: {agg['pc_success']:.1f}%  "
           f"avg_max_reward: {agg['avg_max_reward']:.3f}")
        ok(f"Results table updated: {RESULTS_MD_PATH}")
        ok(f"Rollout videos (if rendered): {output_dir / 'videos'}")
    else:
        warn(f"eval_info.json not found in {output_dir} — check the log.")


if __name__ == "__main__":
    main()
