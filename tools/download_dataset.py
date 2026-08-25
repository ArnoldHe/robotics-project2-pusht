"""
Tool: download_dataset.py
Phase: 1 — Benchmark & Data Pipeline Setup (Step 2)
Workflow: workflows/project_2_imitation_learning.md

Downloads a LeRobot dataset from HuggingFace Hub, inspects its structure,
and writes .tmp/dataset_summary.json for downstream tools.

Usage:
    python tools/download_dataset.py --track lerobot
    python tools/download_dataset.py --track lerobot --dataset lerobot/pusht
    python tools/download_dataset.py --track lerobot --dataset lerobot/aloha_sim_transfer_cube_scripted
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Tell HuggingFace Hub to use hard copies instead of symlinks.
# On Windows, symlinks require Developer Mode or admin rights (WinError 1314).
# This must be set before any huggingface_hub imports.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

TMP_DIR = Path(".tmp")
ENV_CHECK_PATH = TMP_DIR / "env_check.json"
DATASET_SUMMARY_PATH = TMP_DIR / "dataset_summary.json"

# Default dataset: PushT — small, well-documented, matches smoke-test env
DEFAULT_DATASET = "lerobot/pusht"

# Curated options with notes — good for a first imitation learning project
RECOMMENDED_DATASETS = {
    "lerobot/pusht": "PushT 2D pushing task — lightest, best for first run (~500 MB)",
    "lerobot/aloha_sim_transfer_cube_scripted": "ALOHA sim bimanual cube transfer — moderate size",
    "lerobot/aloha_sim_insertion_scripted": "ALOHA sim peg insertion — harder task, still sim",
    "lerobot/xarm_lift_medium": "xArm lift task — real robot data, image-based",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def ok(msg: str):
    print(f"  [OK]  {msg}")


def warn(msg: str):
    print(f"  [WARN] {msg}")


def fail(msg: str):
    print(f"  [FAIL] {msg}")


# ---------------------------------------------------------------------------
# Pre-flight: verify env_check.json says we're ready
# ---------------------------------------------------------------------------

def check_env_ready():
    if not ENV_CHECK_PATH.exists():
        fail(f"{ENV_CHECK_PATH} not found.")
        fail("Run setup first: python tools/setup_robotics_env.py --track lerobot")
        sys.exit(1)

    with open(ENV_CHECK_PATH) as f:
        env = json.load(f)

    status = env.get("status", "unknown")
    if status not in ("ready", "partial"):
        fail(f"Environment status is '{status}' — re-run setup before downloading.")
        sys.exit(1)

    ok(f"Environment check passed (status: {status})")
    return env


# ---------------------------------------------------------------------------
# Download & inspect dataset
# ---------------------------------------------------------------------------

def download_and_inspect(dataset_id: str) -> dict:
    section(f"Downloading Dataset: {dataset_id}")

    # v0.5.x restructured: lerobot.common was removed, datasets moved to lerobot.datasets
    LeRobotDataset = None
    import_errors = []
    for module_path, class_name in [
        ("lerobot.datasets.lerobot_dataset", "LeRobotDataset"),   # v0.5.x
        ("lerobot.common.datasets.lerobot_dataset", "LeRobotDataset"),  # v0.4.x and below
    ]:
        try:
            mod = __import__(module_path, fromlist=[class_name])
            LeRobotDataset = getattr(mod, class_name)
            ok(f"Imported LeRobotDataset from {module_path}")
            break
        except (ImportError, AttributeError) as e:
            import_errors.append(f"{module_path}: {e}")

    if LeRobotDataset is None:
        fail("Could not import LeRobotDataset from any known path.")
        for e in import_errors:
            print(f"    {e}")
        sys.exit(1)

    print(f"\n  Fetching from HuggingFace Hub...")
    print(f"  (First download may take a few minutes depending on dataset size)\n")

    try:
        dataset = LeRobotDataset(dataset_id)
    except Exception as e:
        fail(f"Dataset download failed: {e}")
        fail(f"Check your internet connection and that '{dataset_id}' exists on the Hub.")
        sys.exit(1)

    ok(f"Downloaded: {dataset_id}")

    # --- Inspect structure ---
    section("Inspecting Dataset Structure")

    summary = {
        "dataset_id": dataset_id,
        "downloaded_at": datetime.now().isoformat(),
    }

    # Episode / frame counts
    num_frames = len(dataset)
    num_episodes = dataset.num_episodes
    avg_frames = round(num_frames / max(num_episodes, 1), 1)
    ok(f"Episodes: {num_episodes}  |  Total frames: {num_frames}  |  Avg frames/ep: {avg_frames}")
    summary["num_episodes"] = num_episodes
    summary["num_frames"] = num_frames
    summary["avg_frames_per_episode"] = avg_frames

    # FPS
    fps = getattr(dataset, "fps", None)
    if fps:
        ok(f"FPS: {fps}")
        summary["fps"] = fps

    # Sample one frame to inspect feature shapes
    sample = dataset[0]
    print()

    obs_keys = [k for k in sample.keys() if k.startswith("observation")]
    action_keys = [k for k in sample.keys() if k.startswith("action")]
    other_keys = [k for k in sample.keys() if k not in obs_keys + action_keys]

    # --- Observation analysis ---
    image_keys = [k for k in obs_keys if "image" in k or "pixels" in k]
    state_keys = [k for k in obs_keys if "state" in k or "qpos" in k or "velocity" in k]
    lang_keys = [k for k in obs_keys if "language" in k or "text" in k or "instruction" in k]

    has_image = len(image_keys) > 0
    has_state = len(state_keys) > 0
    has_language = len(lang_keys) > 0

    if has_image and has_state:
        obs_type = "multimodal (image + state)"
    elif has_image:
        obs_type = "image-based"
    elif has_state:
        obs_type = "state-based"
    else:
        obs_type = "unknown"

    ok(f"Observation type: {obs_type}")
    ok(f"Language input: {'YES' if has_language else 'NO'}")

    summary["observation_type"] = obs_type
    summary["has_language_input"] = has_language
    summary["observation_keys"] = {}

    for k in obs_keys:
        val = sample[k]
        shape = list(val.shape) if hasattr(val, "shape") else "scalar"
        dtype = str(val.dtype) if hasattr(val, "dtype") else type(val).__name__
        ok(f"  {k}: shape={shape}  dtype={dtype}")
        summary["observation_keys"][k] = {"shape": shape, "dtype": dtype}

    # --- Action analysis ---
    summary["action_keys"] = {}
    for k in action_keys:
        val = sample[k]
        shape = list(val.shape) if hasattr(val, "shape") else "scalar"
        dtype = str(val.dtype) if hasattr(val, "dtype") else type(val).__name__
        ok(f"  {k}: shape={shape}  dtype={dtype}")
        summary["action_keys"][k] = {"shape": shape, "dtype": dtype}

    # Human-readable action space summary
    if "action" in sample:
        action_dim = sample["action"].shape[0] if hasattr(sample["action"], "shape") else "?"
        summary["action_dim"] = action_dim
        ok(f"Action dimensionality: {action_dim}D continuous vector")

    # --- Other metadata keys ---
    summary["other_keys"] = list(other_keys)

    # --- Cache location ---
    try:
        cache_dir = dataset.root
        ok(f"Cached at: {cache_dir}")
        summary["local_cache_path"] = str(cache_dir)
    except AttributeError:
        pass

    return summary, dataset


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Download and inspect a LeRobot dataset")
    parser.add_argument("--track", choices=["lerobot", "libero"], required=True)
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"HuggingFace dataset ID (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="Print recommended datasets and exit",
    )
    args = parser.parse_args()

    if args.list_datasets:
        print("\nRecommended LeRobot datasets:")
        for ds_id, note in RECOMMENDED_DATASETS.items():
            marker = " <-- default" if ds_id == DEFAULT_DATASET else ""
            print(f"  {ds_id}{marker}")
            print(f"    {note}")
        print()
        return

    if args.track != "lerobot":
        fail("This tool only supports --track lerobot (Track B)")
        sys.exit(1)

    print(f"\nProject 2 — Dataset Download")
    print(f"Dataset: {args.dataset}")
    print(f"Timestamp: {datetime.now().isoformat()}")

    # Pre-flight
    section("Pre-flight Check")
    check_env_ready()

    # Download + inspect
    summary, dataset = download_and_inspect(args.dataset)

    # Write summary
    section("Writing Dataset Summary")
    TMP_DIR.mkdir(exist_ok=True)
    with open(DATASET_SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    ok(f"Summary written to {DATASET_SUMMARY_PATH}")

    # Final output
    section("Dataset Ready")
    print(f"""
  Dataset:          {summary['dataset_id']}
  Episodes:         {summary['num_episodes']}
  Total frames:     {summary['num_frames']}
  Observation type: {summary['observation_type']}
  Language input:   {'YES' if summary['has_language_input'] else 'NO'}
  Action dim:       {summary.get('action_dim', '?')}D continuous

  Next step:
    python tools/train_baseline.py --track lerobot --dataset {args.dataset}
""")


if __name__ == "__main__":
    main()
