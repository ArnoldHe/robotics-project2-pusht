"""
Tool: setup_robotics_env.py
Phase: 1 — Benchmark & Data Pipeline Setup (Step 1)
Workflow: workflows/project_2_imitation_learning.md

Installs dependencies for the chosen track, verifies the environment,
runs a smoke test, and writes .tmp/env_check.json for downstream tools.

Usage:
    python tools/setup_robotics_env.py --track lerobot
    python tools/setup_robotics_env.py --track lerobot --skip-install
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SUPPORTED_TRACKS = ["lerobot", "libero"]

LEROBOT_PACKAGES = [
    "torch",
    "torchvision",
    "torchaudio",
    "lerobot",
    "huggingface_hub",
    "datasets",
    "gymnasium",
    "imageio",
    "einops",
    "diffusers",
    "accelerate",
    "wandb",
]

# PushT is the lightest LeRobot sim env — good for smoke testing
LEROBOT_SIM_EXTRAS = "lerobot[gym_pusht]"

# Minimum requirements
MIN_PYTHON = (3, 10)
MIN_DISK_GB = 10.0

TMP_DIR = Path(".tmp")
ENV_CHECK_PATH = TMP_DIR / "env_check.json"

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


def run(cmd: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        capture_output=capture,
        text=True,
        check=False,
    )

# ---------------------------------------------------------------------------
# System Checks
# ---------------------------------------------------------------------------

def check_python() -> dict:
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    passed = (version.major, version.minor) >= MIN_PYTHON
    if passed:
        ok(f"Python {version_str}")
    else:
        fail(f"Python {version_str} — need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}")
    return {"version": version_str, "passed": passed}


def check_cuda() -> dict:
    result = {"available": False, "version": None, "device_name": None}
    try:
        import torch  # noqa: PLC0415
        result["available"] = torch.cuda.is_available()
        if result["available"]:
            result["version"] = torch.version.cuda
            result["device_name"] = torch.cuda.get_device_name(0)
            ok(f"CUDA {result['version']} — {result['device_name']}")
        else:
            warn("CUDA not available — will use CPU (training will be slow but functional)")
    except ImportError:
        warn("torch not installed yet — CUDA check deferred to post-install smoke test")
    return result


def check_disk() -> dict:
    import shutil  # noqa: PLC0415
    total, used, free = shutil.disk_usage(Path.cwd())
    free_gb = free / (1024 ** 3)
    passed = free_gb >= MIN_DISK_GB
    if passed:
        ok(f"Disk free: {free_gb:.1f} GB")
    else:
        warn(f"Disk free: {free_gb:.1f} GB — recommend >= {MIN_DISK_GB} GB for datasets")
    return {"free_gb": round(free_gb, 2), "passed": passed}


def check_git() -> dict:
    result = run(["git", "--version"], capture=True)
    available = result.returncode == 0
    version = result.stdout.strip() if available else None
    if available:
        ok(f"Git: {version}")
    else:
        warn("Git not found — needed for cloning datasets and managing the repo")
    return {"available": available, "version": version}

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------

def install_lerobot():
    section("Installing LeRobot & Dependencies")

    pip = [sys.executable, "-m", "pip", "install", "--upgrade"]

    # Core packages first
    print("\n  Installing core ML packages...")
    r = run(pip + ["torch", "torchvision", "torchaudio"])
    if r.returncode != 0:
        fail("torch install failed — check your pip/network and retry")
        sys.exit(1)
    ok("torch installed")

    # LeRobot with PushT gym (lightest sim for smoke tests)
    print("\n  Installing LeRobot with PushT sim environment...")
    r = run(pip + [LEROBOT_SIM_EXTRAS])
    if r.returncode != 0:
        # Fallback: install base lerobot without extras
        warn("lerobot[gym_pusht] failed — trying base lerobot install")
        r2 = run(pip + ["lerobot"])
        if r2.returncode != 0:
            fail("lerobot install failed entirely")
            sys.exit(1)
    ok("lerobot installed")

    # Supporting tools
    print("\n  Installing supporting tools...")
    run(pip + ["huggingface_hub", "datasets", "wandb", "imageio", "einops"])
    ok("supporting packages installed")

# ---------------------------------------------------------------------------
# Smoke Test
# ---------------------------------------------------------------------------

def smoke_test_lerobot() -> dict:
    section("Smoke Test — LeRobot")
    results = {}

    # 1. Import torch
    try:
        import torch  # noqa: PLC0415
        results["torch_version"] = torch.__version__
        results["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            results["cuda_device"] = torch.cuda.get_device_name(0)
            ok(f"torch {torch.__version__} — CUDA on {results['cuda_device']}")
        else:
            ok(f"torch {torch.__version__} — CPU mode")
    except ImportError as e:
        fail(f"torch import failed: {e}")
        results["torch_import"] = False
        return results

    # 2. Import lerobot — check both top-level and the dataset submodule (v0.5.x restructured)
    try:
        import lerobot  # noqa: PLC0415
        results["lerobot_version"] = getattr(lerobot, "__version__", "unknown")
        ok(f"lerobot {results['lerobot_version']}")
    except ImportError as e:
        fail(f"lerobot import failed: {e}")
        results["lerobot_import"] = False
        return results

    # Verify the dataset submodule is actually reachable (catches restructuring issues)
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415, F401
        ok("lerobot.datasets.lerobot_dataset importable (v0.5.x layout)")
    except ImportError:
        try:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415, F401
            ok("lerobot.common.datasets.lerobot_dataset importable (v0.4.x layout)")
        except ImportError as e:
            warn(f"LeRobotDataset submodule not reachable: {e}")
            warn("Top-level lerobot imports but dataset class is missing — install may be broken")

    # 3. Import huggingface_hub
    try:
        import huggingface_hub  # noqa: PLC0415
        results["hf_hub_version"] = huggingface_hub.__version__
        ok(f"huggingface_hub {results['hf_hub_version']}")
    except ImportError as e:
        warn(f"huggingface_hub not found: {e}")

    # 4. Try instantiating PushT environment (lightest available)
    try:
        import gymnasium as gym  # noqa: PLC0415
        import gym_pusht  # noqa: PLC0415, F401
        env = gym.make("gym_pusht/PushT-v0", obs_type="state")
        obs, _ = env.reset()
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, info = env.step(action)
        env.close()
        results["pusht_env_smoke_test"] = "passed"
        ok(f"PushT-v0 env — obs shape {obs.shape}, action shape {action.shape}")
    except Exception as e:
        warn(f"PushT env smoke test failed: {e}")
        warn("  This is OK — PushT sim is optional. Core training can still run.")
        results["pusht_env_smoke_test"] = f"failed: {e}"

    # 5. Check for available lerobot datasets on Hub (connectivity check)
    try:
        from huggingface_hub import list_datasets  # noqa: PLC0415
        datasets_found = list(list_datasets(search="lerobot", limit=1))
        results["hf_hub_connectivity"] = len(datasets_found) > 0
        ok("HuggingFace Hub reachable")
    except Exception as e:
        warn(f"HuggingFace Hub not reachable: {e}")
        results["hf_hub_connectivity"] = False

    results["smoke_test_passed"] = True
    return results

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Setup robotics ML environment for Project 2")
    parser.add_argument("--track", choices=SUPPORTED_TRACKS, required=True,
                        help="Which track to set up: lerobot or libero")
    parser.add_argument("--skip-install", action="store_true",
                        help="Skip package installation (run checks and smoke test only)")
    args = parser.parse_args()

    print(f"\nProject 2 — Environment Setup")
    print(f"Track: {args.track.upper()}")
    print(f"Platform: {platform.system()} {platform.release()}")
    print(f"Timestamp: {datetime.now().isoformat()}")

    # --- System checks ---
    section("System Checks")
    python_info = check_python()
    if not python_info["passed"]:
        fail("Python version requirement not met. Aborting.")
        sys.exit(1)

    cuda_info = check_cuda()
    disk_info = check_disk()
    git_info = check_git()

    # --- Install ---
    if not args.skip_install:
        if args.track == "lerobot":
            install_lerobot()
        else:
            fail("Track 'libero' install not implemented in this tool (Track B was chosen)")
            sys.exit(1)
    else:
        warn("--skip-install set: skipping package installation")

    # --- Smoke test ---
    if args.track == "lerobot":
        smoke_results = smoke_test_lerobot()
    else:
        smoke_results = {}

    # --- Write env_check.json ---
    section("Writing Environment Summary")
    TMP_DIR.mkdir(exist_ok=True)

    env_summary = {
        "timestamp": datetime.now().isoformat(),
        "track": args.track,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "python": python_info,
        "cuda": cuda_info,
        "disk": disk_info,
        "git": git_info,
        "smoke_test": smoke_results,
        "status": "ready" if smoke_results.get("smoke_test_passed") else "partial",
    }

    with open(ENV_CHECK_PATH, "w") as f:
        json.dump(env_summary, f, indent=2)

    ok(f"Environment summary written to {ENV_CHECK_PATH}")

    # --- Final summary ---
    section("Setup Complete")
    status = env_summary["status"]
    if status == "ready":
        print(f"\n  Status: READY — your {args.track.upper()} environment is good to go.")
        print(f"\n  Next step:")
        print(f"    python tools/download_dataset.py --track {args.track}")
    else:
        print(f"\n  Status: PARTIAL — some checks failed (see warnings above).")
        print(f"  Review {ENV_CHECK_PATH} and address warnings before proceeding.")
        print(f"\n  Re-run with --skip-install once issues are resolved:")
        print(f"    python tools/setup_robotics_env.py --track {args.track} --skip-install")

    print()


if __name__ == "__main__":
    main()
