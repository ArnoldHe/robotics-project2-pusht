"""
Tool: generate_figures.py
Phase: 3/5 — Presentation figures from evaluation results
Workflow: workflows/project_2_imitation_learning.md

Turns the Phase 3 results into presentation-ready PNGs for the report/slides:

  fig1_success_rate.png     headline metric — success % per policy (bars)
  fig2_avg_max_reward.png   how close policies get (target coverage 0-1, bars)
  fig3_episode_strip.png    per-episode outcomes — one dot per rollout, so the
                            near-miss vs. total-failure story is visible
  fig4_training_loss.png    (optional, --train-log) loss curve from a lerobot log

Inputs: .tmp/evaluation_results.json (written by evaluate_policy.py --from-json);
per-episode dots use each run's recorded `source` eval_info.json when it exists.

Usage:
    python tools/generate_figures.py
    python tools/generate_figures.py --out-dir outputs/figures --train-log .tmp/colab_results/train.log
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Design tokens (dataviz skill reference palette, light surface)
# ---------------------------------------------------------------------------

SURFACE = "#fcfcfb"
INK = "#0b0b0b"          # primary text
INK_2 = "#52514e"        # secondary text
MUTED = "#898781"        # axis labels
GRID = "#e1e0d9"         # hairline gridlines
BASELINE = "#c3c2b7"     # axis baseline
SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#008300"]  # fixed categorical order

RESULTS_JSON = Path(".tmp/evaluation_results.json")


def style_axes(ax, xgrid=True):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=9)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def new_fig(title, subtitle, height=2.8):
    fig, ax = plt.subplots(figsize=(7, height), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    fig.text(0.06, 0.955, title, ha="left", va="top",
             fontsize=12, fontweight="bold", color=INK)
    fig.text(0.06, 0.865, subtitle, ha="left", va="top", fontsize=9, color=INK_2)
    return fig, ax


def save(fig, path):
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK]  wrote {path}")

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_bars(runs, key, title, subtitle, xmax, fmt, out_path):
    """Horizontal bars, one per policy: thin marks, direct labels, no legend
    (single measure; the row label names each entity)."""
    labels = [r["label"] for r in runs]
    values = [r.get(key) or 0 for r in runs]
    colors = [SERIES[i % len(SERIES)] for i in range(len(runs))]

    fig, ax = new_fig(title, subtitle, height=1.6 + 0.55 * len(runs))
    fig.subplots_adjust(top=0.72, left=0.30, right=0.94, bottom=0.18)
    y = range(len(runs))
    ax.barh(y, values, height=0.45, color=colors)
    ax.set_yticks(list(y), labels, fontsize=9.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    style_axes(ax)
    for i, v in enumerate(values):
        ax.text(v + xmax * 0.015, i, fmt.format(v),
                va="center", fontsize=9.5, color=INK)
    save(fig, out_path)


def extract_episodes(info):
    """Per-episode records from either eval_info.json shape:
    - single-env: {"per_episode": [{max_reward, success, ...}, ...]}
    - multi-task (lerobot 0.5.1): {"per_task": [{"metrics": {max_rewards: [...],
      successes: [...]}}, ...]}
    """
    if info.get("per_episode"):
        return info["per_episode"]
    eps = []
    for task in info.get("per_task", []):
        m = task.get("metrics", {})
        for mr, s in zip(m.get("max_rewards", []), m.get("successes", [])):
            eps.append({"max_reward": mr, "success": s})
    return eps


def fig_episode_strip(runs, out_path):
    """One dot per episode: x = best target coverage reached. Filled dot =
    success, hollow = failure (shape+fill carries state, not color alone)."""
    rows = []
    for r in runs:
        src = Path(r.get("source", ""))
        if not src.exists():
            continue
        info = json.loads(src.read_text())
        eps = extract_episodes(info)
        if eps:
            rows.append((r["label"], eps))
    if not rows:
        print("  [WARN] no per-episode data found (source eval_info.json files missing) — skipping strip plot")
        return False

    fig, ax = new_fig(
        "Per-episode outcomes",
        "One dot per rollout - best target coverage reached. Filled = success, hollow = failure.",
        height=1.7 + 0.7 * len(rows),
    )
    fig.subplots_adjust(top=0.72, left=0.30, right=0.94, bottom=0.20)
    import random
    random.seed(7)  # deterministic jitter so figures are reproducible
    for i, (label, eps) in enumerate(rows):
        color = SERIES[i % len(SERIES)]
        for ep in eps:
            success = bool(ep.get("success"))
            jitter = random.uniform(-0.16, 0.16)  # spread piled-up dots vertically
            ax.plot(ep.get("max_reward", 0), i + jitter,
                    marker="o", markersize=6.5, linestyle="none",
                    markerfacecolor=color if success else SURFACE,
                    markeredgecolor=color, markeredgewidth=1.4, alpha=0.85)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9.5, color=INK)
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("best target coverage in episode (0-1)", fontsize=9, color=MUTED)
    style_axes(ax)
    save(fig, out_path)
    return True


def fig_training_loss(log_path, out_path):
    """Loss curve parsed from lerobot train log lines: 'step:200 ... loss:0.123'."""
    text = Path(log_path).read_text(encoding="utf-8", errors="ignore")
    pairs = [(int(s), float(l)) for s, l in
             re.findall(r"step:(\d+).*?loss:([0-9.]+)", text)]
    if not pairs:
        print(f"  [WARN] no 'step:N ... loss:X' lines found in {log_path} — skipping loss figure")
        return False
    steps, losses = zip(*sorted(pairs))

    fig, ax = new_fig("Training loss", "Diffusion Policy on lerobot/pusht (seed 42, batch 64)")
    fig.subplots_adjust(top=0.74, left=0.12, right=0.94, bottom=0.20)
    ax.plot(steps, losses, color=SERIES[0], linewidth=2)
    ax.set_xlabel("training step", fontsize=9, color=MUTED)
    ax.set_ylabel("loss", fontsize=9, color=MUTED)
    style_axes(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    save(fig, out_path)
    return True

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate presentation figures from Phase 3 results")
    parser.add_argument("--results", default=str(RESULTS_JSON),
                        help="evaluation_results.json (default: .tmp/evaluation_results.json)")
    parser.add_argument("--out-dir", default="outputs/figures")
    parser.add_argument("--train-log", default=None,
                        help="Optional lerobot training log to plot a loss curve from")
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"  [FAIL] {results_path} not found — import results first:")
        print("         python tools/evaluate_policy.py --from-json <eval_info.json> --label <name>")
        sys.exit(1)

    runs = json.loads(results_path.read_text())
    if not runs:
        print("  [FAIL] results file is empty")
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nGenerating figures from {len(runs)} run(s) -> {out_dir}\n")

    n_eps = runs[0].get("n_episodes") or "?"
    fig_bars(runs, "pc_success",
             "Task success rate",
             f"PushT, {n_eps} episodes each, held-out initial conditions (seed 1000+)",
             xmax=100, fmt="{:.1f}%", out_path=out_dir / "fig1_success_rate.png")
    fig_bars(runs, "avg_max_reward",
             "Average best target coverage",
             "How close each policy gets, even on failed episodes (reward = coverage, 0-1)",
             xmax=1.0, fmt="{:.3f}", out_path=out_dir / "fig2_avg_max_reward.png")
    fig_episode_strip(runs, out_dir / "fig3_episode_strip.png")
    if args.train_log:
        fig_training_loss(args.train_log, out_dir / "fig4_training_loss.png")

    print(f"\n  Done. Drop the PNGs into slides, or embed in the report.")


if __name__ == "__main__":
    main()
