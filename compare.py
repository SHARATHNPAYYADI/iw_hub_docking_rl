"""Compare the controllers on exactly the same difficult starts.

Run:  python compare.py

Every controller gets the same 1000 starts, robots and camera errors. None of them
were used in training. It saves comparison.png and comparison.csv.
"""
import argparse
import csv
import os
from collections import Counter
from multiprocessing import get_context

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from controller import RLController, RLWithRetry, SimpleController
from docking_env import DockingEnv

NAMES = ["Simple controller", "RL policy", "RL + retry"]
COLORS = ["#257de0", "#f47230", "#00b894"]
FIRST_START = 10_000  # training uses other numbers
BLOCK = 25


def make_controller(name, policy):
    if name == "Simple controller":
        return SimpleController()
    return RLController(policy) if name == "RL policy" else RLWithRetry(policy)


def run_block(job):
    """Run one controller on a block of starts."""
    name, first, count, policy = job
    torch.set_num_threads(1)
    env = DockingEnv()
    controller = make_controller(name, policy)
    rows = []
    for number in range(first, first + count):
        env.reset(seed=FIRST_START + number)
        controller.reset()
        finished = False
        while not finished:
            v, w = controller.command(env.pose_filter.pose, env.pose_filter.age)
            _, _, ended, out_of_time, info = env.step_command(v, w)
            finished = ended or out_of_time
        rows.append({"controller": name, "start": number, "docked": info["is_success"],
                     "result": info["result"], "side_mm": round(info["side_mm"], 1),
                     "seconds": round(info["seconds"], 1)})
    return rows


def likely_range(good, total):
    """The 95% range for the true success rate (Wilson), in percent."""
    p, z = good / total, 1.96
    middle = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return 100 * (middle - half), 100 * (middle + half)


def draw(summary, runs):
    """Two dot plots: how often it docks, and how long it takes."""
    ink, soft = "#191919", "#666666"
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for i, s in enumerate(summary):
        y = len(summary) - 1 - i
        for ax, low, dot, high, label in [
            (axes[0], s["rate_low"], s["rate"], s["rate_high"], f"{s['rate']:.1f}%"),
            (axes[1], s["fast"], s["typical"], s["slow"], f"{s['typical']:.1f} s"),
        ]:
            ax.plot([low, high], [y, y], color=COLORS[i], lw=2, solid_capstyle="round")
            ax.plot(dot, y, "o", color=COLORS[i], ms=10, mec="white", mew=2)
            ax.annotate(label, (dot, y), xytext=(0, 11), textcoords="offset points",
                        ha="center", color=ink, fontsize=11)
    axes[0].set_title("Docked successfully (higher is better)", loc="left", color=ink, fontsize=12)
    axes[0].set_xlabel("% of starts. Line: 95% confidence range", color=soft)
    axes[1].set_title("Time to dock (lower is better)", loc="left", color=ink, fontsize=12)
    axes[1].set_xlabel("seconds. Dot: typical. Line: 9 out of 10 dockings", color=soft)
    axes[0].set_xlim(min(85, min(s["rate_low"] for s in summary) - 2), 100)
    axes[1].set_xlim(0, None)
    axes[0].set_yticks(range(len(summary)), [s["name"] for s in reversed(summary)], color=ink, fontsize=11)
    axes[0].set_ylim(-0.5, len(summary) - 0.4)
    for ax in axes:
        ax.grid(axis="x", color="#e6e6e6", lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=soft)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].tick_params(axis="y", labelcolor=ink)
    fig.text(0.01, 0.01, f"MuJoCo simulation, the same {runs} random starts for each controller, with camera and robot errors.",
             color=soft, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
    fig.savefig("comparison.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--policy", default="docking_policy.zip")
    args = parser.parse_args()
    if not os.path.exists(args.policy):
        raise SystemExit(f"Cannot find {args.policy}. Run train.py first.")

    jobs = [(name, first, min(BLOCK, args.runs - first), args.policy)
            for first in range(0, args.runs, BLOCK) for name in NAMES]
    rows = []
    with get_context("fork").Pool(min(8, os.cpu_count())) as pool:
        for i, block in enumerate(pool.imap_unordered(run_block, jobs), 1):
            rows += block
            print(f"\r{100 * i // len(jobs)}% done", end="", flush=True)
    rows.sort(key=lambda r: (NAMES.index(r["controller"]), r["start"]))
    with open("comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    print(f"\n\n{args.runs} starts each       docked   (95% range)       typical time   slowest 5%    side error")
    for name in NAMES:
        mine = [r for r in rows if r["controller"] == name]
        docked = [r for r in mine if r["docked"]]
        if not docked:
            raise SystemExit(f"{name} never docked.")
        low, high = likely_range(len(docked), len(mine))
        fast, typical, slow = np.percentile([r["seconds"] for r in docked], [5, 50, 95])
        side = np.median([r["side_mm"] for r in docked])
        summary.append({"name": name, "rate": 100 * len(docked) / len(mine), "rate_low": low, "rate_high": high,
                        "fast": fast, "typical": typical, "slow": slow})
        print(f"{name:20s}  {summary[-1]['rate']:5.1f}%   ({low:.1f} to {high:.1f}%)   {typical:7.1f} s"
              f"     over {slow:4.1f} s   {side:6.1f} mm")
    print("\nWhy the others failed:")
    for name in NAMES:
        why = Counter(r["result"] for r in rows if r["controller"] == name and not r["docked"])
        print(f"  {name:20s} {', '.join(f'{n} {k}' for k, n in why.most_common()) or 'none failed'}")
    draw(summary, args.runs)
    print("\nSaved comparison.png and comparison.csv")
