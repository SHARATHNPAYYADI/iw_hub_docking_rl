"""Draw the before and after chart of the stress test.

Run first:  python stress_test.py --basic     (OpenCV's normal marker detection)
            python stress_test.py             (the detector in detector.py)
Then:       python stress_chart.py            (saves stress_test.png)
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BEFORE, AFTER = "#8a919c", "#00906f"
INK, SOFT = "#191919", "#666666"


def docked(file):
    """{test: (dockings, starts)} for RL + retry, from the results folder or this one."""
    path = os.path.join("results", file) if not os.path.exists(file) else file
    if not os.path.exists(path):
        raise SystemExit(f"Cannot find {file}. Run stress_test.py with and without --basic first.")
    counts = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["controller"] == "RL + retry":
                good, total = counts.get(row["test"], (0, 0))
                counts[row["test"]] = good + (row["docked"] == "True"), total + 1
    return counts


if __name__ == "__main__":
    before, after = docked("stress_basic.csv"), docked("stress_pictures.csv")
    starts = {total for _, total in [*before.values(), *after.values()]}
    if len(starts) != 1 or before.keys() != after.keys():
        raise SystemExit("The two files have different tests or numbers of starts. Run both with the same --runs.")
    fig, ax = plt.subplots(figsize=(9, 6.6))
    ticks, y, group = [], 0, None
    for test in after:
        if test.split(",")[0] != group:  # a small gap between the kinds of error
            y, group = y - 0.6, test.split(",")[0]
        old, new = (100 * good / total for good, total in (before[test], after[test]))
        ax.plot([old, new], [y, y], color="#d5d9de", lw=3, zorder=1, solid_capstyle="round")
        ax.plot(old, y, "o", color=BEFORE, ms=9, mec="white", mew=1.5, zorder=2, label="OpenCV's normal detection")
        ax.plot(new, y, "o", color=AFTER, ms=11, mec="white", mew=1.5, zorder=3, label="improved detector")
        if abs(new - old) > 4:
            sign = 1 if new > old else -1
            ax.annotate(f"{new:.0f}%", (new, y), xytext=(10 * sign, 0), textcoords="offset points",
                        ha="left" if sign > 0 else "right", va="center", color=INK, fontsize=10, fontweight="bold")
            ax.annotate(f"{old:.0f}%", (old, y), xytext=(-9 * sign, 0), textcoords="offset points",
                        ha="right" if sign > 0 else "left", va="center", color=SOFT, fontsize=10)
        else:
            ax.annotate(f"{new:.0f}%", (max(old, new), y), xytext=(10, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=10, fontweight="bold")
        ticks.append((y, test))
        y -= 1
    ax.set_yticks(*zip(*ticks), color=INK, fontsize=11)
    ax.set_xlim(-6, 108)
    ax.set_xticks(range(0, 101, 25), [f"{n}%" for n in range(0, 101, 25)], color=SOFT)
    ax.grid(axis="x", color="#ececec", lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, fontsize=11)
    fig.suptitle("Docked successfully with camera errors", x=0.015, ha="left", color=INK, fontsize=14, fontweight="bold")
    fig.text(0.015, 0.012, f"RL + retry in MuJoCo with rendered pictures, the same {starts.pop()} starts for every dot. "
             "Error levels are our own choice.", color=SOFT, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.99))
    fig.savefig("stress_test.png", dpi=160, facecolor="white")
    print("Saved stress_test.png")
