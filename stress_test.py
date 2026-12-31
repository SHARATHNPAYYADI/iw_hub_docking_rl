"""Find out where docking starts to fail.

Run:  python stress_test.py             (camera errors in rendered pictures: glare, shadow, blur, dirt)
      python stress_test.py --basic     (the same, with OpenCV's normal marker detection)
      python stress_test.py --numbers   (bigger errors, wider starts and tighter limits, without pictures)

The robots and starts are the same as in compare.py: every start also has its own wheel grip,
weight, motor delay, camera delay and slightly crooked camera. Nothing is trained here.
It saves stress_pictures.csv, stress_basic.csv or stress_numbers.csv.
"""
import argparse
import csv
import os
import time
from collections import Counter
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import mujoco
import numpy as np

from camera_errors import KINDS, LEVELS, DirtyCamera
from detector import detect, find_corners, find_corners_basic
from docking_env import DockingEnv

CONTROLLERS = {"simple": "Simple controller", "rl": "RL policy", "retry": "RL + retry"}
BLOCK = 5
FIRST_START = 10_000  # the same starts as in compare.py


class NeverFound(Exception):
    """The robot waited 10 s in its start position and never got a usable set of pictures."""


class PictureEnv(DockingEnv):
    """The training world, but the detector looks at real rendered pictures with camera errors."""

    def __init__(self):
        super().__init__()
        self.camera = DirtyCamera(self.robot)
        self.straight = self.robot.model.cam_quat[self.robot.model.camera("rear_camera").id].copy()
        self.levels = {}
        self.find = find_corners

    def start(self, number):
        self.first = True
        self.number = number
        self.taken = self.found = 0
        self.reset(seed=FIRST_START + number)

    def pretend_picture(self):
        if self.first:  # the start position and this robot's own errors are known now
            self.first = False
            self.camera.set_errors(self.levels, self.number)
            # The camera is mounted slightly crooked, and the detector doesn't know that.
            turn = np.array([np.cos(self.camera_twist / 2), 0, 0, np.sin(self.camera_twist / 2)])
            model = self.robot.model
            mujoco.mju_mulQuat(model.cam_quat[model.camera("rear_camera").id], turn, self.straight)
            mujoco.mj_forward(model, self.robot.data)
            # The detector's focal length is also up to 1% wrong.
            self.K = self.camera.lens() * [[self.distance_scale, 1, 1], [1, self.distance_scale, 1], [1, 1, 1]]
        if self.pose_filter.pose is None and self.steps > 100:
            raise NeverFound
        answers = detect(self.camera.picture(), self.K, find=self.find)
        self.taken += 1
        self.found += bool(answers)
        return answers


class NumbersEnv(DockingEnv):
    """The training world, with the calculated camera errors made bigger."""

    times = 1.0

    def start(self, number):
        self.reset(seed=FIRST_START + number)

    def pretend_picture(self):
        normal = self.noise
        self.noise = normal * self.times
        answers = super().pretend_picture()
        self.noise = normal
        return answers


def picture_tests():
    tests = [("no extra errors", {})]
    tests += [(f"{kind}, {LEVELS[level]}", {kind: level}) for kind in KINDS for level in LEVELS]
    return tests + [(f"all four, {LEVELS[level]}", dict.fromkeys(KINDS, level)) for level in (1, 2)]


def number_tests():
    """(name, camera errors times this, start spread times this)"""
    return ([("as in compare.py", 1, 1)]
            + [(f"camera errors x{n}", n, 1) for n in (2, 3, 5)]
            + [(f"start spread x{n}", 1, n) for n in (1.5, 2, 3)])


def run_block(job):
    """Run one controller on a few starts of one test."""
    pictures, test, controller_key, first, count, policy, basic = job
    import torch  # only here, so that the main program stays small
    from compare import make_controller
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    global env, controllers  # each worker makes these once and keeps them
    if "env" not in globals():
        env, controllers = (PictureEnv if pictures else NumbersEnv)(), {}
    if controller_key not in controllers:
        controllers[controller_key] = make_controller(CONTROLLERS[controller_key], policy)
    controller = controllers[controller_key]
    if pictures:
        env.levels = test[1]
        env.find = find_corners_basic if basic else find_corners
    else:
        env.times = test[1]
        env.set_difficulty(test[2])
    rows = []
    for number in range(first, first + count):
        controller.reset()
        info = {"result": "never found the marker", "is_success": False, "seconds": 10.0}
        try:
            env.start(number)
            finished = False
            while not finished:
                v, w = controller.command(env.pose_filter.pose, env.pose_filter.age)
                _, _, ended, out_of_time, info = env.step_command(v, w)
                finished = ended or out_of_time
        except NeverFound:
            pass
        row = {"test": test[0], "controller": CONTROLLERS[controller_key], "start": number,
               "docked": info["is_success"], "result": info["result"], "seconds": round(info["seconds"], 1),
               "side_mm": "", "yaw_deg": ""}
        if info["result"] in ("docked", "crooked"):  # it touched the dock, so these mean something
            row["side_mm"] = round(info["side_mm"], 2)
            row["yaw_deg"] = round(float(np.degrees(abs(env.robot.pose[2]))), 2)
        if pictures:
            row["pictures"], row["marker_found"] = env.taken, env.found
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--numbers", action="store_true", help="the fast test without pictures")
    parser.add_argument("--basic", action="store_true", help="use OpenCV's normal marker detection, to compare")
    parser.add_argument("--runs", type=int, default=None, help="starts per test (default: 20, or 300 with --numbers)")
    parser.add_argument("--controllers", nargs="+", choices=CONTROLLERS, default=["retry"])
    parser.add_argument("--policy", default="docking_policy.zip")
    parser.add_argument("--workers", type=int, default=2, help="more is faster, but needs more memory")
    args = parser.parse_args()
    if not os.path.exists(args.policy):
        raise SystemExit(f"Cannot find {args.policy}. Run train.py first.")
    pictures = not args.numbers
    runs = args.runs or (20 if pictures else 300)
    tests = picture_tests() if pictures else number_tests()

    jobs = [(pictures, test, key, first, min(BLOCK, runs - first), args.policy, args.basic)
            for first in range(0, runs, BLOCK) for test in tests for key in args.controllers]
    print(f"{len(tests)} tests with {runs} starts each. Ctrl+C stops it.")
    rows, began = [], time.time()
    with get_context("spawn").Pool(args.workers) as pool:
        for i, block in enumerate(pool.imap_unordered(run_block, jobs), 1):
            rows += block
            left = (time.time() - began) / i * (len(jobs) - i) / 60
            print(f"\r{100 * i // len(jobs)}% done, about {left:.0f} min left   ", end="", flush=True)
    order = [t[0] for t in tests]
    rows.sort(key=lambda r: (r["controller"], order.index(r["test"]), r["start"]))
    file = "stress_numbers.csv" if not pictures else "stress_basic.csv" if args.basic else "stress_pictures.csv"
    with open(file, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    from compare import likely_range
    for key in args.controllers:
        name = CONTROLLERS[key]
        print(f"\n\n{name:20s}  docked   (95% range)       typical time   {'marker found   ' if pictures else ''}why it failed")
        for test in order:
            mine = [r for r in rows if r["controller"] == name and r["test"] == test]
            good = [r for r in mine if r["docked"]]
            low, high = likely_range(len(good), len(mine))
            typical = f"{np.median([r['seconds'] for r in good]):5.1f} s" if good else "   -   "
            seen = ""
            if pictures:
                seen = f"{100 * sum(r['marker_found'] for r in mine) / max(1, sum(r['pictures'] for r in mine)):6.0f}%        "
            why = Counter(r["result"] for r in mine if not r["docked"])
            print(f"{test:20s}  {100 * len(good) / len(mine):5.1f}%   ({low:5.1f} to {high:5.1f}%)   {typical:>9s}      {seen}"
                  f"{', '.join(f'{n} {k}' for k, n in why.most_common()) or '-'}")
        if not pictures:
            mine = [r for r in rows if r["controller"] == name and r["test"] == order[0]]
            print("\nThe first test again, if the dock needed tighter limits:")
            for side, yaw in [(20, 3), (15, 3), (10, 2), (5, 1)]:
                good = sum(r["side_mm"] != "" and r["side_mm"] <= side and r["yaw_deg"] <= yaw for r in mine)
                print(f"  {side:2d} mm and {yaw} deg   {100 * good / len(mine):5.1f}%")
    print(f"\nSaved {file}")
