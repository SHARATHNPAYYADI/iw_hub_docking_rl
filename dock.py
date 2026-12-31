"""Watch the robot dock by itself.

Run:  python dock.py            (a random start)
      python dock.py --start 3  (always the same start, number 3)
      python dock.py --rl       (use the trained RL policy instead of the simple controller)

It first simulates the docking, which takes some seconds, then plays it in the viewer.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from camera import RearCamera
from controller import RLController, RLWithRetry, SimpleController
from docking import dock, random_start
from robot import CONTROL_DT, Robot

parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=None, help="start number, any whole number from 0")
parser.add_argument("--rl", action="store_true", help="use the trained policy")
parser.add_argument("--retry", action="store_true", help="with --rl: also let the robot back off and try again")
parser.add_argument("--policy", default="docking_policy.zip", help="which policy file to use with --rl")
args = parser.parse_args()
number = args.start if args.start is not None else int(np.random.default_rng().integers(1000))

if args.rl:
    controller = RLWithRetry(args.policy) if args.retry else RLController(args.policy)
else:
    controller = SimpleController()
robot = Robot()
camera = RearCamera(robot)
frames = []


def record(robot, pose_filter, v, w):
    frames.append((robot.data.qpos.copy(), robot.gap, v, w))


print(f"{'RL policy' if args.rl else 'Simple controller'}, start number {number}: simulating...")
r = dock(robot, camera, random_start(np.random.default_rng(number)), controller, on_step=record)
camera.close()
print(f"Result: {r['result']}, side {r['side_mm']:+.1f} mm, yaw {r['yaw_deg']:+.1f} deg, "
      f"{r['seconds']:.1f} s, {r['retries']} retries")
print("Playing it in the viewer. It repeats until you close the window.")

with mujoco.viewer.launch_passive(robot.model, robot.data, show_left_ui=False, show_right_ui=False) as viewer:
    viewer.cam.lookat[:] = [1.0, 0.0, 0.1]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.5, 60, -35
    while viewer.is_running():
        for qpos, gap, v, w in frames:
            if not viewer.is_running():
                break
            with viewer.lock():
                robot.data.qpos[:] = qpos
                mujoco.mj_forward(robot.model, robot.data)
            viewer.sync()
            print(f"\rv={v:+.2f} m/s  w={w:+.2f} rad/s  gap={gap:.2f} m   ", end="", flush=True)
            time.sleep(CONTROL_DT)
        time.sleep(1.5)
print()
