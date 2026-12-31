"""Let the robot dock by itself from 10 random starts, using real camera pictures.

Run:  python check_docking.py        (the simple controller)
      python check_docking.py --rl   (the trained RL policy)
"""
import argparse

import numpy as np

from camera import RearCamera
from controller import RLController, RLWithRetry, SimpleController
from docking import dock, random_start
from robot import Robot

parser = argparse.ArgumentParser()
parser.add_argument("--rl", action="store_true", help="use the trained policy")
parser.add_argument("--retry", action="store_true", help="with --rl: also let the robot back off and try again")
parser.add_argument("--policy", default="docking_policy.zip", help="which policy file to use with --rl")
args = parser.parse_args()
if args.rl:
    controller = RLWithRetry(args.policy) if args.retry else RLController(args.policy)
else:
    controller = SimpleController()

RUNS = 10
robot = Robot()
camera = RearCamera(robot)
rng = np.random.default_rng(0)

print("The robot starts about 1 m from the dock, a little off to the side and turned.")
print("Good = touches the dock within 20 mm and 3 deg.\n")
print("run   start side   start yaw   result                          side      yaw    time   retries")
results = []
for i in range(RUNS):
    start = random_start(rng)
    r = dock(robot, camera, start, controller)
    results.append(r)
    print(f"{i + 1:3d}   {start[1] * 1000:+7.0f} mm   {np.degrees(start[2]):+5.1f} deg   {r['result']:28s}"
          f"{r['side_mm']:+5.1f} mm  {r['yaw_deg']:+4.1f} deg  {r['seconds']:4.1f} s   {r['retries']}", flush=True)
camera.close()

good = sum(r["good"] for r in results)
print(f"\nDocked {good} of {RUNS}. Typical time {np.median([r['seconds'] for r in results]):.1f} s.")
print("\nPassed." if good >= 8 else "\nFewer than 8 worked.")
