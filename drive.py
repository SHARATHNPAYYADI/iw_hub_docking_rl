"""Drive the robot yourself with the arrow keys.

Run:  python drive.py

    Up / Down      go more forward / more backward
    Left / Right   turn more left / more right
    Enter          stop
    Backspace      back to the start
"""
import time

import mujoco.viewer
import numpy as np

from robot import CONTROL_DT, Robot

RIGHT, LEFT, DOWN, UP, ENTER, BACKSPACE = 262, 263, 264, 265, 257, 259

robot = Robot()
command = {"v": 0.0, "w": 0.0, "reset": False}


def on_key(key):
    if key == UP:
        command["v"] += 0.05
    elif key == DOWN:
        command["v"] -= 0.05
    elif key == LEFT:
        command["w"] += 0.1
    elif key == RIGHT:
        command["w"] -= 0.1
    elif key == ENTER:
        command["v"] = command["w"] = 0.0
    elif key == BACKSPACE:
        command.update(v=0.0, w=0.0, reset=True)
    command["v"] = float(np.clip(command["v"], -0.3, 0.3))
    command["w"] = float(np.clip(command["w"], -0.5, 0.5))


print(__doc__)
with mujoco.viewer.launch_passive(robot.model, robot.data, key_callback=on_key,
                                  show_left_ui=False, show_right_ui=False) as viewer:
    # Look at the dock and the robot from behind the robot's right side.
    viewer.cam.lookat[:] = [1.0, 0.0, 0.1]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.5, 60, -35
    was_touching = False
    while viewer.is_running():
        started = time.time()
        with viewer.lock():
            if command["reset"]:
                robot.reset()
                command["reset"] = False
            touching = robot.step(command["v"], command["w"])
        if touching and not was_touching:
            _, y, yaw = robot.pose
            print(f"\nTouched the dock! Heading error {np.degrees(yaw):+.1f} deg.")
        was_touching = touching
        print(f"\rv={command['v']:+.2f} m/s  w={command['w']:+.1f} rad/s  gap={robot.gap:.2f} m   ", end="", flush=True)
        viewer.sync()
        time.sleep(max(0.0, CONTROL_DT - (time.time() - started)))
print()
