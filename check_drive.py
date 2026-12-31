"""Check that the robot drives the way it is told to.

Run:  python check_drive.py
"""
import numpy as np

from robot import CONTROL_DT, Robot

robot = Robot()
all_ok = True


def report(ok, text):
    global all_ok
    all_ok = all_ok and ok
    print(f"{'PASS' if ok else 'FAIL'}  {text}")


def measure(v, w, seconds=3.0):
    """Real speed and turn rate, once the robot is up to speed."""
    robot.reset(x=4.0)  # far from the dock
    for _ in range(20):
        robot.step(v, w)
    distance = turn = 0.0
    steps = round(seconds / CONTROL_DT)
    for _ in range(steps):
        before = robot.pose
        robot.step(v, w)
        after = robot.pose
        middle = (before[2] + after[2]) / 2
        dx, dy = after[:2] - before[:2]
        distance += dx * np.cos(middle) + dy * np.sin(middle)
        turn += (after[2] - before[2] + np.pi) % (2 * np.pi) - np.pi
    return distance / seconds, turn / seconds


# 1. Does it do what we ask? Allow 5% error, or a tiny amount when we ask for zero.
for name, v, w in [("reverse", -0.15, 0.0), ("forward", 0.15, 0.0),
                   ("turn left on the spot", 0.0, 0.3), ("reverse and turn", -0.15, 0.2)]:
    real_v, real_w = measure(v, w)
    ok = abs(real_v - v) <= max(0.05 * abs(v), 0.005) and abs(real_w - w) <= max(0.05 * abs(w), 0.005)
    report(ok, f"{name}: asked v={v:+.2f} w={w:+.2f}, got v={real_v:+.3f} w={real_w:+.3f}")

# 2. Weave left and right. Do the wheels tell us the correct heading?
robot.reset(x=3.0)
wheel_heading = worst = 0.0
for i in range(60):
    robot.step(-0.15, 0.3 if (i // 12) % 2 == 0 else -0.3)
    wheel_heading += robot.odometry()[1]
    worst = max(worst, abs(np.degrees(robot.pose[2] - wheel_heading)))
report(worst < 1.0, f"weaving: heading from the wheels is at most {worst:.2f} deg wrong")

# 3. Reverse straight back until the robot touches the dock.
robot.reset()
seconds = 0.0
touched = False
while not touched and seconds < 20:
    touched = robot.step(-0.15, 0.0)
    seconds += CONTROL_DT
report(touched and abs(robot.gap) < 0.005,
       f"straight reverse: {'touched the dock' if touched else 'no contact'} after {seconds:.1f} s, gap {abs(robot.gap) * 1000:.1f} mm")

print("\nDrive check passed." if all_ok else "\nSomething is off.")
