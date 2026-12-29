"""The two docking controllers: a hand-written one, and the trained RL policy.

Both get the same input (the estimated pose) and give the same output (v, w).
"""
import numpy as np

REAR = 1.0301  # m, from the wheel axle to the rear face
MAX_V = 0.15   # m/s, docking speed
MAX_W = 0.30   # rad/s


def docking_error(pose):
    """(gap to the dock, sideways error of the rear, yaw) from the robot's pose."""
    x, y, yaw = pose
    return x - REAR * np.cos(yaw), y - REAR * np.sin(yaw), yaw


def limit_command(v, w, gap):
    """Safety: the closer the dock, the slower the robot may reverse."""
    fastest_reverse = np.clip(0.03 + 0.5 * gap, 0.04, MAX_V)
    return float(np.clip(v, -fastest_reverse, MAX_V)), float(np.clip(w, -MAX_W, MAX_W))


class SimpleController:
    """Reverse while steering onto the dock's centre line.

    If the robot is close but not straight, drive forward and try again.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.retrying = False

    def command(self, pose, age=0.0):
        gap, side, yaw = docking_error(pose)
        if gap < 0.10 and (abs(side) > 0.015 or abs(yaw) > np.radians(2.4)):
            self.retrying = True
        if gap > 0.70:
            self.retrying = False
        direction = 1 if self.retrying else -1
        # Far from the centre line: point the robot more towards it (at most 20 degrees).
        wanted_yaw = np.clip(-direction * 1.5 * pose[1], -0.35, 0.35)
        v = direction * MAX_V
        w = 1.5 * (wanted_yaw - yaw)
        return limit_command(v, w, gap)


def make_observation(pose, last_v, last_w, age):
    """The 7 numbers the RL policy sees, scaled so that they are all of similar size."""
    gap, side, yaw = docking_error(pose)
    return np.array([
        gap,            # how far to the dock
        side * 5,       # how far the rear is off the centre line
        pose[1] * 5,    # how far the wheel axle is off the centre line
        yaw * 5,        # how much the robot is turned
        last_v / MAX_V, # what we commanded last time
        last_w / MAX_W,
        min(age, 2.0),  # s since we last saw the marker
    ], dtype=np.float32)


class RLController:
    """The trained policy. It turns the 7 numbers into two: v and w, each from -1 to 1."""

    def __init__(self, file="docking_policy.zip"):
        from stable_baselines3 import PPO
        self.policy = PPO.load(file, device="cpu")
        self.reset()

    def reset(self):
        self.last = (0.0, 0.0)

    def command(self, pose, age=0.0):
        action, _ = self.policy.predict(make_observation(pose, *self.last, age), deterministic=True)
        gap = docking_error(pose)[0]
        self.last = limit_command(action[0] * MAX_V, action[1] * MAX_W, gap)
        return self.last


class RLWithRetry:
    """The RL policy, plus one safety rule from the simple controller.

    The policy never learned to back off. So if the robot is about to touch the dock
    while crooked, the simple controller drives it forward, and then RL tries again.
    """

    def __init__(self, file="docking_policy.zip"):
        self.rl = RLController(file)
        self.simple = SimpleController()
        self.reset()

    def reset(self):
        self.rl.reset()
        self.simple.reset()

    def command(self, pose, age=0.0):
        gap, side, yaw = docking_error(pose)
        if gap < 0.08 and (abs(side) > 0.012 or abs(yaw) > np.radians(2.2)):
            self.simple.retrying = True
        if gap > 0.50:
            self.simple.retrying = False
        if self.simple.retrying:
            self.rl.last = self.simple.command(pose)
            return self.rl.last
        return self.rl.command(pose, age)
