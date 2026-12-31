"""The training world for RL: the same docking task, packed as a Gymnasium environment.

Drawing camera pictures is slow, so here we calculate what the detector would say and
add errors like the ones check_marker.py measures. Every attempt also gets a slightly
different robot and camera, so the policy cannot rely on one perfect simulation.
"""
import gymnasium as gym
import numpy as np

from controller import MAX_V, MAX_W, docking_error, limit_command, make_observation
from docking import MAX_SIDE, MAX_YAW, PICTURE_EVERY
from pose_filter import CAMERA_X, MARKER_X, PoseFilter
from robot import CONTROL_DT, Robot

MAX_STEPS = 400           # 40 s
VIEW = np.radians(43)     # the camera sees 45 degrees to each side; stay just inside


class DockingEnv(gym.Env):
    def __init__(self):
        self.robot = Robot()
        self.difficulty = 1.0  # 1 = full Nav2 start spread, 0 = always straight in front
        self.observation_space = gym.spaces.Box(-10, 10, (7,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def set_difficulty(self, difficulty):
        self.difficulty = difficulty

    # ---------- the pretend camera ----------
    def true_view(self):
        """The correct (distance, side, yaw) of the marker."""
        x, y, yaw = self.robot.pose
        c, s = np.cos(yaw), np.sin(yaw)
        dx, dy = MARKER_X - x, -y
        return CAMERA_X - (c * dx + s * dy), -s * dx + c * dy, yaw

    def pretend_picture(self):
        """What the detector would answer, with realistic errors."""
        distance, side, yaw = self.true_view()
        direction = np.arctan2(side, distance)
        if distance < 0.15 or abs(direction) > VIEW or self.np_random.random() < self.miss_chance:
            return []
        e = self.np_random.normal(size=3) * self.noise
        yaw_error = self.camera_twist + np.radians(0.8 + 0.9 * distance**2) * e[2]
        distance_seen = distance * self.distance_scale + e[0] * (0.0005 + 0.002 * distance**2)
        side_seen = side + distance * self.camera_twist + e[1] * (0.0003 + 0.001 * distance)
        answers = [(distance_seen, side_seen, yaw + yaw_error),
                   (distance_seen, side_seen, 2 * direction - yaw + yaw_error)]  # the second yaw
        if self.np_random.random() < 0.02 + 0.08 * distance:
            answers.reverse()  # sometimes the wrong yaw comes first
        return answers

    def look(self):
        """Take a picture every 2nd step. The answer arrives `late` steps later."""
        if self.steps % PICTURE_EVERY == 0:
            self.waiting.append((self.steps + self.late, self.pretend_picture()))
        if self.waiting and self.waiting[0][0] <= self.steps:
            self.pose_filter.see(self.waiting.pop(0)[1], self.late)

    # ---------- the Gymnasium interface ----------
    def reset(self, *, seed=None, options=None):
        """Start a new attempt, with a new start position and a new set of errors."""
        super().reset(seed=seed)
        u = self.np_random.uniform
        self.robot.change_physics(grip=u(0.5, 1.0), mass_scale=u(0.8, 1.3), motor_lag=u(0.05, 0.25))
        self.noise = u(0.7, 2.0)
        self.miss_chance = u(0.0, 0.2)
        self.late = int(self.np_random.integers(0, 3))
        self.camera_twist = np.radians(u(-0.3, 0.3))  # camera not mounted perfectly straight
        self.distance_scale = u(0.99, 1.01)
        self.wheel_scale = u(0.98, 1.02, size=2)      # worn or slipping wheels
        d = self.difficulty
        while True:
            self.robot.reset(2.05 + d * u(-0.15, 0.15), d * u(-0.15, 0.15), d * u(-0.2, 0.2))
            distance, side, _ = self.true_view()
            if abs(np.arctan2(side, distance)) < VIEW - 0.05:
                break
        self.pose_filter = PoseFilter()
        self.waiting = []
        self.steps = 0
        self.last = (0.0, 0.0)
        while self.pose_filter.pose is None:  # stay parked for the first pictures
            self.move(0.0, 0.0)
        self.steps_at_start = self.steps
        self.score = self.closeness()
        return self.observe(), {}

    def move(self, v, w):
        touched = self.robot.step(v, w)
        self.steps += 1
        self.pose_filter.move(*(self.robot.odometry() * self.wheel_scale), CONTROL_DT)
        self.look()
        return touched

    def observe(self):
        return make_observation(self.pose_filter.pose, *self.last, self.pose_filter.age)

    def closeness(self):
        """Higher is better: close to the dock, on the centre line, and straight."""
        gap, side, yaw = docking_error(self.robot.pose)
        return -(gap + 2 * abs(self.robot.pose[1]) + 2 * abs(side) + 0.7 * abs(yaw))

    def step(self, action):
        action = np.clip(action, -1, 1)
        return self.step_command(action[0] * MAX_V, action[1] * MAX_W)

    def step_command(self, v, w):
        v, w = limit_command(v, w, docking_error(self.pose_filter.pose)[0])
        change = ((v - self.last[0]) / MAX_V) ** 2 + ((w - self.last[1]) / MAX_W) ** 2
        self.last = (v, w)
        touched = self.move(v, w)

        # Reward: getting closer is good. Taking time and jerky driving cost a little.
        score = self.closeness()
        reward = 5 * (score - self.score) - 0.01 - 0.02 * change
        self.score = score

        x, y, yaw = self.robot.pose
        _, side, _ = docking_error(self.robot.pose)
        result = None
        if touched:
            good = abs(side) <= MAX_SIDE and abs(yaw) <= MAX_YAW
            result = "docked" if good else "crooked"
            reward += 10 + 5 * (1 - abs(side) / MAX_SIDE) if good else -5
        elif self.pose_filter.age > 2.0:
            result = "lost the marker"
            reward -= 5
        elif x > 2.9 or abs(y) > 0.7 or abs(yaw) > 0.9:
            result = "drove away"
            reward -= 5
        out_of_time = result is None and self.steps - self.steps_at_start >= MAX_STEPS
        info = {}
        if result or out_of_time:
            info = {"result": result or "ran out of time", "is_success": result == "docked",
                    "side_mm": abs(side) * 1000, "seconds": self.steps * CONTROL_DT}
        return self.observe(), float(reward), result is not None, out_of_time, info
