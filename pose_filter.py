"""Combine the wheels and the camera into one steady estimate of where the robot is.

Wheels: smooth and always available, but small errors add up over time.
Camera: no build-up of error, but each picture is a bit noisy, especially the yaw.
So we move the estimate with the wheels, then pull it gently towards the camera.
"""
from collections import deque

import numpy as np

CAMERA_X = -1.035   # m, the rear camera sits this far behind the wheel axle
MARKER_X = -0.299   # m, the marker sits this far behind the front of the dock
FIRST_PICTURES = 7  # pictures to take while parked, before driving
SWITCH = np.radians(4)  # how much better the second yaw must agree before we use it


def wrap(angle):
    """Keep an angle between -180 and +180 degrees (in rad)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def robot_position(distance, side, yaw):
    """Where the robot must be, if it sees the marker at (distance, side) with this yaw."""
    bx, by = CAMERA_X - distance, side  # the marker, seen from the robot
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([MARKER_X - (c * bx - s * by), -(s * bx + c * by)])


class PoseFilter:
    def __init__(self, yaw_gain=0.12, position_gain=0.35):
        # How far each picture pulls the estimate: 0 = ignore it, 1 = trust it fully.
        # Yaw gets less trust, because check_marker.py shows it is the weak point.
        self.yaw_gain, self.position_gain = yaw_gain, position_gain
        self.pose = None               # our estimate of (x, y, yaw)
        self.age = 0.0                 # s since we last saw the marker
        self.first = []
        self.past = deque(maxlen=10)   # recent estimates, for pictures that arrive late

    def move(self, distance, turn, dt):
        """Update the estimate from the wheels."""
        self.age += dt
        if self.pose is None:
            return
        middle = self.pose[2] + turn / 2
        self.pose = self.pose + np.array([distance * np.cos(middle), distance * np.sin(middle), turn])
        self.past.append(self.pose.copy())

    def see(self, answers, late=0):
        """Correct the estimate with the detector's answers from a picture taken `late` steps ago."""
        if not answers:
            return
        self.age = 0.0
        if self.pose is None:
            # One picture can pick the wrong yaw, so take the middle value of several.
            self.first.append(answers[0])
            if len(self.first) == FIRST_PICTURES:
                distance, side, yaw = np.median(self.first, axis=0)
                self.pose = np.array([*robot_position(distance, side, yaw), yaw])
                self.past.append(self.pose.copy())
            return
        old = self.past[max(0, len(self.past) - 1 - late)]
        # Two yaws can fit the picture. The first one fits best and is usually right, so
        # we only take the second if it agrees with our estimate much better.
        distance, side, yaw = answers[0]
        if len(answers) > 1:
            first_off, second_off = [abs(wrap(a[2] - old[2])) for a in answers]
            if second_off < first_off - SWITCH:
                distance, side, yaw = answers[1]
        yaw_fix = self.yaw_gain * wrap(yaw - old[2])
        position_fix = self.position_gain * (robot_position(distance, side, old[2] + yaw_fix) - old[:2])
        fix = np.array([*position_fix, yaw_fix])
        self.pose = self.pose + fix
        for p in self.past:
            p += fix
