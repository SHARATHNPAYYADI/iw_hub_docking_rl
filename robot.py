"""The simulated iw_hub. It takes the same commands as the real robot's /cmd_vel:

    v = forward speed in m/s  (negative = reverse, towards the dock)
    w = turn rate in rad/s    (positive = turn left, seen from above)
"""
from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).with_name("iw_hub_dock.xml")

# From NVIDIA's iw_hub model for Isaac Sim 5.1
WHEEL_RADIUS = 0.08        # m
WHEEL_SEPARATION = 0.5796  # m, distance between the two wheels
MAX_ACC = 1.1              # m/s^2, how fast v may change
MAX_ANG_ACC = 1.9          # rad/s^2, how fast w may change

CONTROL_DT = 0.1           # s, we send 10 commands per second
MOTOR_LAG = 0.1            # s, the motors react a little late


def wheel_speeds(v, w):
    """(v, w) -> left and right wheel speed in rad/s."""
    # To turn left, the right wheel must move faster than the left one.
    turn = w * WHEEL_SEPARATION / 2
    return np.array([v - turn, v + turn]) / WHEEL_RADIUS


class Robot:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        self.substeps = round(CONTROL_DT / self.model.opt.timestep)
        self.dock_geoms = {self.model.geom("pad").id, self.model.geom("panel").id}
        self.base = self.model.body("base_link").id
        self.normal_mass = self.model.body_mass[self.base]
        self.normal_inertia = self.model.body_inertia[self.base].copy()
        self.motor_lag = MOTOR_LAG
        self.reset()

    def change_physics(self, grip, mass_scale, motor_lag):
        """Used in training: a slightly different robot each time."""
        for wheel in ("left_wheel", "right_wheel"):
            self.model.geom(wheel).friction[0] = grip
        self.model.body_mass[self.base] = self.normal_mass * mass_scale
        self.model.body_inertia[self.base] = self.normal_inertia * mass_scale
        mujoco.mj_setConst(self.model, self.data)
        self.motor_lag = motor_lag

    def reset(self, x=2.05, y=0.0, yaw=0.0):
        """Put the robot at (x, y) facing yaw. The dock's front face is at x = 0."""
        mujoco.mj_resetData(self.model, self.data)
        # A free joint stores position (x, y, z), then rotation as a quaternion.
        self.data.qpos[:7] = [x, y, 0.08, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.ramp = np.zeros(2)        # (v, w) after the acceleration limit
        self.actual = np.zeros(2)      # (v, w) after the motor lag
        self.wheel_turn = np.zeros(2)  # rad each wheel turned in the last step
        mujoco.mj_forward(self.model, self.data)

    def step(self, v, w):
        """Drive with (v, w) for 0.1 s. Returns True if the robot touched the dock."""
        dt = self.model.opt.timestep
        limit = np.array([MAX_ACC, MAX_ANG_ACC]) * dt
        start = self.data.qpos[7:9].copy()  # wheel angles before the step
        was_touching = self.touching_dock()
        touched = False
        for _ in range(self.substeps):
            self.ramp += np.clip(np.array([v, w]) - self.ramp, -limit, limit)
            self.actual += (self.ramp - self.actual) * dt / self.motor_lag
            self.data.ctrl[:] = wheel_speeds(*self.actual)
            mujoco.mj_step(self.model, self.data)
            if self.touching_dock():
                touched = True
                if not was_touching:
                    break  # stop at the moment of first contact
        self.wheel_turn = self.data.qpos[7:9] - start
        return touched

    def touching_dock(self):
        contacts = self.data.contact.geom[: self.data.ncon]
        return any(int(g) in self.dock_geoms for g in contacts.flat)

    @property
    def pose(self):
        """The robot's true (x, y, yaw), measured from the dock."""
        qw, qx, qy, qz = self.data.qpos[3:7]
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        return np.array([self.data.qpos[0], self.data.qpos[1], yaw])

    @property
    def gap(self):
        """Distance from the robot's rear face to the dock, in m."""
        return float(self.data.site("rear").xpos[0])

    def odometry(self):
        """(distance, turn) in the last step, worked out from the wheels only.

        A real robot has no true pose. It has to estimate its movement like this.
        """
        left, right = self.wheel_turn * WHEEL_RADIUS
        return (left + right) / 2, (right - left) / WHEEL_SEPARATION
