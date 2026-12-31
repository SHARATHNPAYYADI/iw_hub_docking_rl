"""One complete docking attempt: camera + wheels -> estimate -> controller -> robot."""
import numpy as np

from controller import SimpleController, docking_error
from detector import detect
from pose_filter import PoseFilter
from robot import CONTROL_DT

# A docking counts as good when the robot touches the dock within these limits.
MAX_SIDE = 0.02            # m
MAX_YAW = np.radians(3)    # rad
TIME_LIMIT = 60.0          # s
PICTURE_EVERY = 2          # take a picture every 2nd step, so 5 per second


def random_start(rng):
    """Where Nav2 may leave the robot: about 1 m from the dock, up to 0.15 m and 0.2 rad off."""
    return (2.05 + rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(-0.2, 0.2))


def dock(robot, camera, start, controller=None, on_step=None):
    """Try to dock from `start`. The controller only uses the camera and the wheels."""
    controller = controller or SimpleController()
    controller.reset()
    robot.reset(*start)
    pose_filter = PoseFilter()
    reversing = False
    steps, retries, touched = 0, 0, False
    result = "ran out of time"
    while steps * CONTROL_DT < TIME_LIMIT:
        if pose_filter.pose is None:
            v, w = 0.0, 0.0  # stay parked until we know where we are
        else:
            v, w = controller.command(pose_filter.pose, pose_filter.age)
        # Driving forward after reversing counts as a retry.
        if v < -0.02:
            reversing = True
        elif v > 0.05 and reversing:
            retries, reversing = retries + 1, False
        touched = robot.step(v, w)
        steps += 1
        pose_filter.move(*robot.odometry(), CONTROL_DT)
        if steps % PICTURE_EVERY == 0:
            pose_filter.see(detect(camera.picture(), camera.K))
        if on_step:
            on_step(robot, pose_filter, v, w)
        if touched:
            break
        if pose_filter.age > 2.0:
            result = "lost the marker"
            break

    # Only now do we look at the true position, to judge the result.
    gap, side, yaw = docking_error(robot.pose)
    good = touched and abs(side) <= MAX_SIDE and abs(yaw) <= MAX_YAW
    if touched:
        result = "docked" if good else "touched the dock, but crooked"
    return {"good": good, "result": result, "side_mm": side * 1000, "yaw_deg": np.degrees(yaw),
            "seconds": steps * CONTROL_DT, "retries": retries}
