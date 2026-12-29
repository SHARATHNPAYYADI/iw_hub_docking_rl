"""The robot's rear camera in MuJoCo."""
import cv2
import mujoco
import numpy as np

from detector import camera_matrix

WIDTH, HEIGHT = 1280, 960


class RearCamera:
    def __init__(self, robot):
        self.robot = robot
        self.renderer = mujoco.Renderer(robot.model, HEIGHT, WIDTH)
        self.K = camera_matrix(WIDTH, HEIGHT, robot.model.camera("rear_camera").fovy[0])
        self.rng = np.random.default_rng(0)

    def picture(self, noise=4.0):
        """A grey image from the rear camera, with some grain like a real camera."""
        self.renderer.update_scene(self.robot.data, "rear_camera")
        gray = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2GRAY)
        grainy = gray + self.rng.normal(0, noise, gray.shape)
        return np.clip(grainy, 0, 255).astype(np.uint8)

    def truth(self):
        """The correct (distance, side, yaw), straight from the simulator."""
        data = self.robot.data
        yaw = self.robot.pose[2]
        to_marker = data.geom("marker").xpos - data.camera("rear_camera").xpos
        dx, dy = to_marker[0], to_marker[1]
        distance = -(np.cos(yaw) * dx + np.sin(yaw) * dy)  # the camera looks backwards
        side = -np.sin(yaw) * dx + np.cos(yaw) * dy
        return distance, side, yaw

    def close(self):
        self.renderer.close()
