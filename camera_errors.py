"""Realistic camera problems, added to the pictures that MuJoCo renders.

MuJoCo draws a perfectly clean picture. Here we add what a real camera has to deal with:

    glare    a lamp mirrored in the marker's shiny surface. The spot moves as the robot moves.
    shadow   something blocks the light on part of the marker
    blur     the lens is out of focus, and the picture smears while the robot moves
    dirt     patches of the marker are covered

Glare, shadow and dirt are painted on the marker itself, so they get bigger as the robot
comes closer, just like on a real marker.

Run:  python camera_errors.py     (saves error_examples.png, one picture of every error)
"""
import cv2
import mujoco
import numpy as np

from camera import HEIGHT, WIDTH, RearCamera

# How bad each error is at level 1 (mild), 2 (strong) and 3 (extreme).
# These numbers are our own choice, not measurements from a real camera. We picked them so that
# docking starts to fail somewhere between mild and extreme.
GLARE = {1: (0.010, 120), 2: (0.015, 180), 3: (0.020, 250)}  # size of the spot (m), brightness (255 = white)
SHADOW = {1: 0.40, 2: 0.55, 3: 0.70}                         # how much light is blocked
BLUR = {1: (1.0, 0.02), 2: (1.75, 0.035), 3: (2.5, 0.05)}    # focus blur (pixels), exposure time (s)
DIRT = {1: 0.01, 2: 0.03, 3: 0.06}                           # part of the marker that is covered
KINDS = ["glare", "shadow", "blur", "dirt"]
LEVELS = {1: "mild", 2: "strong", 3: "extreme"}

# We paint on a flat sheet that lies over the dock's back panel.
SCALE = 2000                              # sheet pixels per metre
LEFT, TOP = -0.25, 0.35                   # m, the sheet's corner on the panel
SHEET = (int(0.29 * SCALE), int(0.50 * SCALE))  # rows, columns. It stops at the bottom of the card
MARKER_Z = 0.13                           # m, height of the marker's centre
CARD, MARKER = 0.07, 0.05                 # m, half the width of the white card and of the black square


class DirtyCamera(RearCamera):
    """The rear camera, with errors. set_errors() chooses which ones."""

    def __init__(self, robot):
        super().__init__(robot)
        rows, columns = np.mgrid[: SHEET[0], : SHEET[1]]
        self.y = LEFT + columns / SCALE   # where every sheet pixel is on the panel
        self.z = TOP - rows / SCALE
        # Leave out MuJoCo's own shadows: twice as fast, and it changes the measured distance by only 0.3 mm.
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self.set_errors({}, 0)

    def set_errors(self, levels, seed):
        """levels: for example {"glare": 2, "dirt": 1}. The seed decides where they fall."""
        self.levels = levels
        self.rng = np.random.default_rng(seed)
        place = np.random.default_rng(seed + 1_000_000)
        # Always draw all random numbers, so one error does not change where another one falls.
        shadow_angle, shadow_shift = place.uniform(0, 2 * np.pi), place.uniform(-0.03, 0.03)
        self.lamp_spot = place.uniform(-MARKER, MARKER, 2)  # where the glare is at the start
        self.lamp_distance = place.uniform(2, 5)            # m, from the panel to the lamp
        self.lamp = None
        specks = place.normal(size=SHEET).astype(np.float32)
        dirt_color = place.uniform(60, 170)

        self.keep = np.ones(SHEET, np.float32)   # the picture is multiplied by this...
        self.add = np.zeros(SHEET, np.float32)   # ...and then this is added
        if "dirt" in levels:
            patches = cv2.GaussianBlur(specks, (0, 0), 0.005 * SCALE)
            on_marker = (abs(self.y) < MARKER) & (abs(self.z - MARKER_Z) < MARKER)
            limit = np.quantile(patches[on_marker], 1 - DIRT[levels["dirt"]])
            dirty = (patches > limit) & (abs(self.y) < CARD) & (abs(self.z - MARKER_Z) < CARD)
            self.keep[dirty], self.add[dirty] = 0, dirt_color
        if "shadow" in levels:
            across = self.y * np.cos(shadow_angle) + (self.z - MARKER_Z) * np.sin(shadow_angle)
            shade = 1 / (1 + np.exp(-(across - shadow_shift) / 0.001))  # an edge a few mm wide
            light = (1 - SHADOW[levels["shadow"]] * shade).astype(np.float32)
            self.keep, self.add = self.keep * light, self.add * light

    def glare(self, eye):
        """The mirrored lamp, seen from the camera position `eye`."""
        size, brightness = GLARE[self.levels["glare"]]
        away = eye[0] + 0.299                       # m, from the camera to the panel
        share = away / (away + self.lamp_distance)  # where the line to the mirrored lamp meets the panel
        here = np.array([eye[1], eye[2]])
        if self.lamp is None:  # hang the lamp so that the glare starts on the marker
            spot = self.lamp_spot + [0, MARKER_Z]
            self.lamp = here + (spot - here) / share
            self.lamp_size = size / share
        y, z = here + (self.lamp - here) * share
        size = self.lamp_size * share
        on_card = (abs(self.y) < CARD) & (abs(self.z - MARKER_Z) < CARD)
        far = ((self.y - y) ** 2 + (self.z - z) ** 2) / size**2
        return (brightness * np.exp(-far / 2) * on_card).astype(np.float32)

    def smear(self, exposure):
        """How many pixels (right, down) the marker moves while the picture is taken."""
        model, data = self.robot.model, self.robot.data
        speed = np.zeros(6)  # turning, then moving, seen from the camera
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_CAMERA, model.camera("rear_camera").id, speed, 1)
        camera = data.camera("rear_camera")
        x, y, z = camera.xmat.reshape(3, 3).T @ (data.geom("marker").xpos - camera.xpos)
        mx, my, mz = -speed[3:] - np.cross(speed[:3], [x, y, z])
        f = self.lens()[0, 0]
        return exposure * f * np.array([-mx / z + x * mz / z**2, my / z - y * mz / z**2])

    def lens(self):
        """The true camera matrix. (self.K is what the detector believes.)"""
        f = HEIGHT / 2 / np.tan(np.radians(self.robot.model.camera("rear_camera").fovy[0]) / 2)
        return np.array([[f, 0, WIDTH / 2], [0, f, HEIGHT / 2], [0, 0, 1.0]])

    def picture(self, noise=4.0):
        self.renderer.update_scene(self.robot.data, "rear_camera")
        image = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2GRAY).astype(np.float32)
        camera = self.robot.data.camera("rear_camera")
        if {"glare", "shadow", "dirt"} & set(self.levels):
            add = self.add + self.glare(camera.xpos) if "glare" in self.levels else self.add
            # Where does every sheet pixel land in the picture? First sheet -> world, then world -> picture.
            world = np.array([[0, 0, -0.299], [1 / SCALE, 0, LEFT], [0, -1 / SCALE, TOP]])
            world[:, 2] -= camera.xpos
            to_picture = self.lens() @ np.diag([1, -1, -1]) @ camera.xmat.reshape(3, 3).T @ world
            image = image * cv2.warpPerspective(self.keep, to_picture, (WIDTH, HEIGHT), borderValue=1)
            image += cv2.warpPerspective(add, to_picture, (WIDTH, HEIGHT), borderValue=0)
        image = np.clip(image, 0, 255)
        if "blur" in self.levels:
            focus, exposure = BLUR[self.levels["blur"]]
            image = cv2.GaussianBlur(image, (0, 0), focus)
            right, down = self.smear(exposure)
            half = int(np.ceil(np.hypot(right, down) / 2)) + 1
            line = np.zeros((2 * half + 1, 2 * half + 1), np.float32)
            for t in np.linspace(-0.5, 0.5, 8 * half):
                line[round(half + t * down), round(half + t * right)] += 1
            image = cv2.filter2D(image, -1, line / line.sum())
        grain = self.rng.standard_normal(image.shape, dtype=np.float32) * noise
        return np.clip(image + grain, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    from detector import find_corners
    from robot import Robot

    robot = Robot()
    camera = DirtyCamera(robot)
    robot.reset(1.75, 0.05, 0.05)
    for _ in range(10):
        robot.step(-0.15, 0.2)  # moving and turning, so that the blur shows
    rows = []
    for level in LEVELS:
        tiles = []
        for kind in KINDS + ["all four"]:
            camera.set_errors({k: level for k in (KINDS if kind == "all four" else [kind])}, seed=4)
            gray = camera.picture()
            found = find_corners(gray) is not None
            x, y = WIDTH / 2, HEIGHT / 2
            to_marker = robot.data.camera("rear_camera").xmat.reshape(3, 3).T @ (
                robot.data.geom("marker").xpos - robot.data.camera("rear_camera").xpos)
            x += camera.lens()[0, 0] * to_marker[0] / -to_marker[2]
            tile = cv2.getRectSubPix(gray, (240, 240), (float(x), float(y)))
            tile = cv2.copyMakeBorder(cv2.resize(tile, (300, 300)), 40, 8, 4, 4, cv2.BORDER_CONSTANT, value=255)
            text = f"{kind}, {LEVELS[level]}: {'found' if found else 'NOT found'}"
            cv2.putText(tile, text, (6, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.53, 0, 1, cv2.LINE_AA)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    cv2.imwrite("error_examples.png", np.vstack(rows))
    camera.close()
    print("Saved error_examples.png")
