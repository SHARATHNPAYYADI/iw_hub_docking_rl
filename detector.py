"""Find the ArUco marker in an image and work out where it is.

This file knows nothing about MuJoCo. The same code can read an Isaac Sim image
or a real camera image, as long as we give it that camera's matrix K.
"""
import cv2
import numpy as np

MARKER_SIZE = 0.10  # m, width of the black square
MARKER_ID = 0

# The marker's four corners, measured from its centre, in the order OpenCV returns them.
_h = MARKER_SIZE / 2
_CORNERS_3D = np.array([[-_h, _h, 0], [_h, _h, 0], [_h, -_h, 0], [-_h, -_h, 0]])

_params = cv2.aruco.DetectorParameters()
_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # finer than one pixel
_detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), _params)


def camera_matrix(width, height, fovy_deg):
    """K tells OpenCV how the camera turns directions into pixels."""
    f = height / 2 / np.tan(np.radians(fovy_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def find_corners(gray):
    """Pixel positions of the marker's four corners, or None if it is not visible."""
    corners, ids, _ = _detector.detectMarkers(gray)
    if ids is None or MARKER_ID not in ids.ravel():
        return None
    return corners[list(ids.ravel()).index(MARKER_ID)][0].astype(float)


def detect(gray, K, dist=None):
    """Return the possible answers [(distance, side, yaw), ...], best match first.

    distance: m, straight back from the camera to the marker
    side:     m, positive = the marker is towards the robot's left
    yaw:      rad, the robot's heading (0 = perfectly square to the dock)

    The list is empty if the marker is not visible. A flat marker can give two
    yaws that both fit the picture, so there can be two answers.
    """
    corners = find_corners(gray)
    if corners is None:
        return []
    _, rotations, positions, _ = cv2.solvePnPGeneric(
        _CORNERS_3D, corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    answers = []
    for rotation, position in zip(rotations, positions):
        normal = cv2.Rodrigues(rotation)[0][:, 2]  # the direction the marker faces
        yaw = np.arctan2(-normal[0], -normal[2])
        answers.append((float(position[2, 0]), float(position[0, 0]), float(yaw)))
    return answers
