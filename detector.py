"""Find the ArUco marker in an image and work out where it is.

This file knows nothing about MuJoCo. The same code can read an Isaac Sim image
or a real camera image, as long as we give it that camera's matrix K.

Glare, shadows and dirt can hide part of the marker, so we do three things:
1. Accept a slightly damaged marker, and look at a brightened picture if nothing is found.
2. Measure the marker's four sides again, at 40 places each.
3. Ignore the places that don't fit on a straight line, because something covers them.
"""
import cv2
import numpy as np

MARKER_SIZE = 0.10  # m, width of the black square
MARKER_ID = 0

# The marker's four corners, measured from its centre, in the order OpenCV returns them.
_h = MARKER_SIZE / 2
_CORNERS_3D = np.array([[-_h, _h, 0], [_h, _h, 0], [_h, -_h, 0], [-_h, -_h, 0]])

_dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_params = cv2.aruco.DetectorParameters()
_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # finer than one pixel
_basic = cv2.aruco.ArucoDetector(_dictionary, _params)

_params = cv2.aruco.DetectorParameters()
# The marker's outline may be a bit damaged by glare or dirt, and one of its 16 squares may be wrong.
_params.polygonalApproxAccuracyRate = 0.08
_params.maxErroneousBitsInBorderRate = 0.6
_params.errorCorrectionRate = 1.0


def _make_detector(window, largest, step):
    """OpenCV turns the picture into black and white with several window sizes (in pixels)."""
    _params.adaptiveThreshWinSizeMin = window
    _params.adaptiveThreshWinSizeMax = largest
    _params.adaptiveThreshWinSizeStep = step
    return cv2.aruco.ArucoDetector(_dictionary, _params)


_quick = _make_detector(13, 73, 30)     # enough for most pictures
_thorough = _make_detector(3, 73, 10)   # slower, only used when the quick one fails

# Makes dark areas brighter, so that the part of a marker in the shadow can be read too.
_brighten = np.round(255 * (np.arange(256) / 255) ** 0.4).astype(np.uint8)


def camera_matrix(width, height, fovy_deg):
    """K tells OpenCV how the camera turns directions into pixels."""
    f = height / 2 / np.tan(np.radians(fovy_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


POINTS = 40    # places to measure along each side of the marker
NEEDED = 0.5   # this part of them must agree on a straight line...
AGREE = 1.0    # ...within this many pixels (1% of the side's length for big markers)
_t = np.linspace(0.06, 0.94, POINTS)
_pairs = np.array([(i, j) for i in range(POINTS) for j in range(i + POINTS // 4, POINTS)])


def straighten(gray, corners):
    """Measure the four sides of the black square again, and return better corners.

    We look for the step from black to white at 40 places along each side, then find the
    straight line that most of them agree on. Places with glare or dirt don't agree, so
    they are ignored. Returns None if too few places agree.
    """
    lines = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        length = np.linalg.norm(b - a)
        along = (b - a) / length
        out = np.array([along[1], -along[0]])  # away from the marker
        reach = max(3.0, 0.09 * length)
        steps = np.arange(-reach, reach + 0.25, 0.5)
        places = a + _t[:, None, None] * (b - a) + steps[None, :, None] * out
        brightness = cv2.remap(gray, places.astype(np.float32), None, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE).astype(float)
        change = cv2.GaussianBlur(np.diff(brightness, axis=1), (0, 0), 1.5, sigmaY=0.01)
        best = change.argmax(axis=1)
        clear = change[np.arange(POINTS), best] > 3
        inside = np.clip(best, 1, change.shape[1] - 2)
        l, m, r = (change[np.arange(POINTS), inside + d] for d in (-1, 0, 1))
        bend = np.where(abs(l - 2 * m + r) < 1e-9, -1, l - 2 * m + r)
        offset = steps[inside] + 0.25 + 0.5 * np.clip(0.5 * (l - r) / bend, -1, 1)
        # Try the line through every pair of places, and keep the one that most places agree with.
        i, j = _pairs.T
        slope = (offset[j] - offset[i]) / (_t[j] - _t[i])
        start = offset[i] - slope * _t[i]
        agree = (abs(start[:, None] + slope[:, None] * _t - offset) < AGREE * max(1, length / 100)) & clear
        agree = agree[agree.sum(axis=1).argmax()]
        if agree.sum() < NEEDED * POINTS:
            return None
        slope, start = np.polyfit(_t[agree], offset[agree], 1)
        lines.append((a + start * out, b + (start + slope) * out))
    better = []
    for k in range(4):  # a corner is where two sides cross
        (p, p2), (q, q2) = lines[k - 1], lines[k]
        d, e = p2 - p, q2 - q
        cross = d[0] * e[1] - d[1] * e[0]
        if abs(cross) < 1e-6:
            return None
        better.append(p + d * ((q - p)[0] * e[1] - (q - p)[1] * e[0]) / cross)
    return np.array(better)


def find_corners(gray):
    """Pixel positions of the marker's four corners, or None if it is not visible."""
    for detector, brighten in ((_quick, False), (_thorough, False), (_thorough, True)):
        corners, ids, _ = detector.detectMarkers(_brighten[gray] if brighten else gray)
        for c, i in zip(corners, [] if ids is None else ids.ravel()):
            if i == MARKER_ID:
                better = c[0].astype(float)
                for _ in range(2):  # the second time starts from better corners
                    better = better if better is None else straighten(gray, better)
                if better is not None:
                    return better
    return None


def find_corners_basic(gray):
    """The same with OpenCV's normal settings. stress_test.py --basic uses it for comparison."""
    corners, ids, _ = _basic.detectMarkers(gray)
    if ids is None or MARKER_ID not in ids.ravel():
        return None
    return corners[list(ids.ravel()).index(MARKER_ID)][0].astype(float)


def detect(gray, K, dist=None, find=find_corners):
    """Return the possible answers [(distance, side, yaw), ...], best match first.

    distance: m, straight back from the camera to the marker
    side:     m, positive = the marker is towards the robot's left
    yaw:      rad, the robot's heading (0 = perfectly square to the dock)

    The list is empty if the marker is not visible. A flat marker can give two
    yaws that both fit the picture, so there can be two answers.
    """
    corners = find(gray)
    if corners is None:
        return []
    _, rotations, positions, _ = cv2.solvePnPGeneric(
        _CORNERS_3D, corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    answers = []
    for rotation, position in zip(rotations, positions):
        normal = cv2.Rodrigues(rotation)[0][:, 2]  # the direction the marker faces
        yaw = np.arctan2(-normal[0], -normal[2])
        answer = (float(position[2, 0]), float(position[0, 0]), float(yaw))
        if np.all(np.isfinite(answer)):  # for some corner positions OpenCV returns nan
            answers.append(answer)
    return answers
