"""Check that the rear camera finds the marker and measures it correctly.

Run:  python check_marker.py

It also saves rear_view.png, a picture of what the rear camera sees.
"""
import cv2
import numpy as np

from camera import RearCamera
from detector import detect, find_corners
from robot import Robot

robot = Robot()
camera = RearCamera(robot)

# 1. Look from the start position and save the picture.
gray = camera.picture()
corners = find_corners(gray)
picture = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
if corners is not None:
    cv2.polylines(picture, [np.round(corners).astype(np.int32)], True, (0, 255, 0), 3)
    distance, side, yaw = detect(gray, camera.K)[0]
    cv2.putText(picture, f"distance {distance:.2f} m   side {side * 1000:+.0f} mm", (40, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
cv2.imwrite("rear_view.png", picture)
print(f"Marker {'found' if corners is not None else 'NOT found'} from the start position. Saved rear_view.png\n")

# 2. Put the robot at random places and compare the camera's answer with the truth.
rng = np.random.default_rng(1)
rows, missed, wrong_first = [], 0, 0
while len(rows) + missed < 150:
    robot.reset(x=rng.uniform(1.05, 2.2), y=rng.uniform(-0.15, 0.15), yaw=rng.uniform(-0.2, 0.2))
    true_distance, true_side, true_yaw = camera.truth()
    if abs(np.arctan2(true_side, true_distance)) > np.radians(40):
        continue  # the marker is outside the picture, so nothing to test
    answers = detect(camera.picture(), camera.K)
    if not answers:
        missed += 1
        continue
    # Of the two possible yaws, compare the one closest to the truth.
    yaw_errors = [abs(a[2] - true_yaw) for a in answers]
    best = int(np.argmin(yaw_errors))
    wrong_first += best != 0
    rows.append([true_distance, abs(answers[0][0] - true_distance) * 1000,
                 abs(answers[0][1] - true_side) * 1000, np.degrees(yaw_errors[best])])
camera.close()

rows = np.array(rows)
print("Average error, by distance from the marker:")
print("  distance       distance error   side error   yaw error")
for low, high in [(0.3, 0.6), (0.6, 0.9), (0.9, 1.2), (1.2, 1.5)]:
    part = rows[(rows[:, 0] >= low) & (rows[:, 0] < high)]
    print(f"  {low:.1f} to {high:.1f} m   {part[:, 1].mean():8.1f} mm   {part[:, 2].mean():7.1f} mm   {part[:, 3].mean():6.1f} deg")
print(f"\nThe first of the two possible yaws was the wrong one in {wrong_first} of {len(rows)} pictures.\n")

near = rows[rows[:, 0] < 0.6]
checks = [
    (corners is not None, "marker found from the start position"),
    (missed <= 3, f"marker found in {len(rows)} of {len(rows) + missed} random pictures"),
    (near[:, 2].mean() < 2, f"side error near the dock: {near[:, 2].mean():.1f} mm (limit 2 mm)"),
    (rows[:, 1].mean() < 10, f"average distance error: {rows[:, 1].mean():.1f} mm (limit 10 mm)"),
]
for ok, text in checks:
    print(f"{'PASS' if ok else 'FAIL'}  {text}")
print("\nMarker check passed." if all(ok for ok, _ in checks) else "\nSomething is off.")
