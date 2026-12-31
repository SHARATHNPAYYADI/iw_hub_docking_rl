"""Check that the robot stands correctly and the dock is where we expect.

Run:  python check_scene.py
"""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(HERE / "iw_hub_dock.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

start = data.body("base_link").xpos.copy()

# Let 5 seconds pass with the motors commanded to zero speed.
while data.time < 5.0:
    mujoco.mj_step(model, data)

end = data.body("base_link").xpos.copy()
moved_mm = np.linalg.norm(end[:2] - start[:2]) * 1000

# xmat is the body's rotation matrix. Its last number is 1.0 when the robot is level.
tilt_deg = np.degrees(np.arccos(np.clip(data.body("base_link").xmat[8], -1, 1)))

# The pad's front face is at x = 0, so the rear point's x is the gap to the dock.
gap = data.site("rear").xpos[0]

# Which robot parts touch the floor?
ground = model.geom("ground").id
touching = set()
for contact in data.contact[: data.ncon]:
    pair = [int(contact.geom[0]), int(contact.geom[1])]
    if ground in pair:
        pair.remove(ground)
        touching.add(model.geom(pair[0]).name)

checks = [
    ("Drifted while parked", f"{moved_mm:.2f} mm", moved_mm < 1),
    ("Tilt", f"{tilt_deg:.2f} deg", tilt_deg < 0.5),
    ("Axle height", f"{end[2]:.4f} m", abs(end[2] - 0.08) < 0.002),
    ("Gap from rear face to dock", f"{gap:.3f} m", abs(gap - 1.02) < 0.01),
    ("Touching the floor", ", ".join(sorted(touching)),
     touching == {"left_wheel", "right_wheel", "caster_l", "caster_r"}),
]
for name, value, ok in checks:
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value}")
print("\nScene check passed." if all(ok for *_, ok in checks) else "\nSomething is off.")
