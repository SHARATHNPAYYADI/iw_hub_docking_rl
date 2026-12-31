# iw_hub docking with reinforcement learning

An iw_hub mobile robot learns to reverse onto a charging dock in MuJoCo. It finds the dock with a rear camera and an ArUco marker, and a policy trained with PPO does the driving. Training takes about 10 minutes on a laptop, without a GPU.

![The robot docks with the trained policy. Right: the rear camera's view, with the marker outlined in green](images/docking_demo.gif)

![Left: the robot in front of the dock. Right: the rear camera's view, with the detected marker outlined in green](images/scene.png)

## Results

Each controller docked from the same 1000 random starts, about 1 m from the dock:

| Controller | Docked | Typical time | Slowest 5% | Side error |
|---|---|---|---|---|
| Simple controller (hand-written) | 99.3% | 18.7 s | over 28.5 s | 4.7 mm |
| RL policy | 90.1% | 10.0 s | over 10.9 s | 6.0 mm |
| **RL + retry** | **99.8%** | **10.6 s** | over 18.1 s | 4.2 mm |

![Success rate and docking time of the three controllers](results/comparison.png)

- The **RL policy** alone is almost twice as fast as the simple controller, but in 99 of the 1000 starts it touched the dock crooked.
- **RL + retry** adds one rule: if the robot is about to touch the dock crooked, it drives forward and tries again. That keeps most of the speed and removes almost all of the failures.

A docking counts as good when the robot touches the dock within 20 mm and 3 degrees. Times and side errors are medians over the good dockings. Every single run is in [`results/comparison.csv`](results/comparison.csv).

These numbers assume a clean, well-lit marker. The next part shows what happens when it isn't.

## Stress test: glare, shadow, blur and dirt

A real camera has to deal with lamps, shadows and dirty markers. `stress_test.py` adds these errors to the rendered camera pictures and lets RL + retry dock from the same 60 starts at each level.

![The four camera errors at three levels](images/error_examples.png)

With OpenCV's normal marker detection, docking often failed. The driving was rarely the problem: the robot mostly couldn't find the marker, or lost it on the way. So `detector.py` now does more:

- It accepts a slightly damaged marker, and tries a brightened picture if it finds nothing.
- It measures the marker's sides again at 160 places and ignores the ones that don't fit, because glare or dirt covers them.

The policy is the same in both columns. It was not trained again.

| Error | Mild: before → after | Strong: before → after | Extreme: before → after |
|---|---|---|---|
| Glare | 100% → **100%** | 67% → **93%** | 7% → **37%** |
| Shadow | 92% → **100%** | 75% → **100%** | 18% → **100%** |
| Blur | 100% → **100%** | 98% → **100%** | 78% → **100%** |
| Dirt | 82% → **95%** | 62% → **93%** | 33% → **87%** |
| All four | 63% → **97%** | 7% → **40%** | not tested |

Without extra errors, both detectors docked from all 60 starts.

![Docking success before and after the better detector, for every error and level](results/stress_test.png)

![The same start with a dark shadow. Left: the normal detection never finds the marker. Right: the improved detector docks](images/stress_demo.gif)

**Glare is still the weak spot.** When a lamp hides too much of the marker, the robot can't find it. It then stays parked or stops, instead of guessing.

With 60 starts, each percentage can be off by about 6 to 13 points. Every run is in [`results/stress_pictures.csv`](results/stress_pictures.csv) and [`results/stress_basic.csv`](results/stress_basic.csv).

**Docking demo video:**

https://github.com/user-attachments/assets/77d09b91-df0c-46b3-a748-3330f42ccf7a

**Stress test video:**

https://github.com/user-attachments/assets/33b27d96-2064-4295-8a67-00bb3c08cc08

## Install

You need Python 3.10 or newer on Linux, or on Windows with WSL 2.

```bash
git clone https://github.com/SHARATHNPAYYADI/iw_hub_docking_rl.git
cd iw_hub_docking_rl
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # smaller, CPU-only version
pip install -r requirements.txt
```

Tested with Python 3.10 and MuJoCo 3.17, and with Python 3.12 and MuJoCo 4.2.

## Try it

Watch the trained policy dock. It simulates for some seconds first, then plays in the viewer:

```bash
python dock.py --rl --retry --start 12
```

Drive the robot yourself with the arrow keys (click inside the window first):

```bash
python drive.py
```

Dock from 10 random starts, using rendered camera pictures:

```bash
python check_docking.py                # simple controller
python check_docking.py --rl           # RL policy
python check_docking.py --rl --retry   # RL + retry
```

## Run the stress test

```bash
python camera_errors.py          # saves a picture of every error
python stress_test.py            # improved detector, 20 starts per test
python stress_test.py --basic    # OpenCV's normal detection
python stress_chart.py           # draws the before and after chart
python stress_test.py --numbers  # wider starts and tighter limits, without pictures
```

The two picture tests are slow. Use `--runs 60` for the numbers above, and `--workers 1` if your computer runs out of memory.

## Train your own policy

```bash
python train.py --out my_policy.zip
python check_docking.py --rl --policy my_policy.zip
python compare.py --policy my_policy.zip
```

Without `--out`, training overwrites the included `docking_policy.zip`. `compare.py` saves a new `comparison.png` and `comparison.csv` in the main folder and leaves `results/` alone.

## How it works

```
rear camera -> detector.py --+
                             +-> pose_filter.py -> controller.py -> v, w -> wheels
wheel movement --------------+
```

1. **Detector.** OpenCV finds the marker, and the code measures its four sides again to get more exact corners. From those it calculates the distance, side offset and angle. A flat marker can fit two different angles, so it can return two answers.
2. **Pose filter.** The estimate moves with the wheels, and each picture pulls it a little towards what the camera saw. It also chooses between the two marker angles.
3. **Controller.** It turns the estimated position into a forward speed `v` and a turn rate `w`, like `/cmd_vel` in ROS. All controllers get the same estimate, never the true position.

### The RL policy

- **Input, 7 numbers:** distance to the dock, side offset of the robot's rear, side offset of its wheel axle, angle, the last `v` and `w`, and the time since the marker was last seen.
- **Output, 2 numbers:** `v` (up to 0.15 m/s) and `w` (up to 0.3 rad/s), 10 times per second. A safety limit slows the robot down near the dock.
- **Reward:** getting closer, straighter and more centred is good. A good docking earns a bonus, and a crooked one, driving away or losing the marker costs points. Time and jerky driving cost a little.
- **Training:** PPO from Stable-Baselines3, with a small network (two layers of 64) and 1 million steps. The starts get harder during the first half.

Rendering pictures is slow, so training and `compare.py` calculate what the detector would answer and add errors to it. Every attempt also changes the wheel grip, robot weight, motor delay, camera delay, camera angle and missed pictures, so the policy can't rely on one perfect simulation. `check_docking.py` and `dock.py` use rendered pictures.

## Files

| File | What it does |
|---|---|
| `iw_hub_dock.xml`, `marker.png` | The MuJoCo scene: robot, dock, rear camera and marker (DICT_4X4_50, id 0) |
| `robot.py` | Turns `v` and `w` into wheel speeds, with acceleration limits and motor delay |
| `camera.py`, `detector.py` | Take a rear camera picture and find the marker in it |
| `pose_filter.py` | Combines wheels and camera into one position estimate |
| `controller.py` | The simple controller, the RL policy and RL + retry |
| `docking.py` | One complete docking attempt, and what counts as a good one |
| `docking_env.py`, `train.py` | The Gymnasium training environment and the PPO training |
| `docking_policy.zip` | The trained policy |
| `compare.py`, `results/` | The comparison on 1000 starts, and its results |
| `camera_errors.py` | Adds glare, shadow, blur and dirt to the camera pictures |
| `stress_test.py`, `stress_chart.py` | The stress test, and its before and after chart |
| `make_video.py`, `make_stress_video.py`, `videos/` | The demo videos, and the scripts that make them |
| `dock.py`, `drive.py` | Watch a docking, or drive by hand |
| `check_scene.py`, `check_drive.py`, `check_marker.py`, `check_docking.py` | Quick checks of each part, in this order |

## Limits

- Everything here is simulation. Nothing has been tested on a real robot.
- The robot's sizes come from NVIDIA's iw_hub model for Isaac Sim 5.1. The dock, the marker size and the rear camera position are assumptions, and so are the 20 mm and 3 degree limits.
- The results on 1000 starts use calculated camera errors. The stress test uses rendered pictures, but only 60 starts per number.
- We chose the glare, shadow, blur and dirt levels ourselves, so that failures start somewhere between mild and extreme. They are not measured from a real camera.

## License

[MIT](LICENSE)
