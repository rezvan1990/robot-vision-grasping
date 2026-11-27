# Vision-guided grasping

A Franka Panda stands at a table in PyBullet. A simulated RGB-D camera looks at whatever was dropped there. Three policies read that depth image and each one tries a top-down pick. I count a pick as a success only if an object comes up with the hand.

The three policies, on the same scenes:

- **Centroid.** The tallest segmented cluster, fingers closing along world Y, no test of whether the object fits.
- **Antipodal.** Eight jaw angles on every cluster. A jaw has to be between 1.2 cm and 7.4 cm, with points at both fingertips and no neighbor in the finger rectangle.
- **Learned.** The same eight candidates, scored by a small conv net. The net never sees the antipodal score. Its labels are lifts from seeds 0–69, which are not in the evaluation.

Every number below is from one CPU run of this code: NumPy 1.26.4, PyBullet 3.2.7, a 4-core Xeon, no GPU. Evaluation seeds are 10000–10049. I did not copy a table from a paper. The trials are in `results/trials.json` and the aggregates in `results/summary.json`.

## Problem

The camera is a pinhole that matches PyBullet's OpenGL matrices. The depth buffer is unprojected to a point per pixel. Points that fall inside a robot-link bounding box (inflated by 1.2 cm) are dropped; the arm is also parked back at x < 0.31 so it is not sitting in the workspace. The table height is the mode of z inside the workspace, in 5 mm bins. Pixels more than 1.2 cm above that plane, and under 20 cm, are objects. Connected components smaller than 12 pixels are thrown out.

Objects are boxes, cylinders, a lego brick, and the PyBullet duck. The draw weights are 0.70 / 0.15 / 0.10 / 0.05. Most boxes are long and thin (about 9–13 cm by 2.4–3.6 cm), so only one jaw direction fits in the Panda's 8 cm opening. One box in four is 9–11 cm on both sides, and no top-down jaw fits. On seeds 10000–10049 that draw produced 450 objects: 355 boxes, 50 cylinders, 32 lego, 13 ducks. That is more boxes than 0.70 of 450. It is what those seeds did.

Clutter is 1, 3, or 5 objects. With one object the segmenter returned exactly one component on all 50 seeds. With three, the mean was 2.90 components (some pairs touch). With five, the mean was 3.82, and one scene collapsed to a single component. Touching objects are one cluster. The policies cannot pick them apart.

## Method

The grasp point is 2 cm under the top of the cluster, and never closer than 1.5 cm to the table. The hand goes there in three joint-space moves: a hover 20 cm up, a pre-grasp 10 cm up, then the grasp. Fingers close with lateral friction 1.0 and no friction anchor, so a jaw that is wider than the object does not twist the object into the hand. I set that friction, the tucked camera pose, and the 2 cm offset on seeds 0–7. Seeds 10000–10049 were not used for those choices.

A trial succeeds when, after the lift, some object's center is at least 5 cm above where it rested and within 7 cm horizontally of the gripper. `target_held` is the same test for the object whose settled xy was closest to the commanded grasp, within 8 cm. If the end effector is more than 2.5 cm off the command, the trial is `unreachable` and the fingers do not close.

The learned net takes a 16×16 height thumbnail, rotated so the candidate jaw lies on +x. One 5×5 convolution, stride 4, two filters, then a linear map from the 3×3×2 map to a logit. That is 2×5×5 + 2 + 18 + 1 = 71 parameters. Training is 60 epochs of Adam, learning rate 0.03, L2 10⁻³, seed 0. Each of the 70 training scenes executes the antipodal teacher's grasp and one other candidate. The label is whether that execution held an object. 106 of those 140 grasps succeeded. Training negative log likelihood ended at 0.223, against 0.554 for a constant predictor at the base rate. The weights are `checkpoints/quality_net.json`. The crops are `results/train_crops.npz`.

## What I added

The centroid rule and the antipodal test are standard. The measurements around them are this run:

- Both scores, and the net, executed on the same settled scene. The arm and the objects are put back before the next method moves.
- Clutter of 1, 3, and 5, on 50 seeds.
- Depth noise along the camera ray at 2 mm, 5 mm, 8 mm, and 15 mm, on the 3-object scenes. 2 mm and 5 mm are a short-range depth camera. 8 mm and 15 mm are a stress test: on seeds 0–7, 5 mm did not move the antipodal count and 15 mm did, so the sweep goes out to where it breaks.
- A second camera, from the front-left, with the extrinsics known. The point cloud is still in the world frame.
- Whether the object that came up was the one the grasp was aimed at.
- Where the segmenter merges a pile, and where 15 mm noise invents components.

## Results

Fifty seeds, overhead camera, no depth noise. The interval is a Wilson 95% interval. `target` is how many of the 50 held the object nearest the grasp. `s` is the mean wall time of perception plus the pick.

| Objects | Centroid | target | s | Antipodal | target | s | Learned | target | s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 29/50 (0.580, 0.442–0.706) | 29/50 | 0.134 | 42/50 (0.840, 0.715–0.917) | 42/50 | 0.127 | 30/50 (0.600, 0.462–0.724) | 30/50 | 0.136 |
| 3 | 36/50 (0.720, 0.583–0.825) | 35/50 | 0.221 | 49/50 (0.980, 0.895–0.996) | 49/50 | 0.247 | 40/50 (0.800, 0.670–0.888) | 40/50 | 0.215 |
| 5 | 39/50 (0.780, 0.648–0.872) | 32/50 | 0.320 | 47/50 (0.940, 0.838–0.979) | 47/50 | 0.320 | 39/50 (0.780, 0.648–0.872) | 34/50 | 0.317 |

Adding the three rows: antipodal 138/150, centroid 104/150, learned 109/150. Wilson intervals on those sums are 0.865–0.954, 0.615–0.762, and 0.650–0.792. Mean time over the 450 main trials is 0.226 s.

Antipodal is ahead at every clutter level. The gap is widest with one object, where a long box in the wrong orientation is the whole scene: the fixed jaw either fits or it does not, and a square that is too wide on both axes fails for everyone. With three or five objects the antipodal score can skip that box. Centroid still takes the tallest cluster. At five objects it held something on 39 seeds but the aimed-at object on only 32. Across the 150 scenes it came up with a different object 8 times. Antipodal did that 0 times. The learned score did it 5 times.

Of the main-grid trials whose nearest object was a box: centroid held that box on 63/115, antipodal on 97/105, the net on 77/120. Cylinders, which have no long axis: centroid 25/25, antipodal 21/25, the net 14/17. Duck and lego are too few to split by method (13 and 32 spawned, and centroid almost never aimed at the lego).

Failures on the 150 main trials, other than success:

| | not held | unreachable |
| --- | --- | --- |
| Centroid | 43 | 3 |
| Antipodal | 11 | 1 |
| Learned | 41 | 0 |

The net's misses are grasps that reached and did not hold. It is not failing inverse kinematics.

### Depth noise and the second camera

Three objects. The zero-noise overhead row is the middle row of the table above.

| Noise | Centroid | Antipodal | Learned |
| --- | --- | --- | --- |
| 0 | 36/50 | 49/50 | 40/50 |
| 2 mm | 37/50 | 48/50 | 36/50 |
| 5 mm | 31/50 | 49/50 | 30/50 |
| 8 mm | 22/50 | 42/50 | 23/50 |
| 15 mm | 1/50 | 3/50 | 0/50 |

Antipodal does not move at 2 mm or 5 mm (48/50 and 49/50, against 49/50 with clean depth). The centroid and the net are already down at 5 mm. At 8 mm the antipodal rate is 42/50, which is the one-object number. At 15 mm it is 3/50, and the net held nothing. That is not a subtle bias. At 15 mm the three-object scenes averaged 4.12 components and one scene had 9, against 2.90 and a maximum of 3 with clean depth. The segmenter is treating noise as objects.

The angled camera, clean depth, three objects: centroid 35/50 (0.700, 0.562–0.809), antipodal 48/50 (0.960, 0.865–0.989), learned 28/50 (0.560, 0.423–0.688). Antipodal and centroid barely move relative to the overhead row (49/50 and 36/50). The net drops from 40/50 to 28/50. It was trained on the overhead camera only.

![Success by method and clutter. Intervals are Wilson 95%.](assets/success_rates.png)

![Depth noise and camera, three objects.](assets/ablations.png)

## Figures

Seed 10000, three objects (two boxes and a cylinder), overhead, no noise. The antipodal jaw is on a box. That pick held the box. On the same scene the centroid held the cylinder, and the learned score did not hold anything.

![RGB, depth, segments, and the antipodal jaw](assets/perception.png)

The GIF is that antipodal pick.

![Antipodal pick, seed 10000, three objects](assets/pick.gif)

## Running it

`make demo` runs seed 10000 with three objects and writes `assets/demo_pick.gif`. It does not touch `results/`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make demo
python -m vggrasp.benchmark    # the run that wrote results/
```

PyBullet 3.2.7 publishes a wheel for Python 3.11 and not for 3.12, which is why the Docker image is 3.11. On 3.12 the wheel has to be built, and that needs Python headers. `numpy` stays below 2: this PyBullet build does not import against NumPy 2.

```bash
docker compose up --build
curl -s localhost:8000/health
curl -s -F depth=@examples/overhead_depth.npy -F method=antipodal -F camera=overhead localhost:8000/predict
```

The API is on port 8000, Gradio on 7860, the Streamlit dashboard on 8501. `POST /predict` takes a float32 `.npy` depth buffer in `[0, 1]` (or an `.npz` with a `depth` array) plus optional RGB. It returns the grasp in the world frame of the named camera preset, and a base64 PNG of the jaw drawn on the image. It does not start the simulator. `GET /health` says whether `checkpoints/quality_net.json` is present.

Without Docker:

```bash
PYTHONPATH=src python -m uvicorn vggrasp.api:app --port 8000
PYTHONPATH=src python app.py
PYTHONPATH=src python -m streamlit run dashboard/app.py
```

```mermaid
flowchart LR
  cam[RGB-D camera] --> seg[Depth segmentation]
  seg --> cen[Centroid top-down]
  seg --> ant[Antipodal score]
  seg --> net[Quality net]
  cen --> ik[Panda IK and lift]
  ant --> ik
  net --> ik
  ik --> log[Seeded success log]
  seg --> api[FastAPI /predict]
  api --> demo[Gradio]
  log --> dash[Streamlit dashboard]
  dash --> calc["Cost calculator (not a measurement)"]
```

![Same layout as a static diagram](assets/architecture.png)

### Cost calculator

`GET /savings` and the bottom of the dashboard multiply a success rate and a seconds-per-pick by numbers you type: picks per shift, shifts per year, a wage, and seconds spent recovering a miss. The response is marked `not_a_measurement`. It is not a cost observed anywhere.

If you pass `use_measured=true` and `results/summary.json` is the file from this run, the rate and the seconds default to the antipodal, 3-object, overhead, no-noise cell: 49/50 and 0.247 s. Those two inputs are measurements. The dollar figure is still just the product of those inputs with the wage and the recovery time you typed. The other defaults (200 picks a shift, 250 shifts, $25 an hour, 30 seconds to recover) are examples.

## Tests

GitHub Actions runs ruff and pytest. The tests build a depth buffer from the camera math and check `/health`, `/predict`, and `/savings`. They do not install PyBullet and they do not download anything.

```bash
pip install -r requirements-ci.txt
ruff check src tests app.py dashboard
pytest
```

## Layout

```
src/vggrasp/camera.py        OpenGL matrices and unprojection
src/vggrasp/segment.py       table plane and connected components
src/vggrasp/grasp.py         centroid and antipodal candidates
src/vggrasp/quality.py       the 71-parameter net
src/vggrasp/sim/workcell.py  Panda, table, objects, the pick
src/vggrasp/benchmark.py     the seeded run
src/vggrasp/api.py           FastAPI
app.py                       Gradio entry
dashboard/app.py             Streamlit
results/                     trials, summary, training crops
assets/                      figures, the pick GIF, the diagram
checkpoints/quality_net.json
```

## Limitations

This is a top-down parallel-jaw pick in a simulator. There is no side grasp, no suction, and no real arm. The depth image comes from PyBullet's tiny renderer, not from a depth-camera noise model, except for the Gaussian range noise in the ablation. Finger friction is 1.0 because a stickier contact let the gripper twist a too-wide box into the hand; that is a simulator choice, and a different friction would move the rates.

The segmenter knows the workspace rectangle and removes the robot from link bounding boxes. It is not a learned segmenter, and it merges objects that touch. At five objects that happens often enough that the mean component count is 3.82 rather than 5.

The learned net is small and the 140 labels are not a uniform sample of grasps: half of them are the teacher's pick. It fits those labels (0.223 against a 0.554 base-rate loss) and then loses to the teacher on the evaluation seeds, by a lot on the camera it was not trained on. I would not ship it over the geometric score.

A single wide box has nowhere else to grasp, so the one-object antipodal rate is 42/50 rather than the 49/50 at three objects. The policy looks better in clutter because it can refuse the object it cannot hold. That is not the same as getting better at hard objects.

## References

- Andreas ten Pas, Marcus Gualtieri, Kate Saenko, Robert Platt. Grasp Pose Detection in Point Clouds. The International Journal of Robotics Research, 2017. The antipodal test here is the geometric half of that idea: two contacts, a jaw that fits, and a collision check. https://arxiv.org/abs/1706.09911
- Douglas Morrison, Peter Corke, Jürgen Leitner. Closing the Loop for Robotic Grasping: A Real-time, Generative Grasp Synthesis Approach. RSS 2018. The net is not GG-CNN. It is a 71-parameter conv net trained on lifts from this simulator, which is the same job at a much smaller scale. https://arxiv.org/abs/1804.05172
- Erwin Coumans, Yunfei Bai. PyBullet, a Python module for physics simulation for games, robotics and machine learning. http://pybullet.org

The code in this repository is MIT. The PyBullet data meshes (the duck, the lego) stay under their own license and are not redistributed; they are loaded from the installed `pybullet_data` package.
