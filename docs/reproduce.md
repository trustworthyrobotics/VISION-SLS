# Reproducing the paper

Install the package first, with the `images` extra, as in the [README](../README.md#installation). The SDP benchmarks need a [MOSEK license](https://www.mosek.com/products/academic-licenses/) in `~/mosek/mosek.lic`.

The humanoid needs its compiled dynamics. The repository has the Linux version (`src/vision_sls/dyn/G1/G1_ddyn.so`). On macOS, build `G1_ddyn.dylib` once, with Pinocchio in an environment of its own:

```
conda create -n pinocchio -c conda-forge python=3.10 pinocchio casadi
conda activate pinocchio
cd src/vision_sls/dyn/G1
python generate_ddyn.py
clang -fno-global-isel -fPIC -shared G1_ddyn.c -o G1_ddyn.dylib
```

## What you can reproduce

**On any computer.** These results do not depend on images of the paper's computer:

- Table I: light-dark; the humanoid, in hours; and the 4D car with the perception errors on the original images instead of the camera.
- The plans of the 4D car, the quadrotor and the TurtleBot, with the paper settings.
- Fig. 3; its solve times depend on the computer.
- Table II, on the original image features.
- The F1/10 car, with our method and with the controller of Yang et al.
- The learned CBF baseline, which you train on images of your own computer; hours.

**Only with matching hardware, or a network trained again for yours.** The 4D car and the quadrotor see through a camera that PyBullet renders, and the rendered images may differ between GPUs. The perception networks were trained on images of a Linux computer with an NVIDIA GPU, so on other hardware this part may need to be trained again:

- Table I and Fig. 4, 4D car through the camera. For a Mac with M1 the images are corrected, and the repository has the recipe to train the network further.
- Table I and Fig. 5, quadrotor through the camera. The recipe trains the network and fits the noise bound again.

[Hardware and camera images](#hardware-and-camera-images) has the check for your computer and the recipe for the training.

**With the robot.** The runs of the TurtleBot (Fig. 1 c–e). The plan and the three recorded runs are here.

**Not included:** the camera frames of Fig. 1 (e), 14 of the 15 starts of the humanoid in Table I, the training images and training scripts of the car's and the quadrotor's networks, and the calibration data of the quadrotor. The trained networks and the fitted bounds of each experiment are here.

## Paper and revised settings

The solver has been developed further since the paper. `expe/configs` has both settings for each experiment that they affect:

| Setting | `paper/*.yaml` | `revised/*.yaml`, the default |
| --- | --- | --- |
| `delayed_process_noise`: process noise of a step, in the tube and its cost | at the state that it leads to | at the state that it comes from |
| `delayed_noise`: sensor noise in the gradient of the tube cost | at the same step | one step before |
| `convex_tube_cost`: Hessian of the tube cost | as it is | without its negative curvature |
| `qp_solver` | OSQP | qpOASES, exact |
| `max_iterations`, `accept_unconverged` | 20, then uses the last plan | 100, then gives no plan |
| `H_reg_coef` of the 4D car | 4 | 1 |

The paper settings give the plans of the original code; they need `casadi<3.8`, whose OSQP it used. The TurtleBot keeps the settings of its hardware plan, and the humanoid keeps OSQP, 20 iterations and the last plan; neither depends on the tube cost, so they have one setting. The commands below use the revised solver unless you pass `--config`:

```
python -m vision_sls.experiments light-dark --variant nonrobust --config expe/configs/paper/light-dark.yaml --output results/paper
```

Expected rates of success / constraint violation over the 15 starts of light-dark:

| Light-dark | Paper settings | Revised |
| --- | --- | --- |
| Ours | 100% / 0% | 100% / 0% |
| CE | 90.13% / 9.87% | 90.13% / 9.87% |
| NR | 87.73% / 12.27% | 92.93% / 7.07% |

Expected rates of the others with the paper settings, measured on a Mac with M1. The car and the quadrotor see through the camera, with the networks trained again for the M1, from the 15 starts: 10 rollouts each for the car, 50 for the quadrotor. The humanoid has 50 rollouts from its stored start, and its NR 50 from each of 15 random ones:

| | 4D car | Quadrotor | Humanoid |
| --- | --- | --- | --- |
| Ours | 100% / 1.3% | 100% / 0% | 100% / 0% |
| CE | 93.3% / 6.7% | 100% / 0% | the plan of ours |
| NR | 52.7% / 47.3% (`nonrobust-CE`) | 34.0% / 74.0% | 66.7% / 100% (without feedback) |
| NR of the 4D car with information gathering (`nonrobust`) | 10.0% / 96.7% | | |
| NR of the humanoid with feedback | | | 100% / 0% |

For the humanoid, the row NR applies the planned inputs without feedback; the other rates are those of the closed loop. The rollout file has both, without feedback as `rollout_states_open`: from the stored start, 42% of these rollouts violate a limit, for ours and NR alike. `expe/humanoid/random_starts.py`, with `--variant nonrobust` for NR, simulates the same plans from 15 random starts, 0.05 from the stored one over all 59 states and within the limits, with 50 rollouts each and random disturbances: ours and NR have 100% success and 0% violation with feedback, and without it about 66% and 100%. Planning took 2.7 hours for ours, which stops after 20 iterations, and 1.9 hours for NR, which converges after 9.

The 4D car has two non-robust variants, and neither tightens the constraints. `nonrobust` keeps the cost of the tubes that makes a plan gather information; `nonrobust-CE` leaves it out, as CE does, and is the row NR above. With the replayed errors of the original images, 50 rollouts per start, `nonrobust-CE` has 54.3% / 47.7% and `nonrobust` 13.6% / 94.7%. Through the camera:

```
python -m vision_sls.experiments.sweep --config expe/configs/paper/parking-lot.yaml --perception dino-local --vary variant=nonrobust-CE --vary index=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 --output table1/nonrobust-CE
```

With the revised solver all quadrotor plans converge, but for the 4D car only 11 of 15 starts do for ours, 15 for CE and 5 for NR: its averages would leave out the others.

**4D car: check the rendering first.** The car's perception network needs images like those it was trained on, above all when the car is under the roof, which is 97% opaque. `check_rendering.py` compares the measurement errors on images rendered here with those on the stored features of the original images, in about a minute. On an Apple M1:

| Median error, share within the planner's noise bound | Original images | M1, as PyBullet draws | M1, corrected as below |
| --- | --- | --- | --- |
| Car under the roof | 0.020, 100% | 0.372, 3% | 0.052, 91% |
| Car in the open | 0.021, 97% | 0.045, 78% | 0.025, 95% |

If your computer fails this check, rollouts through its camera do not test the method. `replay_errors.py` runs the same plans and controller without rendering. The measurement error of a state is then that of the trained network on the original image of the nearest of 5000 calibration states:

```
python expe/parking_lot/check_rendering.py
python expe/parking_lot/replay_errors.py --config expe/configs/paper/parking-lot.yaml --vary index=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 --jobs 2 --output results/replay
```

| Ours, 50 rollouts per start unless noted | Success | Violation |
| --- | --- | --- |
| Through the camera of an M1, 10 rollouts per start, paper settings, 15 starts | 100% | 1.3% |
| Replayed errors, paper settings, 15 starts | 100% | 0% |
| Replayed errors, revised solver, 11 starts with a plan | 100% | 0% |

The replay does not replace the camera: some plans turn further than the calibration headings (±135°) or pass just outside the calibrated positions, where the nearest error may be too small.

## Figures and tables

One command runs every experiment, from the root of the repository, with an experiment file of `expe/configs`:

```
python -m vision_sls.experiments --config expe/configs/revised/parking-lot.yaml --output results/fig4                  # plan
python -m vision_sls.experiments --config expe/configs/revised/parking-lot.yaml --output results/fig4 --simulate-only  # rollouts
```

The first solves the planning problem and saves the plan in `data/` of the output folder. The second simulates the closed loop from that plan, with the controller, simulator and perception of the file, and saves the rollouts next to it. Light-dark and the F1/10 car do both at once. `--variant` is `ours` (default), `CE` (certainty equivalent) or `nonrobust` (NR; the rates of the 4D car are those of `nonrobust-CE`, see above), `--rollouts` the number of rollouts, `--index` another start state and `--seed` other disturbances. The parking lot and quadrotor rollouts render each camera image in PyBullet and pass it through DINOv2, which opens a window. The figure scripts then read the folder `--results`.

| Result | Experiment | File in `expe/configs` | Variants | Then | Time |
| --- | --- | --- | --- | --- | --- |
| Fig. 1 (b), all states of the humanoid | humanoid | `humanoid.yaml` | ours | `python expe/humanoid/plot_rollout.py` | hours |
| Fig. 1 (c) | TurtleBot | `turtlebot.yaml`, then the robot | CE | `python expe/hardware/plot_rollout.py` | seconds |
| Fig. 3 | light-dark | `revised/light-dark.yaml` | ours, CE | `python expe/light-dark/plot.py` | seconds |
| Fig. 4 | 4D car | `revised/parking-lot.yaml`; `paper/parking-lot.yaml` for nonrobust | ours, CE, nonrobust | `python expe/parking_lot/plot.py` | minutes |
| Fig. 5 | quadrotor | `revised/quadrotor.yaml` | ours, CE, nonrobust | `python expe/quad_perception/plot_with_baselines.py`; `python expe/quad_perception/plot_rollout.py` for all states | minutes |
| Table I | all four | the sweeps below | | | hours |
| Sec. VIII-A | F1/10 car | `f1tenth.yaml`, see below | ours | `python expe/f1tenth/train_lidar.py` trains the network again | minutes |
| Learned CBF baseline | 4D car | `cbf.yaml`, see below | | `python expe/learned_cbf/summarize.py` | hours |
| Table II | 4D car | none | | `python expe/parking_lot/train_error_bound.py`, `python expe/parking_lot/verify_perception.py` | |

For example, Fig. 4:

```
python -m vision_sls.experiments --config expe/configs/revised/parking-lot.yaml --output results/fig4
python -m vision_sls.experiments --config expe/configs/revised/parking-lot.yaml --output results/fig4 --variant CE
python -m vision_sls.experiments --config expe/configs/paper/parking-lot.yaml --output results/fig4 --variant nonrobust   # the revised solver finds no plan here
python -m vision_sls.experiments --config expe/configs/revised/parking-lot.yaml --output results/fig4 --simulate-only
python -m vision_sls.experiments --config expe/configs/paper/parking-lot.yaml --output results/fig4 --variant nonrobust --simulate-only
python expe/parking_lot/plot.py --results results/fig4   # results/fig4/imgs/parking_lot_full.png
```

**Table I** averages 15 random initial states with 50 rollouts each. A sweep solves the plan of each start and variant, runs its rollouts and writes one row per run in `sweep.csv`:

```
SETTINGS=paper    # or revised
CONFIGS=$(git rev-parse --show-toplevel)/expe/configs/$SETTINGS
STARTS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
for experiment in light-dark parking-lot quadrotor; do
  python -m vision_sls.experiments.sweep --config $CONFIGS/$experiment.yaml --vary variant=ours,CE,nonrobust --vary index=$STARTS --output table1/$SETTINGS/$experiment
done
python -m vision_sls.experiments.sweep --config $CONFIGS/../humanoid.yaml --vary variant=ours,CE,nonrobust --output table1/humanoid   # one start, with feedback; ours and CE share their plan. NR without: expe/humanoid/random_starts.py
python -m vision_sls.experiments.sweep --config $CONFIGS/parking-lot.yaml --vary variant=nonrobust-CE --vary index=$STARTS --output table1/$SETTINGS/parking-lot-nr   # NR of the 4D car
```

`--jobs 4` runs four settings at a time; keep one for the parking lot and the quadrotor, whose rollouts open a PyBullet window each. The success rate (SR) and constraint-violation rate (CVR) of each variant are the means of the columns `success_rate` and `violation_rate` over its rows:

```
python -c "import csv, sys, statistics as s; rows = list(csv.DictReader(open(sys.argv[1])))
for v in dict.fromkeys(x['variant'] for x in rows):
    r = [x for x in rows if x['variant'] == v and x['success_rate']]
    print(v, 'SR %.2f%%' % (100 * s.mean(float(x['success_rate']) for x in r)), 'CVR %.2f%%' % (100 * s.mean(float(x['violation_rate']) for x in r)))" table1/paper/parking-lot/sweep.csv
```

**F1/10 car (Sec. VIII-A).** The car drives 14 m along a hallway and measures with a LiDAR, 100 rollouts from random positions across the hallway:

```
python -m vision_sls.experiments --config expe/configs/f1tenth.yaml --output results/f1tenth
```

All rollouts are safe (constraint violation rate 0%). Two parts are made for this repository, and not from the [first version of the code](https://github.com/nexuszhan/VISION-SLS/tree/benchmark):

- **The network** is trained here, for the measurement matrix `C` of the first version. The plan assumes a constant noise bound of 0.5, which holds for 99.9% of the scans at states between those of the training.
- **The LiDAR** is written anew, as the first simulator is under the GPL. It gives the same distances.

The paper compares with the rate in the article of [Yang et al.](https://arxiv.org/abs/2304.00194) We wrote their controller after it, without their code: a barrier function that keeps the estimated position 0.35 m, the margin of the article, away from the walls. `vanilla-cbf` has no margin and trusts the estimate:

```
python -m vision_sls.experiments --config expe/configs/robust-cbf.yaml --output results/robust-cbf
python -m vision_sls.experiments --config expe/configs/robust-cbf.yaml --controller vanilla-cbf --output results/robust-cbf
```

Of 100 rollouts, 100 are safe with the margin and none without it.

- **The task is ours:** 14 m of hallway. That of the article goes on around the corner.
- **The nominal controller is our choice**, as the article does not give its gains nor its reference: a proportional one towards the next hallway, which pulls the car to the wall. One along the middle of the hallway stays safe without a margin too.
- **The network is trained anew** with `train_lidar_state.py`. 75% of its errors, across the hallway and of the heading, are below 0.08.

**Learned CBF.** The baseline follows a nominal IPOPT trajectory and replaces the inputs after which a network, trained on images of the scene, sees the car too close to an obstacle. It observes the true state and may render the image of any state, which our controller cannot. The trained network is in the repository, so the first two commands are only needed to train it again:

```
python expe/learned_cbf/generate_cbf_data.py      # 100,000 images, 1.2 GB
python expe/learned_cbf/train_cbf.py              # expe/learned_cbf/checkpoints/distance.pt
python -m vision_sls.experiments.sweep --config expe/configs/cbf.yaml --vary index=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 --output table1/cbf
python expe/learned_cbf/summarize.py table1/cbf
```

`summarize.py` prints the rates of each start by two definitions, next to those noted in the first version of the code. That version stops a run at the goal or at a collision, and only counts collisions as violations; the other experiments always simulate the full horizon, and count the limits of the states and the goal region as well.

| Learned CBF, 15 starts × 50 rollouts | Success | Violation |
|---|---|---|
| Definitions of the first version | 65.9% | 33.2% |
| Definitions of the other experiments | 65.7% | 45.1% |

This took about 75 minutes on an M1 with `--jobs 3`. What this version of the baseline does, next to the [first one](https://github.com/nexuszhan/VISION-SLS/tree/benchmark):

- **New plans start at their first input**, which the first version skips. With exact distances instead of the network, 10 rollouts per start succeed in 29% that way and in 77% with the first input.
- **The network is trained here.** It has a mean validation error of 4 cm.
- **The car is the 4D model of the paper.**
- **The search for a safe input ends after 10 draws of 10 inputs**, not after 0.5 s, so that the results do not depend on the computer.

Notes on single results:

- **Fig. 3 (a, b).** `expe/light-dark/plot.py` shows the solve times and tube costs measured for horizons 20 to 60, written in the script. `python expe/light-dark/measure_scaling.py --config expe/configs/paper/light-dark.yaml --output results/fig3` measures them again, with ours and with MOSEK (needs a licence), and `--measured results/fig3/data/scaling.json` of `plot.py` shows the result. Solve times depend on the computer.
- **Fig. 1 (c), hardware.** `turtlebot.yaml` gives the plan that ran on the robot (variant CE), `data/turtlebot_CE_0.npz`. It needs `casadi<3.8`: the OSQP of later versions finds another plan. The runs on the TurtleBot 4 use the ROS 2 repository; `expe/hardware/plot_rollout.py` shows the three runs in `visited_poses_DINO_*.npz`.
- **Fig. 1 (a, b), humanoid.** The rollouts take the model's measurements; `--video` saves the PyBullet images of the first one in `video_frames`, the front view of (a). `random_starts.py` simulates the same plan from random starts, with and without feedback.
- **Table II.** `train_error_bound.py` fits the bound for every number of samples in the table and tests it on 2500 other states. The default solver takes seconds and needs no licence; `--solver mosek`, `gurobi` or `scipy` solves the mixed-integer program of the paper, which needs more than a few minutes from about 500 samples. `verify_perception.py` tests a bound on images rendered now. The calibration data of the 4D car (`expe/parking_lot/data`) and the data of the TurtleBot (`expe/hardware/dataset`, bound: `train_obs_error_bound.py`) are in this repository.
- **SDP benchmarks.** `parking-lot-sdp.yaml` solves the parking lot with MOSEK in about 15 minutes, `light-dark-sdp.yaml` light-dark; `expe/light-dark/compare_result.py` compares its plan with ours.

**Figures.** The scripts draw the figures of the paper into `imgs` of the folder `--results`, with 10 rollouts each. They need LaTeX. `--pdf` saves a vector figure too.

**Options of the training.** `expe/hardware/config/learn_model.yaml` sets the layers and activations, the weights of the loss, the decay of the learning rate, a start from trained weights, and logging to Weights & Biases (off by default: it sends the settings and losses to its server). `train_observability.py` writes `checkpoints/turtlebot_local_*.pt` and leaves the networks of the paper as they are.

Each plan and each set of rollouts comes with a record of the same name, such as `data/unicycle_of_perception_0.json`. `--config <record>` repeats a run. If the solver doesn't converge, the plan isn't saved and the record ends in `.failed.json`.

## Hardware and camera images

The perception networks only know the images that they were trained on, and PyBullet's images depend on the GPU.

| | Images of the paper | Our runs in this file |
|---|---|---|
| Computer | Linux, NVIDIA GPU with CUDA 11.7 | MacBook with Apple M1, 16 GB, macOS 26.5 |
| PyBullet | 3.2.7 | 3.2.5, which draws with the same code on a Mac |

**Check your computer** with `expe/parking_lot/check_rendering.py`. If the errors are larger than on the original images, train the network for your hardware, in one of the two ways below.

**Mac with M1.** Apple's OpenGL draws textures one row lower, shrinks them differently, and does not round the colour of the transparent roof before blending it. The camera of the parking lot makes up for this on a Mac (`simulation/pybullet_scenes.py`): in the camera image of the paper's Fig. 4, 99.8% of the pixels that the plot leaves visible are then equal to ours up to one of 256 levels. The images still differ slightly from those of the NVIDIA GPU on Linux. The images of the quadrotor need no correction: at start 0, 95% of the pixels are within 5 of 256 levels of the camera image in the PDF of the paper, which is compressed as JPEG.

**Training the network further, for your hardware.** This starts from the network of the paper and keeps `C`. For the 4D car it also keeps the noise bound and the plans:

```
python expe/rendering/render_features.py parking-lot_edges --count 3000   # images along both sides, 40 minutes on an M1
python expe/rendering/render_features.py parking-lot --count 1000         # random states, for the test
python expe/rendering/train_head.py parking-lot                           # a minute; tells the share of errors within the bound, before and after
python -m vision_sls.experiments.sweep --rollouts 10 --config expe/configs/paper/parking-lot.yaml --perception dino-local \
    --vary index=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 --output results/parking-lot
```

If `check_rendering.py` fails on your computer, add `python expe/rendering/render_features.py parking-lot --original` before the training: it renders the 5000 states whose original features are in this repository, and `train_head.py` then first maps your features to those.

The quadrotor has no original features in this repository, so its network is trained on images of your computer alone, and its noise bound is fitted again, to the errors at states that the training has not seen. The planner takes the new bound with `--noise-bound`, and plans anew:

```
python expe/rendering/render_features.py quadrotor --count 24000          # random states in the forest, 80 minutes on an M1
python expe/rendering/train_head.py quadrotor                             # minutes; trains, fits the bound and tells its coverage at other states
python -m vision_sls.experiments.sweep --rollouts 10 --config expe/configs/paper/quadrotor.yaml --perception dino-local \
    --noise-bound expe/rendering/checkpoints/quad_perception_bound.npz --vary index=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 --output results/quadrotor
```

The new bound is a polynomial of degree 2 in the position and the two tilt angles for each measurement, and nowhere below the median error. `--coverage` and `--degree` of `train_head.py` change it. The more images, the smaller the errors at new states, and with them the bound and the tubes.

**Training the perception from scratch.** The training images of the car and the quadrotor, and the scripts that made them, are not included. These are the settings of the networks in this repository:

| | 4D car | Quadrotor |
|---|---|---|
| Images | 512 x 512, the cameras in `simulation/pybullet_scenes.py` | the same |
| Features | class token of DINOv2 ViT-g/14, 1536 numbers | class token of DINOv2 ViT-L/14, 1024 numbers |
| Training samples | 300,000 | 2,000,000 |
| Network | 3 linear layers, 512 wide, GELU | 9 linear layers, 1024 wide, GELU |
| Output | 3 numbers, trained together with the 3 x 4 matrix `C` | 5 numbers, with the 5 x 10 matrix `C` |
| Noise bound | polynomial of degree 3 in the position | polynomial of degree 4 in the position and the two tilt angles |

1. Draw random states and render them. Cover every state that a plan may reach, with a margin: the limits of the model, not only the area around the starts and goals. `render_features.py` does this and stores the features. An M1 renders about 1.3 images of the car per second, so 300,000 take 2.5 days; use an NVIDIA GPU, and the same one for the experiments.
2. Minimize `|network(features) - C x| - weight * (smallest singular value of the observability matrix)`, equation (37) of the paper, over the network and `C`. `expe/hardware/train_observability.py` does this for the TurtleBot, with the weight `weight_observability`. Tune this weight for your images. The settings file of the car, a place to start, has a learning rate of 1e-3, batches of 64 and 10,000 epochs.
3. Fit the noise bound to other images with `train_error_bound.py`, and test it on a third set with `verify_perception.py`.
4. Plan again: a new `C` and a new bound change the plans.

## If your numbers differ

The record has what went into a run: the settings and seed, the task (start, goal, obstacles, time step, horizon, integrator, delay of the measurement), the definition of success and violation, the commit and the files changed since, the package versions, the computer, and the hashes of the plan and the network weights. The `.npz` next to it has what came out, with the noise of every rollout and whether each succeeded. Compare yours with ours:

```
python -m vision_sls.experiments.compare mine/data/rollout_0.json theirs/data/rollout_0.json
```

It lists every difference in what went in, then the rates with their 95% intervals: with 50 rollouts, a measured 96% may be anything from 87% to 99%. If the noise is the same, it also compares the rollouts one by one, and tells at which step the first ones part. Look at the differences in that order: other settings, another definition of success, another plan, and only then versions and the computer.

**Comparing controllers.** The noise depends only on the seed, the start and the disturbance, and is drawn before the simulation. So all controllers and variants meet the same noise, and `compare` on two of them counts the rollouts that only one of them solves, which tells more than two rates. Only the humanoid starts at the first state of its plan, which differs between plans by up to the solver's tolerance; `compare` then says that the starts differ.

**What the seed does not fix.** Another computer, version or number of threads rounds differently. The plans in `tests` agree up to the solver's tolerance on macOS and Linux. The PyBullet images depend on the graphics driver, and DINOv2 on the device (its code and weights are fixed), so expect small differences in the rollouts with images.


