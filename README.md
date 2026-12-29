# VISION-SLS: Safe Perception-Based Control from Learned Visual Representations via System Level Synthesis

**Antoine P. Leeman\*, Shuyu Zhan\*, Melanie N. Zeilinger, Glen Chou** (\* equal contribution) · ETH Zürich and Georgia Tech

**RSS 2026** · [Paper (arXiv)](https://arxiv.org/abs/2604.24894) · [Project page and videos](https://trustworthyrobotics.github.io/VISION-SLS/) · [Hardware code (ROS 2)](https://github.com/nexuszhan/turtlebot4_ws/tree/main)

<p align="center"><img src="docs/media/humanoid.gif" width="360" alt="The 59-dimensional G1 humanoid following a plan of VISION-SLS"></p>

A robot that steers from camera images never knows its state exactly: what it sees depends on where it is, and so does how wrong its estimate can be. VISION-SLS plans a trajectory **and** a feedback controller that keep the robot safe for every perception error within a learned bound, so constraints such as obstacles hold with a guarantee, not on average.

<p align="center"><img src="docs/media/method.png" width="760" alt="Each camera image goes through DINOv2 features and a learned map to a low-dimensional measurement; the SLS controller turns the measurements into inputs"></p>

1. **Perception.** Each camera image goes through a pretrained vision model (DINOv2) and a small learned map to a low-dimensional measurement, with an error bound that depends on the state and is calibrated on data.
2. **Planning.** System Level Synthesis optimizes the nominal trajectory and a causal output-feedback controller together, so that the whole tube of possible trajectories satisfies the constraints. Where perception is poor, the plan moves the robot to see better first.
3. **Solver.** Sequential convex programming with Riccati recursions solves this nonconvex problem in seconds, where a generic SDP solver takes minutes.

## Results

Success rate in closed loop, under random disturbances, against a certainty-equivalent (CE) and a non-robust (NR) controller (Table I of the paper):

| | Ours | CE | NR |
| --- | --- | --- | --- |
| Light-dark | **100%** | 90.1% | 87.7% |
| 4D car, through the camera | **98.5%** | 93.5% | 48.1% |
| 10D quadrotor, through the camera | **100%** | 100% | 29.5% |
| 59D humanoid | **100%** | 100% | 2% |

On a TurtleBot 4 steering from its onboard camera, all 3 runs stayed inside the planned tube and avoided the furniture.

### What you can reproduce

- **On any computer:** the light-dark results, all plans, and the 4D car with its recorded perception errors instead of the camera.
- **With matching hardware:** the rollouts of the 4D car and the quadrotor through the camera. The rendered images may differ between GPUs, and the perception networks were trained on those of an NVIDIA GPU on Linux, so other hardware may need its own training. For macOS on an M1 we propose a fix of the images of the 4D car, which still differ slightly from the original ones; those of the quadrotor need none.
- **With the robot:** the TurtleBot runs. The three recorded ones are here.

For the humanoid, the repository has one start and draws the others at random near it.

[Reproducing the paper](docs/reproduce.md#what-you-can-reproduce) has the commands, the check of your computer's images and the training recipe.

## Installation

```
git clone https://github.com/trustworthyrobotics/VISION-SLS.git && cd VISION-SLS
conda create -n vision-sls python=3.10 && conda activate vision-sls       # Linux
conda env create -f environment-macos.yml && conda activate vision-sls    # macOS (Apple silicon)
pip install -c requirements.lock -e ".[dev,images]"     # leave out images to run the planners only, without PyBullet and DINOv2
pytest -m "not regression"         # a minute
```

`requirements.lock` has the versions that the tests run with.

## Quick start

Every experiment runs with the same command, from the root of the repository. An experiment file names the robot, the controller, the simulator and the perception:

```
# Light-dark: plan, then 50 rollouts, in seconds
python -m vision_sls.experiments light-dark --output results/light-dark

# The 4D car through the PyBullet camera and DINOv2: plan, then 10 rollouts
# (opens a window; the rates need matching hardware, see above)
python -m vision_sls.experiments --config expe/configs/revised/parking-lot.yaml --output results/parking-lot
python -m vision_sls.experiments --config expe/configs/revised/parking-lot.yaml --output results/parking-lot --simulate-only --rollouts 10

# The same plan without images: another simulator and perception, nothing else changes
python -m vision_sls.experiments --config expe/configs/revised/parking-lot.yaml --output results/parking-lot --simulate-only --simulator model --perception model
```

Each run writes its plan, its rollouts and a record of its configuration in `data/` of the output folder.

## Compare your own method

Compare perception-based output-feedback controllers on the same task, under the same noise:

| To add | Write | Add an entry to |
| --- | --- | --- |
| Robot: dynamics, measurement equation, limits, noise | a `Model` that declares the unit and frame of its `states` and `inputs`, such as `src/vision_sls/dyn/light_dark_of.py` | |
| Experiment: start, goal, horizon, costs, obstacles | a function that returns a `Scenario`, such as `light_dark` in `src/vision_sls/experiments/scenarios.py` | `SCENARIOS`, same file |
| Controller | a class with `information` (what it observes and knows), `reset(env_ids)` and `act(observations)` | `CONTROLLERS` in `src/vision_sls/experiments/components.py` |
| Simulator | a class with `initial_state`, `step`, `observe` and `close` | `SIMULATORS`, same file |
| Perception | a class with `measure(observations, noise)` | `PERCEPTIONS`, same file |

The entry can also be in a script of your own, so that this repository stays unchanged. [The code](docs/code.md) has a complete example. Components that do not fit together, or not to the robot, are an [error before planning](docs/code.md#contracts-between-the-components).

A sweep then runs the controllers side by side and writes the success and violation rates of each in `sweep.csv`, here for ours and the plan without feedback:

```
python -m vision_sls.experiments.sweep light-dark --vary controller=sls,open-loop --output results/comparison
```

[The code](docs/code.md) describes these interfaces.

## Documentation

- [Reproducing the paper](docs/reproduce.md): the commands behind each figure and table.
- [The code](docs/code.md): the components (planner, policy, simulator, perception, evaluator), how to add one, experiment files, sweeps over model coefficients.

## Citation

```bibtex
@inproceedings{leeman2026visionsls,
  title     = {{VISION-SLS}: Safe Perception-Based Control from Learned Visual Representations via System Level Synthesis},
  author    = {Leeman, Antoine P. and Zhan, Shuyu and Zeilinger, Melanie N. and Chou, Glen},
  booktitle = {Robotics: Science and Systems (RSS)},
  year      = {2026},
  note      = {Extended version: arXiv:2604.24894}
}
```

## License

MIT, see [LICENSE](LICENSE). The robot models and some images come from others, see [THIRD_PARTY.md](THIRD_PARTY.md).
