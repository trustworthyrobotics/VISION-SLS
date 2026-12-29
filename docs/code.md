# The code

`solver.solve(...)` returns an `SCPSolution`, with entries such as `solution.primal_x` or `solution["primal_x"]`. An invalid task raises a `ValueError` before solving; whatever happens after that is in the solution:

| Field | Meaning |
| --- | --- |
| `status` | how the solver stopped: `converged`; `max_iterations`, with the last plan; `infeasible`; `qp_failed`, the QP solver gave up, the problem may be feasible; `numerical_failure`, a singular matrix or NaN; `no_initial_trajectory`, from IPOPT |
| `reason` | of a failure, in the words of the solver that failed |
| `success` | there is a plan. Otherwise all its entries are missing, and `it_data` has the last iterates |
| `feasible` | the plan follows the nonlinear dynamics and satisfies the tightened constraints, up to `feasibility_tolerance` |
| `dynamics_error`, `max_constraint_violation` | the largest ones of the plan |

These are different things. A plan that stopped at `max_iterations` can be feasible, and a converged one infeasible, for example if its tube is larger than the goal. A feasible plan is robust for the linearised system only, so whether the robot reaches the goal is for the rollouts to tell. The runner saves an infeasible plan with a warning, and all these fields in its record.

The solver works in float64. The matrices that the recursions solve with are small and well conditioned: their largest condition number is 6.4 for light-dark, 1.3 for the 4D car and 15.6 for the quadrotor.

`python -m vision_sls.experiments.profiling parking-lot` measures where the time goes, before optimising anything: in the first solve, which also builds the CasADi functions and compiles with Numba; in each part of a later solve; and in one step of the closed loop, against the time step of the robot. For each part it gives the largest speedup that optimising it could bring (Amdahl's law). It takes the arguments of the experiments, so `--simulator model --perception model` leaves out the images. `--details` adds the time of each Python function (cProfile, whose `.prof` file opens with [SnakeViz](https://jiffyclub.github.io/snakeviz/)) and of the PyTorch operations (a timeline for [Perfetto](https://ui.perfetto.dev)). On an Apple GPU, the times of the operations are those of the CPU that starts them. Close other programs first: they change the shares too.

`python -m vision_sls.experiments <scenario>` runs any experiment from any folder, with or without a camera; `--help` lists the options, `--variant` and `--rollouts` choose the variant and the number of rollouts, `--output` selects where the results go, `--set tolerance=1e-4` changes an option of `SolverConfig`, and `--noise-bound` plans the quadrotor with a noise bound fitted to [the images of your computer](reproduce.md#hardware-and-camera-images). The scenarios are `light-dark`, `parking-lot`, `quadrotor`, `humanoid`, `turtlebot`, `f1tenth` and `parking-lot-sdp`.

An experiment can also be a YAML file, which groups what the plan and what the rollouts depend on; `expe/configs` has examples, with the solver settings of the [paper and the revised ones](reproduce.md#paper-and-revised-settings), and `ExperimentConfig.to_yaml()` writes any configuration in this form:

```yaml
scenario: parking-lot
plan:
  variant: ours
  solver: {tolerance: 1.0e-4}
rollouts:
  count: 50
  simulator: model
  perception: model
  true_model: {"E*": 2}
```

`python -m vision_sls.experiments --config expe/configs/parking-lot-sensitivity.yaml` plans it and `--simulate-only` then runs its rollouts (light-dark does both at once); options on the command line override the file, and a sweep takes it as the base of its grid.

Each setting has one place. `scenarios.py` defines the problem of an experiment (model, limits, weights, horizon, starts, obstacles) and its defaults, `expe/configs` has a file for each experiment of the paper with what differs from them, and there is one command for all of them. The scripts in `expe` are for the rest: figures, training, checks and timings. The files:

| Experiment | File in `expe/configs` |
| --- | --- |
| Light-dark, 4D car and quadrotor | `paper/*.yaml`, `revised/*.yaml` (the same as the defaults) |
| Humanoid | `humanoid.yaml` |
| TurtleBot, the plan that ran on the robot | `turtlebot.yaml` |
| SDP benchmarks (MOSEK) | `light-dark-sdp.yaml`, `parking-lot-sdp.yaml` |
| F1/10 car | `f1tenth.yaml` |
| Baseline on the F1/10 car, after Yang et al. | `robust-cbf.yaml` |
| Learned CBF baseline | `cbf.yaml` |
| Sensitivity to the process noise of the car | `parking-lot-sensitivity.yaml` |

A setting that is unknown, given twice or contradicts the variant is an error. The record of a run (`data/*.json`) has every setting of the solver and the whole problem, also what the configuration leaves at its default. So rollouts refuse a plan that was made with other settings and tell which ones, and a sweep plans again when a default or the problem has changed in the code. A change of the algorithm itself is not noticed: use another `--output` then.

The code is one package, `vision_sls`, in `src/vision_sls`. Each part has one job and meets the others through the interfaces of `interfaces.py`:

| Part | Job | Knows nothing of |
| --- | --- | --- |
| `solver` | our method. `SCP_OF_SLS` plans for a nonlinear model, `SolverConfig` lists its options, and `tube=` selects how the tube is computed: `RiccatiTube()` (default, fast) or `MosekTube()` (SDP benchmark) | simulators, networks, figures |
| `dyn` | dynamics and measurement models, which declare the order, units and frame of their states and inputs | simulators, networks |
| `control` | policies (controllers) for a batch of environments: `SLSPolicy` (output feedback from the plan), `TorchSLSPolicy` (the same on a GPU), `OpenLoopPolicy`, `LearnedCBFPolicy` and `RobustCBFPolicy` (baselines) | simulators, networks |
| `simulation` | `ModelSimulator` steps a model, possibly with other coefficients than the planner's (`true_model`); `pybullet_scenes` renders the camera images, `hallway` has the LiDAR of the F1/10 car | the solver |
| `perception` | `ModelSensor` (the model's measurement equation), `DinoPerception` (images through DINOv2 and a trained head), `LidarPerception` (LiDAR scans through a trained network), and the learned noise bounds | the solver |
| `training` | the training of the perception networks: settings (`config.py`), datasets, losses, the loop (`loop.py`), and networks that learn latent dynamics from images | the solver, simulators |
| `evaluation` | `Evaluator` runs the rollouts as one batch, gives each policy only what it observes, and measures success and constraint violations | which simulator, network or policy |
| `experiments` | the problems of the paper (`scenarios.py`), the components and planners by name (`components.py`, `planners.py`), the runner, sweeps and run records | |

Four smaller parts have what several others share: `contracts` (what can be declared and checked, see below), `geometry` (Minkowski sums, rotations), `plotting` (what the figures have in common; the scripts of the figures are in `expe`) and `settings` (YAML files in which an unknown or repeated setting is an error).

`expe/hardware/train_observability.py` shows how to train a perception network for another robot: choose or add its layers in `ARCHITECTURES` of `perception/networks.py`, describe the data and the optimizer in a settings file such as `expe/hardware/config/learn_model.yaml`, and pass a loss to `train_network`. A loss is any function of the network and a batch.

To add a component, write a class that follows its interface and add an entry to the dictionary of its kind, in `components.py` or in a script of your own. For example a controller that corrects the nominal input in proportion to the measurement error:

```python
"""python my_controller.py light-dark --controller proportional"""

import numpy as np

from vision_sls.contracts import RobotNeeds, coordinates
from vision_sls.experiments import main
from vision_sls.experiments.components import CONTROLLERS, ControllerEntry
from vision_sls.interfaces import Information


class ProportionalPolicy:
    information = Information(observes=frozenset({"measurement"}), knows=frozenset({"plan", "model"}))
    needs = RobotNeeds(coordinates(None, x="m", y="m"), coordinates(None, vx="m/s", vy="m/s"))  # all in one frame

    def __init__(self, plan, C, num_envs, gain=0.5):
        self.plan, self.C, self.gain = plan, C, gain
        self.t = np.zeros(num_envs, dtype=int)

    def reset(self, env_ids):
        self.t[env_ids] = 0

    def act(self, observations):
        expected = self.C @ self.plan.nominal_x[:, np.maximum(self.t - 1, 0)]  # a measurement is one step old
        inputs = self.plan.nominal_u[:, self.t].T - self.gain * (observations["measurement"] - expected.T)
        self.t += 1
        return inputs


CONTROLLERS["proportional"] = ControllerEntry(
    lambda scenario, plan, num_envs, simulator: ProportionalPolicy(plan, scenario.model.C, num_envs),
    ProportionalPolicy.information, needs=ProportionalPolicy.needs)

if __name__ == "__main__":
    raise SystemExit(main())
```

Its name then works like the others: on the command line, in an experiment file and in a sweep.

| Dictionary | An entry has a function of | What it declares |
| --- | --- | --- |
| `CONTROLLERS` in `components.py` | scenario, plan, number of environments, simulator | `information`; `planner`, whose plan it gets: `sls` (ours, the default), `nominal` or `straight`; `needs`, the states and inputs that it finds by their place (default: any robot) |
| `SIMULATORS` in `components.py` | scenario, model of the simulated robot | `gives`: `state`, `image` or `scan` |
| `PERCEPTIONS` in `components.py` | scenario, model of the simulated robot | `takes`, what the simulator has to give; `measures`: `output`, the `C x` of the planner (default), or `state` |
| `PLANNERS` in `planners.py` | scenario, configuration | `needs`, as above. The planner's `settings()` tell when a stored plan is still valid |
| `SCENARIOS`, `DISTURBANCES` in `scenarios.py` | see there | |

With `available=`, a component tells which scenarios have what it needs. What the components declare is checked before anything is planned, see [the contracts](#contracts-between-the-components).

Every controller goes through the same two steps, planning and rollouts. It only names its planner, so the runner and the sweep treat ours and the baselines alike: they store the plan with its record, reuse it while its settings are the same, and refuse it otherwise.

### Contracts between the components

A wrong combination should be an error that names both sides, as early as possible: a plan takes seconds to hours. This is what is written down in the code, and when it is checked:

| Contract | Where | When it is checked |
| --- | --- | --- |
| Methods and their arguments | `Protocol` classes in `interfaces.py` | by mypy; and when the component is made, before the first step |
| Names, such as `image` or `output` | `Literal` types in `interfaces.py` | by mypy; and when the entry is written |
| Settings | frozen dataclasses, strict YAML (`settings.py`) | when the file is read |
| What a component gives, takes and observes | its entry | before planning |
| Name, unit and frame of each state and input | `states` and `inputs` of the model | before planning, against the `needs` of the controller, the planner and the camera |
| Sizes of the model's matrices | `Model.check` | before planning |
| Shapes in a plan, and that it is for this robot | `Plan`, `components.build` | when the plan is loaded |
| The matrix `C` that a network was trained for | `C` of the perception | before the first step, against the planner's |
| Shape and dtype of what passes between components | `STATES`, `INPUTS`, `IMAGE`, `SCAN` in `interfaces.py` | in the rollouts, at the component that takes it |

A model declares its coordinates, and a component that finds entries by their place declares which ones:

```
# dyn/unicycle.py
states = coordinates("parking lot", x="m", y="m", heading="rad") + coordinates("body", speed="m/s")
inputs = coordinates("body", yaw_rate="rad/s", acceleration="m/s^2")

# control/robust_cbf.py: None means one and the same frame, whichever it is
needs = RobotNeeds(coordinates(None, x="m", y="m"), coordinates(None, vx="m/s", vy="m/s"))
```

So this baseline cannot drive the 4D car, whose two inputs are not velocities, although the shapes agree. Nor could it drive a robot that takes its velocities in its own frame, since it compares them with the distance to the walls.

What a declaration cannot tell: whether it is true. `tests/test_contracts.py` compares the declared velocities with the dynamics of each model; the other units and frames rest on whoever writes the model. A value out of its range is not noticed either, nor a camera placed differently than when the network was trained.

The alternatives, and why we did not take them:

| Choice here | Alternative | For the alternative | Against it, here |
| --- | --- | --- | --- |
| `Protocol` | abstract base class | a missing method fails when the object is made | a policy from another library would have to inherit from us. `implements` in `contracts.py` checks the methods without that |
| Dataclass with its own checks | Pydantic | types and ranges are checked from the annotations, with good messages | one more dependency, and by default it converts types silently |
| One YAML file for each experiment | Hydra | combines files, and overrides anything from the command line | the final value is harder to trace; we have one level of files and our own sweep |
| `Array.check` where two components meet | jaxtyping with beartype | every annotated function is checked, and the shape is part of the signature | two dependencies, and CasADi's symbols go through the same functions as arrays |
| Declared units and frames, compared once | `pint`, or a type for each frame | every operation is checked, also inside a controller | arrays are wrapped in the inner loop, and CasADi, Numba and PyTorch take only plain ones |
| Declared by hand, checked before planning | one trial step before planning | nothing to declare, and it finds any error of shape | needs a plan, a window for the camera and the networks; and it does not find wrong units or frames |

The cost is that a new robot has to declare its states and inputs, and that names are shared words: a controller that asks for `heading` does not find it in a model that calls it `theta`.

### Why dictionaries and not a registry

The alternative is a registry: each component registers itself with a decorator, such as `@register_controller("sls")`, and installed packages add theirs through entry points. We tried it and went back to one dictionary for each kind.

| | Dictionary in `components.py` | Registry with decorators and entry points |
| --- | --- | --- |
| Finding what exists | all names in one place, with what each needs and gives | spread over the modules that register |
| Following a name to its code | go to definition, type checker | search for the name as a string |
| What has to be imported | only `components.py` | every module that registers, or its names are missing without an error |
| Machinery | none, plain Python | decorators, loading of entry points, handling of broken packages, tests of all this |
| Adding a component here | the class and one entry in a second file | the class and one decorator, in the same file |
| Adding one from outside | a script with one more entry, as above | an installed package is found without a script |
| Two branches that add one each | may conflict in one file, easy to solve | no conflict |
| A name used twice | an error of the linter inside the dictionary; a script silently replaces the entry | an error, if the registry checks it |

A registry pays off when many people outside the repository publish components and nobody can edit a central file. Here there are fewer than twenty, all in one repository, and a reader who wants to compare controllers is better served by one list. If that changes, the entries stay the same: only the way they get into the dictionary would be different.

A controller follows the `Policy` protocol: `reset(env_ids)` restarts some environments of the batch, `act(observations)` returns the inputs of all of them, `[num_envs, nu]`. It does not inherit from anything, so a PPO, diffusion or imitation policy from another library fits as it is; if it sets `device`, it gets torch tensors on that device. Its `information` declares what it `observes` at each step (`measurement`, `state` or `image`) and what it `knows` beforehand (`plan`, `model`, ...). The evaluator gives it only that, writes it in the run record, and `sweep.csv` has a column for each; a sweep warns when its policies are not given the same. The same interface does not make a comparison fair: a policy that observes the true state is not comparable with one that measures through the camera. The noise bounds were fitted on the images of one simulator through one network, and only hold for that pair.

`SLSPolicy` computes all environments of a batch at once, and `TorchSLSPolicy` (`--controller sls-torch`) does the same with PyTorch, on a GPU if there is one. `expe/numerics/batched_control.py` compares them; here is the time of one step of the quadrotor's controller, all environments together, on an M1:

| Environments | 1 | 10 | 100 | 1,000 | 10,000 | 100,000 |
| --- | --- | --- | --- | --- | --- | --- |
| NumPy, float64 | 0.01 ms | 0.01 ms | 0.02 ms | 0.12 ms | 1.6 ms | 20 ms |
| PyTorch, CPU, float64 | 0.04 ms | 0.04 ms | 0.05 ms | 0.13 ms | 1.9 ms | 15 ms |
| PyTorch, Apple GPU, float32 | 0.85 ms | 0.89 ms | 0.88 ms | 0.92 ms | 1.2 ms | 5.4 ms |

So the GPU only pays off from about 10,000 environments, or if the measurements are already on it. The rollouts of this repository do not need it: without images, the robot and the measurement equation take nearly all of the time, on the CPU, and with images DINOv2 and the rendering do.

The simulator and the perception also take all environments at once, one row each. CasADi compiles the equations of the model for that (`Model.batched_step`, `Model.batched_measurement`), so a new model has nothing to add. One step of 500 quadrotors without images takes 18 ms on an M1, against 620 ms one after the other. Images are still rendered one by one, and DINOv2 takes `DinoPerception.batch_size` of them at a time, 1 by default.

`requirements.lock` has the version of every package, for Linux and macOS, and GitHub tests every pull request with them, on Linux. Two more workflows run only when started by hand, on the Actions page: the tests on macOS, and with the latest versions of the packages on Python 3.11. To update a package, or after a change of the dependencies in `pyproject.toml`, run this (`pip install uv`) and then the tests; `environment-macos.yml` must have the same versions:

```
uv pip compile pyproject.toml --all-extras --universal --python-version 3.10 --custom-compile-command "see docs/code.md" -o requirements.lock --upgrade-package casadi
```

Import from `vision_sls` (`from vision_sls.solver.SCP_OF_SLS import ...`); the old top-level paths (`from solver...`) are gone. If you installed an earlier version, run `pip uninstall safe-perception-sls` first.

The rollouts can use other components and another robot than the planner's model:
   - `--simulator model --perception model` simulates with the model's measurement equation, without images: fast, and no window
   - `--controller open-loop` applies the nominal inputs only, `sls-torch` runs our controller in PyTorch, `cbf` is the learned CBF baseline (parking lot with images only), `robust-cbf` and `vanilla-cbf` the baseline on the F1/10 car (with `--perception lidar-state`)
   - `--disturbance uniform` draws other disturbances: `light-dark`, `worst-cases-first`, `uniform` or `one-state-down`
   - `--video` renders the first rollout through the scene's camera when the simulator doesn't
   - `--true "E*=2"` multiplies a coefficient of the simulated robot, `--true dt=0.2` replaces one; the planner keeps its own. The coefficients are the model's attributes, such as `E` (process noise) of the parking lot, `kT` or `dvx` of the quadrotor, `noise` of light-dark

Such rollouts have the components in their file name, so they don't replace those of the paper.

A sweep runs a grid of such settings and gathers the success and violation rates in `sweep.csv`; each plan is solved once and reused by later sweeps in the same folder:

```
python -m vision_sls.experiments.sweep parking-lot --simulator model --perception model \
    --vary "true.E*=1,2,4" --vary variant=ours,nonrobust --output sweeps/parking --jobs 4
```

A sweep varies any of these, and `set.<option>` or `true.<coefficient>`, over a grid: `--vary "true.E*=1,2,4" --vary variant=ours,nonrobust`.

