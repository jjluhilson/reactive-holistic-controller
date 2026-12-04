# Holistic Reactive Mobile Manipulation on a Non-Holonomic Base

Controller, simulation, and experiment code for my MEng thesis at Imperial College London (2025), supervised by Prof. Yiannis Demiris.

A reactive, holistic controller for an 8-DoF mobile manipulator: a UR10e arm on a non-holonomic, differential-drive wheelchair base. At each 40 Hz time step it solves a quadratic program (QP) over all joint velocities (base and arm) with corresponding slack variables, tracking the desired end-effector velocity while maximising arm manipulability, minimising the angular deviation between the base and end-effector, and respecting joint limits. The slack variables allow controlled deviation from the ideal end-effector path, so the optimiser can trade task accuracy against other objectives.

**Thesis:** [`thesis.pdf`](./thesis/thesis.pdf)

<p align="center">
  <img src="./random-reaching.gif" alt="Holistic controller reaching targets in simulation" width="300">
  <br>
  <em>Random reaching in simulation (sped up).<br><a href="#demo-videos">Videos of the physical robot</a> are also available.</em>
</p>

## Highlights

The controller extends the reactive approach of Haviland, Sünderhauf and Corke (2022) with two additions:

- **Soft end-effector pose constraints:** inequality constraints in the QP that keep the arm out of awkward, cramped, or self-colliding configurations.
- **Dynamic grasp-pose generation:** generates the target end-effector orientation and updates it at every control step as the robot moves.

Results from the thesis:

| Experiment | Result |
| --- | --- |
| 1000 randomised reaching targets (simulation) | **1000 / 1000** reached, against 699 and 912 for two decoupled (base-then-arm) baselines |
| Ablation | Removing both additions (which recovers the original formulation) drops success to 889 / 1000 |
| [Pick-and-place (physical robot)](#demo-videos) | **33% faster** than the decoupled baseline, with tracking of a moving target |

The thesis also covers the real-world problems that simulation did not capture (static friction on the base, castor-wheel disturbances, and overshoot) and how the controller was adapted to them.

## Relationship to the full system

This repository is the core of the thesis: the controller, its simulation, and the experiments used to evaluate it. The thesis also covers the physical system built around the controller (hardware set-up, drivers, and localisation), which lives in the Personal Robotics Laboratory's [`amiga_main`](https://github.com/ImperialCollegeLondon/amiga_main/tree/holistic_control) repository. That repository includes this one as a git submodule.

| This repository | `amiga_main` (physical system integration) |
| --- | --- |
| Controller formulation and implementation | ROS package for the arm driver |
| Simulation of the robot in the Swift simulator | ROS package for the wheelchair base interface |
| Experiment scripts and logs used in the thesis | Docker environments and Makefile for each of the robot's computers |
| Gripper control (`robotiq/`) and ZED 3D object localisation (`zed/`) packages | SLAM and AMCL localisation |
| `amiga_description/`: a copy of the robot description, modified for the Robotics Toolbox URDF reader | The original robot description |

On the physical robot, the experiment scripts subscribe to ROS topics (for example `/tf` and the object-position topic from the stereo camera) and publish velocity commands to the arm and base. Simulation runs standalone and needs none of this, so this repository can be read and run on its own.

## Repository contents

```
.
├── thesis/
│   ├── thesis.pdf           # Full thesis
│   └── graphs/              # Behaviour tree graphs for each experiment
├── controller.py            # Controller class: QP formulation and step_robot()
├── amiga.py                 # Robot model (AMIGA class) built from the URDF
├── amiga_description/       # Robot description, modified to be readable by the Robotics Toolbox
├── experiment_scripts/      # Validation, random reaching, and pick-and-place experiments
├── logs/                    # Experiment output data
├── robotiq/                 # Control package for the three-fingered gripper
├── zed/                     # 3D object localisation with the ZED camera
├── docker/Dockerfile        # Minimal image to run the simulation scripts
├── Makefile                 # Commands to build and start the Docker container
├── random-reaching.gif      # Simulation clip shown at the top of this README
└── testing/                 # Scripts written during development; not part of the thesis results
```

### Controller

The `Controller` class implements two modes:

- **Holistic:** the intended mode, which jointly optimises base and arm motion by solving one QP per step.
- **Decoupled:** generates base and arm commands independently (`step_robot_no_arm()` and `step_robot_no_base()`), used as the baseline in the experiments. The logic for switching between base and arm motion lives in the experiment scripts.

The main control step is `step_robot()`, which regenerates the grasp pose, builds and solves the QP, and returns the velocities. The default time step is 0.025 s. The controller checks for self-collision and for solver failure, and reports both through its `failed` flag.

The full controller developed for the thesis is the default. The reduced controller used for the ablation study can be replicated by passing `pose_constraints=False` and/or `dynamic_grasp=False` to `Controller(...)`. Disabling pose constraints removes the added end-effector orientation inequalities. With dynamic grasp generation disabled, make sure to call `generate_grasp_pose()` once after assigning each new target; the controller then retains that orientation throughout the robot's motion. The random-reaching script handles this automatically.

### Robot model

The `AMIGA` class extends the `Robot` class from the Python Robotics Toolbox. It provides the live robot description the QP needs: joint states, joint limits, and the end-effector transform.

### Object localisation

`zed/` contains the project's localisation scripts for the ZED stereoscopic camera. The final approach, implemented in [`aruco_detect.py`](./zed/aruco_detect.py), uses a single lens to estimate 3D ArUco marker positions and publishes them over ROS for the pick-and-place experiments.

Earlier experiments used YOLO with stereo depth for 3D object localisation, but this became unreliable when objects were too close to the camera, as discussed in the thesis. This led to the single-lens ArUco approach. The earlier detection experiments, camera checks, and example captures are described in [`zed/README.md`](./zed/README.md).

## Experiments

The three experiments adapt the protocol of Haviland et al. (2022). Random reaching uses a 2 m sampling radius; the paper used 4 m, as discussed in the thesis. The smaller radius makes consecutive targets more likely to be close together, encouraging awkward arm configurations and finer transitions while still requiring coordinated base and arm motion. The scripts are in `experiment_scripts/`, with the task logic in each implemented as a behaviour tree; the tree for each experiment is drawn as a graph in `thesis/graphs/`. Output data from the thesis runs is in `logs/`.

| Experiment | Description | Script | Reproducible |
| --- | --- | --- | --- |
| 1. Controller validation | Reach targets placed 4 m in front, to the right, and behind the robot, then track one moving target | `controller_validation.py` | Simulation |
| 2. Random reaching | Reach 1000 random, reachable targets in sequence; includes the ablation study | `random_reaching.py` | Simulation |
| 3. Pick and place | Search for and pick up a physical object, then place it at a target location | `pick_and_place_physical.py` | Physical robot only |

Experiments 1 and 2 can be run in simulation by following [Running the simulation code](#running-the-simulation-code). Random reaching produces the main simulation result in the thesis: 1000/1000 targets reached, compared against the decoupled baselines and the ablation variants.

Experiments 2 and 3 also have a `_decoupled.py` variant (for example `random_reaching_decoupled.py`) that runs the same task with the decoupled controller, which moves the base and arm one after the other. The thesis compared two switching strategies between base and arm motion for this baseline, and the scripts keep the better-performing one.

### Moving target behaviour

The moving-target run in the validation experiment (option 4) demonstrates reactive tracking rather than convergence. The controller commands an end-effector velocity that decreases as the arm approaches its target, so a target moving continuously is followed closely but never reached. Stop the script manually once you have seen the behaviour; if left running, the trial can eventually time out and be marked as failed.

### Demo videos

Videos from the physical robot are available [on Dropbox](https://www.dropbox.com/scl/fo/a5mugk47uzyypfk4an111/ALl36HCSw3vj2JzoeZ-R8CU?rlkey=8exa6bylc0jpkjywxj07f6jad&st=a548zi0k&dl=0).

| Video | Shows |
| --- | --- |
| `holistic-pnp.mp4` | Pick-and-place with the full controller |
| `decoupled-pnp.mp4` | The same task with the decoupled baseline |
| `reactive-between-chairs.mp4` | Reactivity: the controller adapts when the target object is moved partway through the task |
| `reactive-placed.mp4` | Reactivity: the controller follows the object as it is moved through the workspace |

## Running the simulation code

A minimal Docker environment is provided to reproduce experiments 1 and 2 in simulation. The Dockerfile installs the dependencies (the Robotics Toolbox with Swift, `qpsolvers`, NumPy, and PyBullet). From the repository root, build and start the container:

```bash
make build-amiga-laptop
make start-amiga-laptop
docker exec -it amiga_laptop bash
```

Then, inside the container, run an experiment script, for example random reaching:

```bash
cd src/
python3 reactive-holistic-controller/experiment_scripts/random_reaching.py
```

For the random-reaching ablations, append the relevant arguments to this command:

| Arguments | Controller configuration |
| --- | --- |
| None | Full controller (default) |
| `--no-pose-constraints` | No pose constraints |
| `--static-grasp` | Grasp pose generated once per target |
| `--no-pose-constraints --static-grasp` | Both ablations |

The Swift simulator starts and waits for a connection. Open `localhost:52000/?53000` in a web browser and the simulation will load and play. The validation script and the `_decoupled.py` variants run the same way.

**Note:** If this is not viewable, please ensure that "Enable host networking" is selected in your Docker setup.

## Reference

The controller builds on:

> J. Haviland, N. Sünderhauf and P. Corke, "A Holistic Approach to Reactive Mobile Manipulation," *IEEE Robotics and Automation Letters*, 2022. https://arxiv.org/abs/2109.04749

## Author

JJ (Jacob) Lu-Hilson, MEng Electronic and Information Engineering, Imperial College London.

## Licence

My original code in this repository is shared for reference and portfolio purposes only. It is not released under an open-source licence, and all rights are reserved. Please contact me if you would like to reuse it.

Bundled third-party code and assets retain their respective licences and copyright notices; see the notices in the relevant packages and source files.
