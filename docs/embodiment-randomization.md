# Embodiment randomization

Every paper environment has one fixed robot. With embodiment randomization the robot
itself is redrawn on each reset, so the coding agent has to write one program that
works across robots, and the program is scored on robots it never saw.

The robots come from the xemb-vla repository, which draws
embodiments from a distribution fitted on real arms. RoboCode only loads exported
robots; xemb-vla is needed to export a pool, not to run an experiment.

Supported today: the KinDER TidyBot Dynamic3D tasks, through
`EmbodimentRandomizedTidyBot3DEnv`, with one config,
[rearrange3d_xemb](../experiments/conf/environment/rearrange3d_xemb.yaml).

## What varies

Pools are drawn from xemb-vla's `20261105_pop50_next_gen3_vb` population on its L5
mobile mount: the Kinova Gen3 kinematic design (seven revolute joints, same joint
order) on a TidyBot++-style holonomic base. Within that design, each robot draws

- link lengths and offsets, shoulder height and the arm's position on the base;
- joint limits, joint zero positions and rotation directions;
- link masses, joint friction, damping and armature;
- servo stiffness and damping, torque and speed limits;
- the gripper: one of xemb-vla's library grippers (Robotiq 2F-85 linkage, sliding
  finger pairs, single moving jaw), with its own size, finger length and grip force;
- the base's footprint, height and mass.

The task (scene, objects, goal, reward, 10 Hz control) is unchanged.

## Exporting pools

A robot is identified by `(population, root seed, slot)`. The train and test pools
use different root seeds, so they share no robot. Run the exporter with the
**xemb-vla** interpreter:

```bash
XEMB=/path/to/xemb-vla
$XEMB/.venv/bin/python scripts/export_xemb_embodiments.py --xemb-root $XEMB \
  --out assets/embodiments/xemb_gen3/train --root-seed 2026112501 --count 100
$XEMB/.venv/bin/python scripts/export_xemb_embodiments.py --xemb-root $XEMB \
  --out assets/embodiments/xemb_gen3/test --root-seed 2026112502 --count 25
```

Slots are tried in order and the first `--count` robots the generator accepts are
kept; roughly a third of slots are rejected by xemb-vla's own validity checks. A
build takes about a minute of several cores and a few GB of memory, so the default
is 6 worker processes. A pool is self-contained (about 6 MB per robot) and
`assets/embodiments/` is gitignored. `manifest.json` lists the kept robots and the
rejected slots with the generator's reason.

Screen a pool against the task before spending agent budget on it:

```bash
python scripts/check_embodiment_pool.py assets/embodiments/xemb_gen3/train
```

It reports, per robot, whether the arm starts in penetration and whether inverse
kinematics on the observation's descriptor reaches a top-down pose above each
object. The reach check ignores collisions and is a rough screen, not a guarantee.

## Environment interface

- **Reset.** `reset(seed=s)` picks the robot as a function of `s` within the active
  split, so a seed always replays the same robot and scene.
  `reset(options={"embodiment": k})` pins robot `k` of the active split.
  `info["embodiment"]` and `info["embodiment_split"]` are reported on reset and step.
- **Observation.** The task's usual vector followed by a 1640-number descriptor of
  the current robot, constant within an episode:
  - *kinematics*: for each arm joint the pose of its link frame in the previous
    one, its rotation axis and its limits; the pose of the tool frame. The task
    observation has joint angles but no end-effector pose, so without this a
    program could not tell where the gripper is once links change.
  - *gripper*: open width and type (linkage, sliding pair, single jaw).
  - *servos*: stiffness, damping, torque limit and joint friction of each arm
    servo.
  - *shape*: each arm link, the gripper's hand and its open fingers as the 48
    vertices of a convex hull in their own frame; the mobile base as up to four
    boxes; and a flag per pair of shapes saying whether the simulator collides
    them. Self-collision is common with these arms (almost half of uniformly
    random configurations), and a program cannot predict it from kinematics
    alone. The hulls keep 48 of each shape's corners, so they sit inside the
    true shape by typically 3 mm and at most about 7 mm, and they fill in the
    concave parts of a link that is not convex. An exact intersection test on
    them agrees with the simulator on 97% of random configurations on both
    pools and misses under 1% of real collisions. An earlier version described
    each shape with six fitted spheres; that agreed on 82%, and programs written
    against it stalled against the arm's own links. It remains selectable with
    `environment.shape_model=spheres`, which gives a 406-number descriptor.

  The env description given to the agent documents the layout, the exact forward
  kinematics formula and the servo law. Tests check the formula, the servo
  entries and the collision prediction against the simulator.
- **Action.** The stock 11-D layout: base, seven arm joints and gripper, with base
  and arm entries as offsets from the measured position. Each exported robot's own
  per-joint position servos track the targets, so tracking quality differs by robot.

- **Start pose.** Each robot starts in its own home pose from xemb-vla. Where that
  pose would overlap the scene (some homes hold the hand out over the counter), the
  arm is swung about its first joint to the first collision-free direction.

Two things differ from the robots as xemb-vla drew them, both so that the stock
offset-action interface stays usable on every robot. Every arm body is gravity
compensated (xemb-vla compensates about two thirds of its draws; the stock TidyBot
controller always does), and contacts use the stock TidyBot solver options.

## Held-out evaluation

`EmbodimentRandomizedEnv` ([contract](../src/robocode/environments/embodiment_randomized.py))
has a `train` and a `test` split. Synthesis runs on `train`. After `approach.train()`
the runner calls `env.set_embodiment_split("test")` on the host and evaluates there.
The split is not a reset option and the environment server exposes no such command,
so the agent cannot reach the test robots, and the test pool directory is never
mounted in the sandbox.

`results.json` gains:

| Field | Meaning |
| --- | --- |
| `solve_rate` | headline, on the held-out robots |
| `eval_embodiment_split` | the split the headline ran on (`test` when a test pool is configured) |
| `by_embodiment` | episodes, solves and solve rate per held-out robot |
| `seen_embodiment_solve_rate` | solve rate on the training robots, on a separate seed stream; present when `num_seen_embodiment_eval_tasks` > 0 |
| `seen_embodiment_eval` | the full record of that pass |

Per-instance approaches are rejected for these environments: they synthesize against
the very instance they are scored on, which here would be a held-out robot.

## Running

```bash
python experiments/run_experiment.py \
  approach=agentic approach/backend=claude_opus55 \
  environment=rearrange3d_xemb primitive_level=none \
  approach.container_backend=docker \
  approach.blackbox=true approach.blackbox_strict=true \
  approach.max_budget_usd=20.0 \
  replicate_seed=42 eval_seed="$EVAL_SEED" \
  num_eval_tasks=100 num_seen_embodiment_eval_tasks=100 eval_timeout=60 \
  hydra.run.dir=outputs/rearrange3d-xemb-opus55-r42
```

## Limitations

- Only the Gen3 kinematic design is supported: the TidyBot tasks fix seven arm
  joints in the action and observation.
- Arm velocity targets (the 18-D action used by tossing) are not supported.
- The action caps each arm target at 0.1 rad from the measured position, so a
  servo can apply at most a tenth of its stiffness in torque. On a few drawn
  robots that is less than a joint's friction and the joint cannot move at all
  (2 of the 25 test robots, none of the 100 training robots).
- KinDER's state vector leaves out the gripper linkage's internal joints, so a
  `set_state` restore reproduces positions but not the finger velocity of the next
  step.
