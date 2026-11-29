"""Screen an exported embodiment pool against a TidyBot dynamic3d task.

For every robot in the pool this resets the task and reports two things a robot
needs before any policy can solve the task with it:

* **start contacts**: whether the arm starts in penetration with itself, the base
  or the scene;
* **reach**: whether inverse kinematics finds a top-down grasp pose a few
  centimetres above each movable object, with the base free to move. The solve uses
  only the kinematic descriptor in the observation, the same information a
  generated program has.

Usage::

    python scripts/check_embodiment_pool.py assets/embodiments/xemb_gen3/train

It prints one line per robot and a summary; ``--json`` also writes the records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from robocode.environments.embodiment_randomized import TRAIN_SPLIT
from robocode.environments.embodiment_randomized_tidybot3d_env import (
    DESCRIPTOR_FEATURES,
    NUM_ARM_JOINTS,
    EmbodimentRandomizedTidyBot3DEnv,
)

DEFAULT_ENV_ID = (
    "kinder/Rearrange3D-o2-put_the_boxed_drink_and_the_can_next_to_the_bowl-v0"
)
_HOVER_M = 0.05
_POSITION_TOLERANCE_M = 0.01
_AXIS_TOLERANCE = 0.05


def _pose(position: NDArray[Any], quat_wxyz: NDArray[Any]) -> NDArray[Any]:
    transform = np.eye(4)
    w, x, y, z = quat_wxyz
    transform[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    transform[:3, 3] = position
    return transform


def _rotation(axis: NDArray[Any], angle: float) -> NDArray[Any]:
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(np.asarray(axis) * angle).as_matrix()
    return transform


def tool_pose(
    descriptor: NDArray[Any], base: NDArray[Any], arm: NDArray[Any]
) -> NDArray[Any]:
    """World pose of the tool frame, from the descriptor as the env documents it."""
    transform = _rotation(np.array([0.0, 0.0, 1.0]), base[2])
    transform[:3, 3] = [base[0], base[1], 0.0]
    for i in range(NUM_ARM_JOINTS):
        joint = descriptor[12 * i : 12 * (i + 1)]
        transform = (
            transform @ _pose(joint[:3], joint[3:7]) @ _rotation(joint[7:10], arm[i])
        )
    tool = descriptor[12 * NUM_ARM_JOINTS :]
    return transform @ _pose(tool[:3], tool[3:7])


def can_reach_from_above(
    descriptor: NDArray[Any],
    target: NDArray[Any],
    start_arm: NDArray[Any],
    rng: np.random.Generator,
    restarts: int = 6,
) -> bool:
    """Whether some base pose and arm configuration puts the tool at *target*, pointing
    straight down."""
    lower = np.full(3 + NUM_ARM_JOINTS, -np.inf)
    upper = np.full(3 + NUM_ARM_JOINTS, np.inf)
    for i in range(NUM_ARM_JOINTS):
        low, high = descriptor[12 * i + 10 : 12 * i + 12]
        if low != high:
            lower[3 + i], upper[3 + i] = low, high

    def residual(x: NDArray[Any]) -> NDArray[Any]:
        pose = tool_pose(descriptor, x[:3], x[3:])
        return np.concatenate(
            [pose[:3, 3] - target, 0.2 * (pose[:3, 2] - [0.0, 0.0, -1.0])]
        )

    for attempt in range(restarts):
        arm = start_arm if attempt == 0 else start_arm + rng.normal(0, 0.8, 7)
        angle = rng.uniform(-np.pi, np.pi)
        base = [
            target[0] - 0.6 * np.cos(angle),
            target[1] - 0.6 * np.sin(angle),
            angle,
        ]
        x0 = np.clip(np.concatenate([base, arm]), lower + 1e-3, upper - 1e-3)
        solution = least_squares(residual, x0, bounds=(lower, upper), max_nfev=200)
        pose = tool_pose(descriptor, solution.x[:3], solution.x[3:])
        if (
            np.linalg.norm(pose[:3, 3] - target) < _POSITION_TOLERANCE_M
            and np.linalg.norm(pose[:3, 2] - [0.0, 0.0, -1.0]) < _AXIS_TOLERANCE
        ):
            return True
    return False


def _start_contacts(env: EmbodimentRandomizedTidyBot3DEnv) -> list[str]:
    """Pairs of bodies the arm penetrates right after reset."""
    # pylint: disable=protected-access
    robot_env = env._robot_env
    assert robot_env.sim is not None
    model = robot_env.sim.model.mj_model
    data = robot_env.sim.data.mj_data
    arm_prefix = f"{robot_env.name}_arm/"
    pairs = set()
    for contact in data.contact[: data.ncon]:
        bodies = [
            model.body(model.geom_bodyid[geom]).name
            for geom in (contact.geom1, contact.geom2)
        ]
        gripper_internal = all(f"{arm_prefix}gripper/" in body for body in bodies)
        if (
            contact.dist < -1e-3
            and any(body.startswith(arm_prefix) for body in bodies)
            and not gripper_internal
        ):
            pairs.add(" ~ ".join(sorted(bodies)))
    return sorted(pairs)


def check_pool(pool_dir: str, env_id: str, seeds: int) -> list[dict[str, Any]]:
    """Screen every robot of the pool; one record per robot."""
    env = EmbodimentRandomizedTidyBot3DEnv(env_id, pool_dir)
    # pylint: disable=protected-access
    size = len(DESCRIPTOR_FEATURES)
    rng = np.random.default_rng(0)
    records = []
    for index in range(env.num_embodiments(TRAIN_SPLIT)):
        contacts: set[str] = set()
        reached = 0
        targets = 0
        for seed in range(seeds):
            obs, _ = env.reset(seed=seed, options={"embodiment": index})
            contacts.update(_start_contacts(env))
            descriptor = obs[-size:].astype(np.float64)
            arm = np.array(env._robot_env.qpos["arm"], dtype=np.float64)
            for movable in env._oc_env._objects:
                position = np.array(movable.get_pose()[0], dtype=np.float64)
                target = position + [0.0, 0.0, _HOVER_M]
                targets += 1
                reached += can_reach_from_above(descriptor, target, arm, rng)
        record = {
            "embodiment": index,
            "slot": env._pools[TRAIN_SPLIT][index].slot,
            "start_contacts": sorted(contacts),
            "reach_fraction": reached / targets,
        }
        records.append(record)
        print(
            f"embodiment {index:3d} (slot {record['slot']:4d}): "
            f"reach {reached}/{targets}, start contacts {record['start_contacts']}",
            flush=True,
        )
    env.close()
    return records


def main() -> None:
    """Screen a pool and print a summary."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("pool_dir")
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--json", default=None, help="Write the records here")
    args = parser.parse_args()
    records = check_pool(args.pool_dir, args.env_id, args.seeds)
    clean = sum(not r["start_contacts"] for r in records)
    full_reach = sum(r["reach_fraction"] == 1.0 for r in records)
    print(
        f"{len(records)} robots: {clean} start without arm contacts, "
        f"{full_reach} reach every object from above"
    )
    if args.json:
        Path(args.json).write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
