"""Tests for embodiment_randomized_tidybot3d_env.py."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
from kinder.envs.dynamic3d import mujoco_utils
from numpy.typing import NDArray
from scipy.optimize import linprog

from robocode.environments.embodiment_randomized import TEST_SPLIT, TRAIN_SPLIT
from robocode.environments.embodiment_randomized_tidybot3d_env import (
    BASE_BOXES,
    DESCRIPTOR_FEATURES,
    NUM_ARM_JOINTS,
    SPHERES,
    VERTICES_PER_SHAPE,
    EmbodimentRandomizedTidyBot3DEnv,
    compute_descriptor,
    descriptor_features,
    load_embodiment_pool,
)

ENV_ID = "kinder/Rearrange3D-o2-put_the_boxed_drink_and_the_can_next_to_the_bowl-v0"
_MODELS_DIR = Path(mujoco_utils.__file__).parent / "models"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPORTED_TRAIN_POOL = _REPO_ROOT / "assets" / "embodiments" / "xemb_gen3" / "train"
_HOME = np.deg2rad([0, -20, 180, -146, 0, -50, 90])


def _write_stock_variant(robot_dir: Path, link_scale: float) -> None:
    """Write KinDER's stock TidyBot in the exported-robot layout.

    The arm's links are stretched by *link_scale*, so a pool of these has robots that
    differ in kinematics without needing an xemb-vla export.
    """
    root = ET.parse(_MODELS_DIR / "stanford_tidybot" / "tidybot.xml").getroot()
    for asset in root.iter("mesh"):
        if asset.get("file") is not None:
            asset.set("file", str(_MODELS_DIR / "assets" / str(asset.get("file"))))
    worldbody = root.find("worldbody")
    assert worldbody is not None
    arm = worldbody.find(".//body[@name='gen3/base_link']")
    assert arm is not None
    renamed: dict[str, str] = {}
    for element in arm.iter():
        name = element.get("name")
        if name is not None:
            renamed[name] = f"arm/{name}"
            element.set("name", f"arm/{name}")
        if element.tag == "body" and element.find("joint") is not None:
            pos = np.array(str(element.get("pos")).split(), dtype=float)
            element.set("pos", " ".join(str(v) for v in pos * link_scale))
    for section in ("contact", "tendon", "equality", "actuator"):
        for parent in root.findall(section):
            for element in parent.iter():
                for key, value in element.attrib.items():
                    if key != "name" and value in renamed:
                        element.set(key, renamed[value])
    for camera in worldbody.iter("camera"):
        if camera.get("name") == "base":
            camera.set("name", "base_camera")
        elif camera.get("name") == "arm/wrist":
            camera.set("name", "arm/gripper/wrist_camera")
    actuators = root.find("actuator")
    assert actuators is not None
    for actuator in list(actuators):
        name = str(actuator.get("name"))
        if actuator.tag == "motor":
            # Exported robots drive each arm joint with a position servo.
            actuators.remove(actuator)
            ET.SubElement(
                actuators,
                "position",
                {
                    "name": f"arm/{name}",
                    "joint": f"arm/{name}",
                    "kp": "2000",
                    "kv": "200",
                },
            )
        elif name == "fingers_actuator":
            actuator.set("name", "arm/fingers_actuator")
    # The gripper actuator must stay the last one, after the arm servos.
    gripper = actuators.find("general")
    assert gripper is not None
    actuators.remove(gripper)
    actuators.append(gripper)

    robot_dir.mkdir(parents=True)
    ET.ElementTree(root).write(robot_dir / "model.xml", encoding="unicode")
    joints = [f"joint_{i}" for i in range(1, 8)]
    params = {
        "runtime_interface": {
            "arm_joints": joints,
            "gripper_joints": ["right_driver_joint", "left_driver_joint"],
            "gripper_actuator": "fingers_actuator",
            "tcp_site": "pinch_site",
        },
        "home_qpos_by_joint": dict(zip(joints, _HOME.tolist())),
        "oer_gripper": {"aperture_range": {"open_m": 0.085}},
    }
    (robot_dir / "params.json").write_text(json.dumps(params), encoding="utf-8")


def _write_pool(pool_dir: Path, link_scales: list[float]) -> str:
    entries = []
    for slot, scale in enumerate(link_scales):
        _write_stock_variant(pool_dir / "robots" / f"{slot:06d}", scale)
        entries.append(
            {
                "slot": slot,
                "dir": f"robots/{slot:06d}",
                "gripper_mechanism": "robotiq_2f85",
            }
        )
    manifest = {"schema": "robocode_xemb_embodiment_pool_v1", "embodiments": entries}
    (pool_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return str(pool_dir)


@pytest.fixture(name="pools", scope="module")
def _pools(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    root = tmp_path_factory.mktemp("embodiments")
    return (
        _write_pool(root / "train", [0.8, 1.0, 1.25]),
        _write_pool(root / "test", [0.9, 1.1]),
    )


def _quat_to_matrix(quat: NDArray[Any]) -> NDArray[Any]:
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _pose(pos: NDArray[Any], quat: NDArray[Any]) -> NDArray[Any]:
    transform = np.eye(4)
    transform[:3, :3] = _quat_to_matrix(quat)
    transform[:3, 3] = pos
    return transform


def _axis_rotation(axis: NDArray[Any], angle: float) -> NDArray[Any]:
    half = 0.5 * angle
    return _pose(np.zeros(3), np.array([np.cos(half), *(np.sin(half) * axis)]))


def _tool_pose_from_observation(obs: NDArray[Any], names: list[str]) -> NDArray[Any]:
    """The tool pose computed exactly as the env description documents it."""
    value = dict(zip(names, obs.astype(np.float64)))
    descriptor = obs[len(obs) - len(DESCRIPTOR_FEATURES) :].astype(np.float64)
    transform = _axis_rotation(np.array([0.0, 0.0, 1.0]), value["pos_base_rot"])
    transform[:3, 3] = [value["pos_base_x"], value["pos_base_y"], 0.0]
    for i in range(7):
        joint = descriptor[12 * i : 12 * (i + 1)]
        transform = (
            transform
            @ _pose(joint[:3], joint[3:7])
            @ _axis_rotation(joint[7:10], value[f"pos_arm_joint{i + 1}"])
        )
    return transform @ _pose(descriptor[84:87], descriptor[87:91])


def _robot_feature_names(env: EmbodimentRandomizedTidyBot3DEnv) -> list[str]:
    """Observation entry names, read from the env's own description tables."""
    names: list[str] = []
    observation_part = env.env_description_blackbox.split("## Action Space")[0]
    for line in observation_part.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3:
            continue
        if cells[0].isdigit():
            assert int(cells[0]) == len(names)
            names.append(cells[2])
        elif cells[0].replace("-", "").isdigit():
            # One row covers every hull vertex of a shape.
            first, last = (int(bound) for bound in cells[0].split("-"))
            assert first == len(names) and last - first + 1 == 3 * VERTICES_PER_SHAPE
            shape = cells[2].split("_vertex")[0]
            names.extend(
                f"{shape}_vertex{k}_{axis}"
                for k in range(1, VERTICES_PER_SHAPE + 1)
                for axis in "xyz"
            )
    assert len(names) == env.observation_space.shape[0]  # type: ignore[index]
    return names


def _assert_documented_kinematics_match(
    env: EmbodimentRandomizedTidyBot3DEnv, num_embodiments: int
) -> None:
    # pylint: disable=protected-access
    names = _robot_feature_names(env)
    rng = np.random.default_rng(0)
    for index in range(num_embodiments):
        obs, _ = env.reset(seed=index, options={"embodiment": index})
        for _ in range(8):
            action = rng.uniform(-0.1, 0.1, size=11).astype(np.float32)
            obs, _, _, _, _ = env.step(action)
        robot_env = env._robot_env
        assert robot_env.sim is not None and robot_env._embodiment is not None
        # Site poses lag the joint positions by one physics step until refreshed.
        robot_env.sim.forward()
        model = robot_env.sim.model.mj_model
        data = robot_env.sim.data.mj_data
        site = model.site(f"{robot_env.name}_{robot_env._embodiment.tcp_site}").id
        expected = _tool_pose_from_observation(obs, names)
        np.testing.assert_allclose(expected[:3, 3], data.site_xpos[site], atol=1e-4)
        np.testing.assert_allclose(
            expected[:3, :3], data.site_xmat[site].reshape(3, 3), atol=1e-4
        )


def test_reset_step_and_embodiment_selection(pools: tuple[str, str]) -> None:
    """Resets draw a robot from the seed, pin on request, and report it."""
    env = EmbodimentRandomizedTidyBot3DEnv(ENV_ID, pools[0])
    assert env.num_embodiments(TRAIN_SPLIT) == 3
    obs, info = env.reset(seed=7)
    assert env.observation_space.contains(obs)
    assert info["embodiment_split"] == TRAIN_SPLIT
    replayed_obs, replayed_info = env.reset(seed=7)
    assert replayed_info["embodiment"] == info["embodiment"]
    np.testing.assert_allclose(replayed_obs, obs, atol=1e-6)

    drawn = {env.reset(seed=seed)[1]["embodiment"] for seed in range(12)}
    assert drawn == {0, 1, 2}

    descriptors = []
    for index in range(3):
        obs, info = env.reset(seed=7, options={"embodiment": index})
        assert info["embodiment"] == index
        descriptors.append(obs[-len(DESCRIPTOR_FEATURES) :])
    assert not np.allclose(descriptors[0], descriptors[2])

    next_obs, _, _, truncated, step_info = env.step(env.action_space.sample())
    assert env.observation_space.contains(next_obs)
    assert not truncated
    assert step_info["embodiment"] == 2
    np.testing.assert_array_equal(next_obs[-len(DESCRIPTOR_FEATURES) :], descriptors[2])

    with pytest.raises(ValueError, match="embodiment must be in"):
        env.reset(seed=0, options={"embodiment": 3})
    env.close()


def test_documented_kinematics_match_simulator(pools: tuple[str, str]) -> None:
    """The descriptor and the documented formula reproduce the tool pose."""
    env = EmbodimentRandomizedTidyBot3DEnv(ENV_ID, pools[0])
    _assert_documented_kinematics_match(env, 3)
    env.close()


def _descriptor_frames(
    descriptor: NDArray[Any], arm: NDArray[Any]
) -> list[NDArray[Any]]:
    """World transforms of frames 0-7 for a robot whose base is at the origin,
    from the documented chain."""
    transforms = [np.eye(4)]
    for i in range(NUM_ARM_JOINTS):
        joint = descriptor[12 * i : 12 * (i + 1)]
        rotation = np.eye(4)
        half = arm[i] / 2
        rotation[:3, :3] = _quat_to_matrix(
            np.array([np.cos(half), *(np.sin(half) * joint[7:10])])
        )
        transforms.append(transforms[-1] @ _pose(joint[:3], joint[3:7]) @ rotation)
    return transforms


def _hulls_intersect(first: NDArray[Any], second: NDArray[Any]) -> bool:
    """Whether some point is a convex combination of both point sets."""
    count = len(first) + len(second)
    equalities = np.zeros((5, count))
    equalities[:3, : len(first)] = first.T
    equalities[:3, len(first) :] = -second.T
    equalities[3, : len(first)] = 1.0
    equalities[4, len(first) :] = 1.0
    result = linprog(
        np.zeros(count),
        A_eq=equalities,
        b_eq=[0.0, 0.0, 0.0, 1.0, 1.0],
        bounds=(0, None),
        method="highs",
    )
    return result.status == 0


def _predicts_self_collision(descriptor: NDArray[Any], arm: NDArray[Any]) -> bool:
    """Self-collision as a program would test it from the observation alone."""
    names = list(DESCRIPTOR_FEATURES)
    frames = _descriptor_frames(descriptor, arm)
    hulls = {}
    for shape in (*(f"link{i}" for i in range(8)), "hand", "fingers"):
        frame = frames[int(shape[4:]) if shape.startswith("link") else 7]
        start = names.index(f"{shape}_vertex1_x")
        local = descriptor[start : start + 3 * VERTICES_PER_SHAPE].reshape(-1, 3)
        hulls[shape] = local @ frame[:3, :3].T + frame[:3, 3]
    start = names.index("base_box1_cx")
    boxes = descriptor[start : start + 6 * BASE_BOXES].reshape(-1, 6)
    boxes = boxes[boxes[:, 3] > 0]
    corners = np.array(np.meshgrid(*[(-1.0, 1.0)] * 3)).reshape(3, -1).T
    for name in names:
        if not name.startswith("collide_") or descriptor[names.index(name)] == 0:
            continue
        first, second = name.split("_")[1:]
        if first == "base":
            if any(
                _hulls_intersect(box[:3] + corners * box[3:], hulls[second])
                for box in boxes
            ):
                return True
        elif _hulls_intersect(hulls[first], hulls[second]):
            return True
    return False


def _assert_shapes_and_servos_match(pool_dir: str, num_embodiments: int) -> None:
    """Self-collision predicted from the descriptor agrees with the simulator on
    most random arm configurations, the base boxes contain the base, and the
    servo entries are the model's servos."""
    # pylint: disable=no-member
    names = list(DESCRIPTOR_FEATURES)
    rng = np.random.default_rng(0)
    agreed = 0
    trials = 0
    for embodiment in load_embodiment_pool(pool_dir)[:num_embodiments]:
        descriptor = compute_descriptor(embodiment).astype(np.float64)
        model = mujoco.MjModel.from_xml_path(str(embodiment.robot_dir / "model.xml"))
        data = mujoco.MjData(model)
        base = model.body("base_link").id
        robot_bodies = {
            body
            for body in range(1, model.nbody)
            if body == base or str(model.body(body).name).startswith("arm/")
        }
        joints = [model.joint(name).id for name in embodiment.arm_joints]
        opened = mujoco.MjData(model)
        for _ in range(int(1.0 / model.opt.timestep)):
            mujoco.mj_step(model, opened)
        frame7 = int(model.jnt_bodyid[joints[-1]])
        for _ in range(40):
            arm = np.array(
                [
                    (
                        rng.uniform(*model.jnt_range[j])
                        if model.jnt_limited[j]
                        else rng.uniform(-np.pi, np.pi)
                    )
                    for j in joints
                ]
            )
            # The descriptor gives the fingers fully open, where they settle
            # with zero control.
            data.qpos[:] = opened.qpos
            for joint, angle in zip(joints, arm):
                data.qpos[model.jnt_qposadr[joint]] = angle
            mujoco.mj_forward(model, data)
            in_contact = False
            for contact in data.contact[: data.ncon]:
                bodies = [
                    int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)
                ]
                # The last link, the hand and the fingers never constrain the
                # arm, so the descriptor flags no pair among them.
                gripper_internal = all(
                    b == frame7 or "gripper/" in str(model.body(b).name) for b in bodies
                )
                if (
                    contact.dist < 0
                    and all(b in robot_bodies for b in bodies)
                    and not gripper_internal
                ):
                    in_contact = True
            agreed += in_contact == _predicts_self_collision(descriptor, arm)
            trials += 1

        start = names.index("base_box1_cx")
        boxes = descriptor[start : start + 6 * BASE_BOXES].reshape(-1, 6)
        data.qpos[:] = model.qpos0
        mujoco.mj_forward(model, data)
        for geom in range(model.ngeom):
            if model.geom_bodyid[geom] != base or not model.geom_contype[geom]:
                continue
            centre = data.geom_xpos[geom] - data.xpos[base]
            assert any(
                np.all(np.abs(centre - box[:3]) <= box[3:] + 1e-6) for box in boxes
            )
        for i, joint in enumerate(joints, start=1):
            actuator = model.actuator(f"arm/joint_{i}").id
            assert np.isclose(
                descriptor[names.index(f"joint{i}_stiffness")],
                model.actuator_gainprm[actuator, 0],
                rtol=1e-5,
            )
            assert np.isclose(
                descriptor[names.index(f"joint{i}_friction")],
                model.dof_frictionloss[model.jnt_dofadr[joint]],
                rtol=1e-5,
            )
    assert agreed / trials > 0.93, f"only {agreed} of {trials} configurations agree"


def test_link_shapes_and_servos_match_simulator(pools: tuple[str, str]) -> None:
    """Shapes predict self-collision and servo entries match, on the synthetic pool."""
    _assert_shapes_and_servos_match(pools[0], 3)


def test_sphere_shape_model(pools: tuple[str, str]) -> None:
    """The sphere shape model swaps the hull vertices for fitted spheres and
    documents the layout it emits."""
    env = EmbodimentRandomizedTidyBot3DEnv(ENV_ID, pools[0], shape_model=SPHERES)
    names = _robot_feature_names(env)
    assert names[-len(descriptor_features(SPHERES)) :] == list(
        descriptor_features(SPHERES)
    )
    assert "link3_sphere2_radius" in names and "hand_vertex1_x" not in names
    obs, _ = env.reset(seed=0)
    radii = obs[[i for i, name in enumerate(names) if name.endswith("_radius")]]
    assert np.all(radii >= 0) and np.any(radii > 0)
    env.close()


def test_arm_tracks_joint_targets(pools: tuple[str, str]) -> None:
    """A held offset moves the commanded joint and a zero action holds still."""
    env = EmbodimentRandomizedTidyBot3DEnv(ENV_ID, pools[0])
    names = _robot_feature_names(env)
    joint2 = names.index("pos_arm_joint2")
    obs, _ = env.reset(seed=0, options={"embodiment": 1})
    start = obs[joint2]
    action = np.zeros(11, dtype=np.float32)
    action[4] = 0.05
    for _ in range(10):
        obs, _, _, _, _ = env.step(action)
    assert obs[joint2] - start > 0.2
    held = obs.copy()
    for _ in range(10):
        obs, _, _, _, _ = env.step(np.zeros(11, dtype=np.float32))
    first_arm = names.index("pos_arm_joint1")
    np.testing.assert_allclose(
        obs[first_arm : first_arm + 7], held[first_arm : first_arm + 7], atol=0.02
    )
    env.close()


def test_set_state_restores_state_and_embodiment(pools: tuple[str, str]) -> None:
    """set_state returns to a saved state, rebuilding its robot when needed."""
    env = EmbodimentRandomizedTidyBot3DEnv(ENV_ID, pools[0])
    env.action_space.seed(0)
    state, _ = env.reset(seed=3, options={"embodiment": 0})
    action = env.action_space.sample()
    next_state, _, _, _, _ = env.step(action)

    env.set_state(state)
    np.testing.assert_allclose(env.get_state(), state, atol=1e-6)
    replayed, _, _, _, _ = env.step(action)
    # The state leaves out the gripper linkage's internal joints, so the finger
    # velocity right after a restore is not reproduced.
    replays = np.array(_robot_feature_names(env)) != "vel_gripper"
    np.testing.assert_allclose(replayed[replays], next_state[replays], atol=1e-3)

    env.reset(seed=4, options={"embodiment": 2})
    env.set_state(state)
    np.testing.assert_allclose(env.get_state(), state, atol=1e-6)
    _, _, _, _, info = env.step(action)
    assert info["embodiment"] == 0
    env.close()


def test_held_out_split(pools: tuple[str, str]) -> None:
    """The test pool is used only after the host switches the split."""
    env = EmbodimentRandomizedTidyBot3DEnv(ENV_ID, pools[0], pools[1])
    assert env.has_test_embodiments
    assert env.embodiment_split == TRAIN_SPLIT
    train_obs, _ = env.reset(seed=0, options={"embodiment": 0})

    env.set_embodiment_split(TEST_SPLIT)
    assert env.num_embodiments(TEST_SPLIT) == 2
    test_obs, info = env.reset(seed=0, options={"embodiment": 0})
    assert info["embodiment_split"] == TEST_SPLIT
    size = len(DESCRIPTOR_FEATURES)
    assert not np.allclose(test_obs[-size:], train_obs[-size:])
    with pytest.raises(ValueError, match="embodiment must be in"):
        env.reset(seed=0, options={"embodiment": 2})
    env.close()

    train_only = EmbodimentRandomizedTidyBot3DEnv(ENV_ID, pools[0])
    assert not train_only.has_test_embodiments
    with pytest.raises(ValueError, match="No 'test' embodiment pool"):
        train_only.set_embodiment_split(TEST_SPLIT)
    train_only.close()


def test_description_documents_the_observation(pools: tuple[str, str]) -> None:
    """The agent-facing description covers every observation entry."""
    env = EmbodimentRandomizedTidyBot3DEnv(ENV_ID, pools[0])
    names = _robot_feature_names(env)
    assert names[-len(DESCRIPTOR_FEATURES) :] == list(DESCRIPTOR_FEATURES)
    description = env.env_description_blackbox
    assert "pool of 3" in description
    assert "robocode.environments" not in description
    assert "robocode.environments" in env.env_description
    env.close()


@pytest.mark.skipif(
    not (_EXPORTED_TRAIN_POOL / "manifest.json").exists(),
    reason="needs a pool exported by scripts/export_xemb_embodiments.py",
)
def test_exported_pool_kinematics_match_simulator() -> None:
    """Robots exported from xemb-vla load and match their descriptors."""
    env = EmbodimentRandomizedTidyBot3DEnv(ENV_ID, str(_EXPORTED_TRAIN_POOL))
    count = min(12, env.num_embodiments(TRAIN_SPLIT))
    _assert_documented_kinematics_match(env, count)
    _assert_shapes_and_servos_match(str(_EXPORTED_TRAIN_POOL), count)
    env.close()
