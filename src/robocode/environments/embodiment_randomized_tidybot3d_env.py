"""KinDER TidyBot dynamic3d tasks with the robot redrawn on every reset.

The stock dynamic3d tasks always load one robot, the TidyBot++ base with a Kinova
Gen3 arm. This environment keeps the task (scene, objects, goal, reward) and swaps
the robot for one drawn from a pool exported from xemb-vla by
``scripts/export_xemb_embodiments.py``: mobile robots of the Gen3 kinematic design
whose link lengths, masses, joint limits, servo gains, friction, base and gripper
all vary.

The observation is the task's usual vector followed by a descriptor of the current
robot (see :data:`DESCRIPTOR_FEATURES`): its kinematic chain, since joint angles
alone say nothing about where the gripper is once the links change; each arm
servo's gains and torque limit; and the shape of every link as the vertices of a
convex hull, so a program can tell which configurations the arm can reach without
hitting itself. The action keeps the stock 11-D layout.

Two deliberate differences from the robots as xemb-vla drew them, both so the stock
delta-action interface stays usable on every embodiment:

* every arm body is gravity compensated (the stock TidyBot controller also
  compensates gravity), where xemb-vla compensates about two thirds of its draws;
* contacts use the stock TidyBot solver options (elliptic cones, ``impratio=10``).
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, SupportsFloat

import gymnasium
import kinder
import mujoco
import numpy as np
from gymnasium.core import RenderFrame
from gymnasium.spaces import Box
from kinder.core import ConstantObjectKinDEREnv
from kinder.envs.dynamic3d import mujoco_utils
from kinder.envs.dynamic3d.envs import ObjectCentricTidyBot3DEnv
from kinder.envs.dynamic3d.robots.base import IndexedView
from kinder.envs.dynamic3d.robots.tidybot_robot_env import TidyBotRobotEnv
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, QhullError  # pylint: disable=no-name-in-module

from robocode.environments.embodiment_randomized import (
    TEST_SPLIT,
    TRAIN_SPLIT,
    EmbodimentRandomizedEnv,
)
from robocode.environments.mujoco_gl import configure_gl_backend

# Register the kinder gym envs with our GL backend locked first; see
# kinder_geom3d_env.py for why the order matters.
_MUJOCO_GL, _PYOPENGL_PLATFORM = configure_gl_backend()
kinder.register_all_environments()
os.environ["MUJOCO_GL"] = _MUJOCO_GL
os.environ["PYOPENGL_PLATFORM"] = _PYOPENGL_PLATFORM

_REPO_ROOT = Path(__file__).resolve().parents[3]
_KINDER_ASSETS_DIR = Path(mujoco_utils.__file__).parent / "models" / "assets"
_POOL_SCHEMA = "robocode_xemb_embodiment_pool_v1"
NUM_ARM_JOINTS = 7
# Names inside an exported robot model; the arm is attached under this prefix.
_ARM_PREFIX = "arm/"
_BASE_BODY = "base_link"
_BASE_JOINTS = ("joint_x", "joint_y", "joint_th")
# Salt that decorrelates the embodiment draw from the scene draw of the same seed.
_EMBODIMENT_STREAM = 0xE3B0

_POSE = ("px", "py", "pz", "qw", "qx", "qy", "qz")
_SERVO = ("stiffness", "damping", "torque_limit", "friction")
#: How the arm's collision shapes are described: convex hull vertices, or a few
#: fitted spheres per shape (smaller but accurate only to a centimetre or two).
HULLS = "hulls"
SPHERES = "spheres"
SHAPE_MODELS = (HULLS, SPHERES)
#: Vertices of the convex hull describing each collision shape of the arm.
VERTICES_PER_SHAPE = 48
#: Spheres describing each collision shape of the arm.
SPHERES_PER_SHAPE = 6
#: Gripper mechanisms xemb-vla exports, in the order of their ``gripper_type`` code.
GRIPPER_TYPES = ("robotiq_2f85", "slide_pair_v1", "single_jaw_v1")
# Collision shapes of a robot: -1 is the mobile base, 0-7 are the links rigidly
# attached to each arm frame, 8 is the gripper's hand (fixed to frame 7, but the
# simulator ignores different pairs for it than for the last arm link) and 9 is
# the gripper's moving fingers. The sphere model folds the hand into link 7.
_BASE_SHAPE = -1
_HAND_SHAPE = NUM_ARM_JOINTS + 1
_FINGERS_SHAPE = NUM_ARM_JOINTS + 2


def _arm_shapes(shape_model: str) -> tuple[int, ...]:
    """The collision shapes of the arm that *shape_model* describes, in order."""
    if shape_model not in SHAPE_MODELS:
        raise ValueError(f"Unknown shape model {shape_model!r}; use {SHAPE_MODELS}")
    shapes = range(_FINGERS_SHAPE + 1)
    return tuple(s for s in shapes if shape_model == HULLS or s != _HAND_SHAPE)


def _shape_pairs(shape_model: str) -> tuple[tuple[int, int], ...]:
    """Every pair of shapes, base included, in the order of the collide flags."""
    shapes = (_BASE_SHAPE, *_arm_shapes(shape_model))
    return tuple((a, b) for index, a in enumerate(shapes) for b in shapes[index + 1 :])


#: Boxes describing the mobile base; unused ones are all zero.
BASE_BOXES = 4


def _shape_name(shape: int) -> str:
    if shape == _BASE_SHAPE:
        return "base"
    if shape == _HAND_SHAPE:
        return "hand"
    return "fingers" if shape == _FINGERS_SHAPE else f"link{shape}"


def _shape_frame(shape: int) -> int:
    """Index of the arm frame (0-7) a collision shape is described in."""
    return min(max(shape, 0), NUM_ARM_JOINTS)


def descriptor_features(shape_model: str = HULLS) -> tuple[str, ...]:
    """Names of the descriptor entries appended to the task observation, in order."""
    if shape_model == HULLS:
        per_shape = [
            f"vertex{k}_{feature}"
            for k in range(1, VERTICES_PER_SHAPE + 1)
            for feature in ("x", "y", "z")
        ]
    else:
        per_shape = [
            f"sphere{k}_{feature}"
            for k in range(1, SPHERES_PER_SHAPE + 1)
            for feature in ("x", "y", "z", "radius")
        ]
    return (
        *(
            f"joint{i}_{feature}"
            for i in range(1, NUM_ARM_JOINTS + 1)
            for feature in (*_POSE, "ax", "ay", "az", "lower", "upper")
        ),
        *(f"tool_{feature}" for feature in _POSE),
        "gripper_open_width",
        *(
            f"joint{i}_{feature}"
            for i in range(1, NUM_ARM_JOINTS + 1)
            for feature in _SERVO
        ),
        *(
            f"{_shape_name(shape)}_{feature}"
            for shape in _arm_shapes(shape_model)
            for feature in per_shape
        ),
        *(
            f"base_box{k}_{feature}"
            for k in range(1, BASE_BOXES + 1)
            for feature in ("cx", "cy", "cz", "hx", "hy", "hz")
        ),
        *(
            f"collide_{_shape_name(a)}_{_shape_name(b)}"
            for a, b in _shape_pairs(shape_model)
        ),
        "gripper_type",
    )


#: The descriptor entries of the default shape model.
DESCRIPTOR_FEATURES = descriptor_features()


@dataclass(frozen=True)
class Embodiment:
    """One exported robot: where it lives and how the task drives it."""

    robot_dir: Path
    slot: int
    arm_joints: tuple[str, ...]
    gripper_joints: tuple[str, ...]
    gripper_actuators: tuple[str, ...]
    tcp_site: str
    home_qpos: tuple[float, ...]
    gripper_open_width: float
    gripper_mechanism: str


def _resolve_pool_dir(pool_dir: str) -> Path:
    path = Path(pool_dir)
    return path if path.is_absolute() else _REPO_ROOT / path


def _gripper_open_width(gripper: dict[str, Any]) -> float:
    """The open gap between the finger pads, in metres."""
    aperture = gripper.get("aperture_range")
    if aperture is not None:
        return float(aperture["open_m"])
    # Grippers without a measured range carry a (ctrl, aperture) calibration
    # curve whose first knot is the fully open command.
    return float(gripper["aperture_calibration_knots"][0][1])


def load_embodiment_pool(pool_dir: str) -> list[Embodiment]:
    """Read a pool written by ``scripts/export_xemb_embodiments.py``."""
    root = _resolve_pool_dir(pool_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No embodiment pool at {root}. Export one with "
            "scripts/export_xemb_embodiments.py (see README.md)."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != _POOL_SCHEMA:
        raise ValueError(f"{manifest_path} is not a {_POOL_SCHEMA} manifest")
    pool = []
    for entry in manifest["embodiments"]:
        robot_dir = root / entry["dir"]
        params = json.loads((robot_dir / "params.json").read_text(encoding="utf-8"))
        interface = params["runtime_interface"]
        arm_joints = tuple(interface["arm_joints"])
        if len(arm_joints) != NUM_ARM_JOINTS:
            raise ValueError(
                f"{robot_dir} has {len(arm_joints)} arm joints; the TidyBot tasks "
                f"need {NUM_ARM_JOINTS}"
            )
        pool.append(
            Embodiment(
                robot_dir=robot_dir,
                slot=int(entry["slot"]),
                arm_joints=tuple(_ARM_PREFIX + name for name in arm_joints),
                gripper_joints=tuple(
                    _ARM_PREFIX + name for name in interface["gripper_joints"]
                ),
                gripper_actuators=tuple(
                    _ARM_PREFIX + name
                    for name in (
                        interface["gripper_actuator"],
                        *interface.get("gripper_additional_actuators", ()),
                    )
                ),
                tcp_site=_ARM_PREFIX + interface["tcp_site"],
                home_qpos=tuple(
                    float(params["home_qpos_by_joint"][name]) for name in arm_joints
                ),
                gripper_open_width=_gripper_open_width(params["oer_gripper"]),
                gripper_mechanism=str(entry["gripper_mechanism"]),
            )
        )
    if not pool:
        raise ValueError(f"Embodiment pool {root} is empty")
    return pool


def _prefix_names(root: ET.Element, prefix: str) -> None:
    """Namespace the robot's default classes and assets against the scene's."""
    for element in root.iter():
        for key in ("class", "childclass"):
            value = element.get(key)
            if value is not None:
                element.set(key, prefix + value)
    renamed: dict[str, set[str]] = {}
    for asset in root.findall("asset"):
        for element in asset:
            name = element.get("name")
            if name is not None:
                renamed.setdefault(element.tag, set()).add(name)
                element.set("name", prefix + name)
    for element in root.iter():
        for key, names in renamed.items():
            value = element.get(key)
            if value in names:
                element.set(key, prefix + str(value))


def adapt_robot_xml(robot_dir: Path) -> str:
    """Rewrite an exported robot model so KinDER's scene builder can merge it."""
    root = ET.parse(robot_dir / "model.xml").getroot()
    for element in root.iter():
        file_attr = element.get("file")
        if file_attr is not None and not Path(file_attr).is_absolute():
            element.set("file", str((robot_dir / file_attr).resolve()))
    # The keyframe and its size are for the robot alone; the merged scene has
    # more degrees of freedom.
    for tag in ("keyframe", "size"):
        for element in root.findall(tag):
            root.remove(element)
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("cone", "elliptic")
    option.set("impratio", "10")
    _prefix_names(root, "xemb/")

    worldbody = root.find("worldbody")
    assert worldbody is not None
    cameras = {camera.get("name"): camera for camera in worldbody.iter("camera")}
    # The task env renders cameras called "<robot>_base" and "<robot>_wrist".
    base_camera = cameras.get("base_camera", cameras.get("mast_camera"))
    wrist_camera = cameras.get(f"{_ARM_PREFIX}gripper/wrist_camera")
    assert wrist_camera is not None
    if base_camera is None:
        # Some draws carry no camera on the base; give them the stock TidyBot's.
        base_body = worldbody.find(f"body[@name='{_BASE_BODY}']")
        assert base_body is not None
        base_camera = ET.SubElement(
            base_body,
            "camera",
            {"pos": "0.2525 0 0.335", "euler": "0 -0.7853981634 -1.5707963268"},
        )
    base_camera.set("name", "base")
    wrist_camera.set("name", "wrist")
    for body in worldbody.iter("body"):
        if str(body.get("name")).startswith(_ARM_PREFIX):
            body.set("gravcomp", "1")
    return ET.tostring(root, encoding="unicode")


# Adapted models are written once per process: KinDER's scene builder reads the
# robot from a file on every reset.
_ADAPTED_LOCK = threading.Lock()
_ADAPTED_DIR: Path | None = None
_ADAPTED_PATHS: dict[Path, Path] = {}


def _adapted_robot_path(embodiment: Embodiment) -> Path:
    global _ADAPTED_DIR  # pylint: disable=global-statement
    with _ADAPTED_LOCK:
        cached = _ADAPTED_PATHS.get(embodiment.robot_dir)
        if cached is not None:
            return cached
        if _ADAPTED_DIR is None:
            _ADAPTED_DIR = Path(tempfile.mkdtemp(prefix="robocode_embodiments_"))
            atexit.register(shutil.rmtree, _ADAPTED_DIR, ignore_errors=True)
        path = _ADAPTED_DIR / f"{len(_ADAPTED_PATHS):05d}.xml"
        path.write_text(adapt_robot_xml(embodiment.robot_dir), encoding="utf-8")
        _ADAPTED_PATHS[embodiment.robot_dir] = path
        return path


# The mujoco bindings are a C extension pylint cannot introspect.
# pylint: disable=no-member

_Pose = tuple[NDArray[np.float64], NDArray[np.float64]]


def _compose(first: _Pose, second: _Pose) -> _Pose:
    """The pose *second*, given in the frame of *first*, in *first*'s parent frame."""
    pos, quat = np.zeros(3), np.zeros(4)
    mujoco.mju_mulPose(pos, quat, first[0], first[1], second[0], second[1])
    return pos, quat


def _static_transform(model: mujoco.MjModel, ancestor: int, body: int) -> _Pose:
    """Pose of *body* in *ancestor*'s frame, with every joint between them at 0."""
    pose: _Pose = (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    while body != ancestor:
        assert body != 0, "ancestor is not above body in the kinematic tree"
        pose = _compose((model.body_pos[body], model.body_quat[body]), pose)
        body = int(model.body_parentid[body])
    return pose


def _unit_sphere_points() -> NDArray[np.float64]:
    """Points spread over the unit sphere, dense enough to bound a primitive."""
    index = np.arange(200) + 0.5
    polar = np.arccos(1 - 2 * index / 200)
    azimuth = np.pi * (1 + 5**0.5) * index
    return np.stack(
        [
            np.cos(azimuth) * np.sin(polar),
            np.sin(azimuth) * np.sin(polar),
            np.cos(polar),
        ],
        axis=1,
    )


def _geom_hull_vertices(model: mujoco.MjModel, geom: int) -> NDArray[np.float64]:
    """Points whose convex hull is the collision shape of *geom*, in its frame."""
    kind = model.geom_type[geom]
    size = model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        return np.array(model.mesh_vert[start : start + model.mesh_vertnum[mesh]])
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        signs = np.array(np.meshgrid(*[(-1.0, 1.0)] * 3)).reshape(3, -1).T
        return signs * size
    sphere = _unit_sphere_points()
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return sphere * size[0]
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return sphere * size
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        ends = np.array([[0.0, 0.0, size[1]], [0.0, 0.0, -size[1]]])
        return (sphere[None] * size[0] + ends[:, None]).reshape(-1, 3)
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        angle = np.linspace(0.0, 2 * np.pi, 48, endpoint=False)
        ring = np.stack([np.cos(angle), np.sin(angle), np.zeros(48)], axis=1) * size[0]
        return np.concatenate([ring + [0, 0, size[1]], ring - [0, 0, size[1]]])
    raise ValueError(f"Unsupported collision geom type {mujoco.mjtGeom(kind).name}")


def _geom_points(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    frame: int,
    bodies: list[int],
    surface: bool = False,
) -> NDArray[np.float64]:
    """Points describing the collision geoms on *bodies*, in the frame of body
    *frame* at the configuration held by *data*.

    Each geom contributes points whose convex hull is that geom or, with
    *surface*, points covering its surface. MuJoCo collides each geom as its own
    convex hull.
    """
    points = []
    for geom in range(model.ngeom):
        collides = model.geom_contype[geom] or model.geom_conaffinity[geom]
        if model.geom_bodyid[geom] in bodies and collides:
            local = _geom_hull_vertices(model, geom)
            if surface:
                local = _surface_samples(local)
            rotation = data.geom_xmat[geom].reshape(3, 3)
            points.append(local @ rotation.T + data.geom_xpos[geom])
    if not points:
        return np.zeros((0, 3))
    world = np.concatenate(points)
    return (world - data.xpos[frame]) @ data.xmat[frame].reshape(3, 3)


def _reduced_hull(points: NDArray[np.float64], count: int) -> list[float]:
    """At most *count* vertices ``(x, y, z)`` whose convex hull approximates the
    convex hull of *points* from the inside.

    Starting from the extreme points along the axes, the hull vertex farthest
    outside the current approximation is added until *count* is reached or
    nothing is left outside. Unused entries repeat the last vertex, which leaves
    the hull unchanged; a shape without geometry is all zeros.
    """
    values = [0.0] * (3 * count)
    if len(points) == 0:
        return values
    vertices = points[ConvexHull(points).vertices]
    directions = np.concatenate([np.eye(3), -np.eye(3)])
    chosen = list(dict.fromkeys(int(np.argmax(vertices @ d)) for d in directions))
    while len(chosen) < min(count, len(vertices)):
        outside = None
        if len(chosen) >= 4:
            try:
                # QJ joggles the input so a flat or degenerate selection still
                # yields facets.
                planes = ConvexHull(vertices[chosen], qhull_options="QJ").equations
                outside = (vertices @ planes[:, :3].T + planes[:, 3]).max(axis=1)
            except QhullError:
                outside = None
        if outside is None:
            gaps = np.linalg.norm(vertices[:, None] - vertices[chosen][None], axis=2)
            outside = gaps.min(axis=1)
        farthest = int(np.argmax(outside))
        if outside[farthest] <= 1e-6 or farthest in chosen:
            break
        chosen.append(farthest)
    selected = vertices[chosen]
    padded = np.concatenate(
        [selected, np.repeat(selected[-1:], count - len(selected), axis=0)]
    )
    return [float(value) for value in padded.ravel()]


def _surface_samples(
    points: NDArray[np.float64], spacing: float = 0.006
) -> NDArray[np.float64]:
    """Points covering the surface of the convex hull of *points* about every
    *spacing* metres."""
    hull = ConvexHull(points)
    samples = [points[hull.vertices]]
    for triangle in points[hull.simplices]:
        edges = triangle[1:] - triangle[0]
        steps = int(np.ceil(np.linalg.norm(edges, axis=1).max() / spacing))
        if steps < 2:
            continue
        u, v = np.meshgrid(np.arange(steps + 1), np.arange(steps + 1))
        inside = (u + v) <= steps
        weights = np.stack([u[inside], v[inside]], axis=1) / steps
        samples.append(triangle[0] + weights @ edges)
    return np.concatenate(samples)


def _enclosing_ball(
    points: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """A near-minimal ball containing *points* (Badoiu-Clarkson iteration)."""
    centre = points.mean(axis=0)
    for step in range(1, 200):
        farthest = points[np.argmax(np.linalg.norm(points - centre, axis=1))]
        centre = centre + (farthest - centre) / (step + 1)
    return centre, float(np.linalg.norm(points - centre, axis=1).max())


def _fitted_spheres(points: NDArray[np.float64], count: int) -> list[float]:
    """*count* spheres ``(x, y, z, radius)`` whose union approximates the surface
    sampled by *points*.

    Points are grouped by k-means from a farthest-point start. Each group gets a
    sphere at the centre of its enclosing ball with the median distance to its
    points as radius: a ball that contained every point would overstate boxy
    links by centimetres, which makes neighbouring links look permanently in
    collision. Unused spheres have radius 0.
    """
    values = [0.0] * (4 * count)
    if len(points) == 0:
        return values
    centres = [points[np.argmax(np.linalg.norm(points - points.mean(0), axis=1))]]
    while len(centres) < count:
        gaps = np.min(
            [np.linalg.norm(points - centre, axis=1) for centre in centres], axis=0
        )
        centres.append(points[np.argmax(gaps)])
    centres_array = np.array(centres)
    for _ in range(30):
        labels = np.argmin(
            np.linalg.norm(points[:, None] - centres_array[None], axis=2), axis=1
        )
        for k in range(count):
            if np.any(labels == k):
                centres_array[k] = points[labels == k].mean(axis=0)
    for k in range(count):
        if np.any(labels == k):
            group = points[labels == k]
            centre, _ = _enclosing_ball(group)
            radius = float(np.median(np.linalg.norm(group - centre, axis=1)))
            values[4 * k : 4 * k + 4] = [*centre, radius]
    return values


def _open_gripper_qpos(model: mujoco.MjModel) -> NDArray[np.float64]:
    """Joint positions after the robot settles with every control at zero, which
    commands the gripper fully open."""
    data = mujoco.MjData(model)
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return np.array(data.qpos)


def _arm_frames(model: mujoco.MjModel, embodiment: Embodiment) -> list[int]:
    """Body ids of frames 0-7: the mobile base, then the body of each arm joint."""
    return [model.body(_BASE_BODY).id] + [
        int(model.jnt_bodyid[model.joint(name).id]) for name in embodiment.arm_joints
    ]


def _shape_owners(
    model: mujoco.MjModel, embodiment: Embodiment, shape_model: str
) -> dict[int, int]:
    """Map each robot body to the collision shape it belongs to.

    The mobile base body is shape -1. The body of arm frame ``i``, and for frames
    0-6 any other body rigidly attached to it, is shape ``i`` (the arm's pedestal,
    mounted on the base, is shape 0). Bodies rigidly attached to the frame-7 body
    are the hand, and bodies that move relative to it are the fingers. The sphere
    model has no hand shape, so there those bodies belong to shape 7.
    """
    frames = _arm_frames(model, embodiment)
    owner: dict[int, int] = {}
    for body in range(1, model.nbody):
        ancestor = body
        while ancestor not in frames and ancestor != 0:
            ancestor = int(model.body_parentid[ancestor])
        if ancestor == 0:
            continue
        if body == frames[0]:
            owner[body] = _BASE_SHAPE
        elif model.body_weldid[body] == model.body_weldid[ancestor]:
            is_hand = (
                shape_model == HULLS and ancestor == frames[-1] and body != ancestor
            )
            owner[body] = _HAND_SHAPE if is_hand else frames.index(ancestor)
        else:
            assert ancestor == frames[-1], "only the gripper may have moving parts"
            owner[body] = _FINGERS_SHAPE
    return owner


def _collidable_shape_pairs(
    model: mujoco.MjModel, owner: dict[int, int]
) -> set[tuple[int, int]]:
    """Pairs of shapes (see :func:`_shape_owners`) between which the simulator
    generates contacts, following MuJoCo's own filters: contact excludes, the
    parent-child filter, welded bodies and the contype/conaffinity masks."""
    excluded = set()
    for signature in model.exclude_signature:
        first, second = int(signature) >> 16, int(signature) & 0xFFFF
        excluded.update({(first, second), (second, first)})
    geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in owner]
    pairs = set()
    for index, first in enumerate(geoms):
        for second in geoms[index + 1 :]:
            body1 = int(model.geom_bodyid[first])
            body2 = int(model.geom_bodyid[second])
            if owner[body1] == owner[body2] or (body1, body2) in excluded:
                continue
            weld1 = int(model.body_weldid[body1])
            weld2 = int(model.body_weldid[body2])
            if weld1 == weld2:
                continue
            # MuJoCo skips a body and its parent, each taken with whatever it
            # is welded to.
            parent1 = int(model.body_weldid[model.body_parentid[weld1]])
            parent2 = int(model.body_weldid[model.body_parentid[weld2]])
            if weld1 and weld2 and (weld1 == parent2 or weld2 == parent1):
                continue
            masks_match = (
                model.geom_contype[first] & model.geom_conaffinity[second]
            ) or (model.geom_contype[second] & model.geom_conaffinity[first])
            if masks_match:
                low, high = sorted((owner[body1], owner[body2]))
                pairs.add((low, high))
    return pairs


def _link_shapes(
    model: mujoco.MjModel, embodiment: Embodiment, shape_model: str
) -> list[float]:
    """Each collision shape of the arm as hull vertices or fitted spheres,
    bounding boxes for the mobile base, and which pairs of shapes can collide.

    The hand and the fingers are described in frame 7, the fingers fully open.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = _open_gripper_qpos(model)
    mujoco.mj_kinematics(model, data)
    frames = _arm_frames(model, embodiment)
    owner = _shape_owners(model, embodiment, shape_model)
    values: list[float] = []
    for shape in _arm_shapes(shape_model):
        bodies = [b for b, o in owner.items() if o == shape]
        frame = frames[_shape_frame(shape)]
        if shape_model == HULLS:
            points = _geom_points(model, data, frame, bodies)
            values.extend(_reduced_hull(points, VERTICES_PER_SHAPE))
        else:
            points = _geom_points(model, data, frame, bodies, surface=True)
            values.extend(_fitted_spheres(points, SPHERES_PER_SHAPE))
    base = frames[0]
    base_rotation = data.xmat[base].reshape(3, 3)
    boxes: list[float] = []
    for geom in range(model.ngeom):
        collides = model.geom_contype[geom] or model.geom_conaffinity[geom]
        if model.geom_bodyid[geom] == base and collides:
            local = _geom_hull_vertices(model, geom)
            world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            points = (world - data.xpos[base]) @ base_rotation
            low, high = points.min(axis=0), points.max(axis=0)
            boxes.extend([*(low + high) / 2, *(high - low) / 2])
    assert 0 < len(boxes) <= 6 * BASE_BOXES, "unexpected mobile base geometry"
    values.extend(boxes + [0.0] * (6 * BASE_BOXES - len(boxes)))
    collidable = _collidable_shape_pairs(model, owner)
    # The fingers hang off the hand, which is fixed to the last link; contacts
    # among the three never constrain where the arm can go.
    collidable -= {
        (NUM_ARM_JOINTS, _HAND_SHAPE),
        (NUM_ARM_JOINTS, _FINGERS_SHAPE),
        (_HAND_SHAPE, _FINGERS_SHAPE),
    }
    values.extend(float(pair in collidable) for pair in _shape_pairs(shape_model))
    return values


def _servo_parameters(model: mujoco.MjModel, embodiment: Embodiment) -> list[float]:
    """Stiffness, damping, torque limit and joint friction of each arm servo."""
    values: list[float] = []
    for name in embodiment.arm_joints:
        joint = model.joint(name).id
        actuators = [
            a
            for a in range(model.nu)
            if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[a, 0] == joint
        ]
        assert len(actuators) == 1, f"{name} needs exactly one servo"
        actuator = actuators[0]
        stiffness = float(model.actuator_gainprm[actuator, 0])
        # A position servo's bias is (0, -kp, -kv).
        assert np.isclose(model.actuator_biasprm[actuator, 1], -stiffness)
        limit = (
            float(model.actuator_forcerange[actuator, 1])
            if model.actuator_forcelimited[actuator]
            else 0.0
        )
        values.extend(
            [
                stiffness,
                float(-model.actuator_biasprm[actuator, 2]),
                limit,
                float(model.dof_frictionloss[model.jnt_dofadr[joint]]),
            ]
        )
    return values


def compute_descriptor(
    embodiment: Embodiment, shape_model: str = HULLS
) -> NDArray[np.float32]:
    """The descriptor of *embodiment*; see :func:`descriptor_features`."""
    cache = embodiment.robot_dir / f"descriptor_{shape_model}.npy"
    if cache.exists():
        return np.load(cache)
    model = mujoco.MjModel.from_xml_path(str(embodiment.robot_dir / "model.xml"))
    values: list[float] = []
    parent = model.body(_BASE_BODY).id
    for name in embodiment.arm_joints:
        joint = model.joint(name).id
        assert model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE
        assert np.allclose(model.jnt_pos[joint], 0.0), "joint anchor off the origin"
        body = int(model.jnt_bodyid[joint])
        pos, quat = _static_transform(model, parent, body)
        limits = model.jnt_range[joint] if model.jnt_limited[joint] else (0.0, 0.0)
        values.extend([*pos, *quat, *model.jnt_axis[joint], *limits])
        parent = body
    site = model.site(embodiment.tcp_site).id
    pos, quat = _compose(
        _static_transform(model, parent, int(model.site_bodyid[site])),
        (model.site_pos[site], model.site_quat[site]),
    )
    values.extend([*pos, *quat, embodiment.gripper_open_width])
    values.extend(_servo_parameters(model, embodiment))
    values.extend(_link_shapes(model, embodiment, shape_model))
    values.append(float(GRIPPER_TYPES.index(embodiment.gripper_mechanism)))
    descriptor = np.array(values, dtype=np.float32)
    assert descriptor.shape == (len(descriptor_features(shape_model)),)
    tmp = cache.with_name(f".{os.getpid()}_{threading.get_ident()}_{cache.name}")
    with open(tmp, "wb") as f:
        np.save(f, descriptor)
    os.replace(tmp, cache)
    return descriptor


# Rotations of the first arm joint tried, in order, for a collision-free start.
_START_SWINGS = (0.0, np.pi, np.pi / 2, -np.pi / 2)


class RandomizedTidyBotRobotEnv(TidyBotRobotEnv):
    """The TidyBot robot slot of a dynamic3d task, filled by a pool embodiment.

    Unlike the stock robot, whose arm is torque driven by a PD loop in Python, an
    exported robot carries its own position servo per joint, so an arm action becomes a
    servo target directly.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._embodiment: Embodiment | None = None
        self._extra_gripper_ctrl: list[int] = []

    def set_embodiment(self, embodiment: Embodiment) -> None:
        """Choose the robot the next reset builds."""
        self._embodiment = embodiment

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[mujoco_utils.MjObs, dict[str, Any]]:
        assert self._embodiment is not None, "set_embodiment() before reset()"
        assert options is not None and "xml" in options, "XML required to reset env"
        robot_path = _adapted_robot_path(self._embodiment)
        # The renaming bookkeeping is per model; without clearing it grows with
        # every reset.
        self._renamed_names = []
        xml_string = self._insert_robot_into_xml(
            options["xml"],
            str(robot_path.parent),
            robot_path.name,
            str(_KINDER_ASSETS_DIR),
        )
        # Skip TidyBotRobotEnv.reset, which inserts the stock robot.
        # pylint: disable-next=bad-super-call
        super(TidyBotRobotEnv, self).reset(seed=seed, options={"xml": xml_string})
        self._setup_robot_references()
        self._randomize_arm_pose()
        return self.get_obs(), {}

    def _setup_robot_references(self) -> None:
        assert self.sim is not None and self._embodiment is not None
        model = self.sim.model
        data = self.sim.data.mj_data
        embodiment = self._embodiment

        def named(names: tuple[str, ...]) -> list[str]:
            return [f"{self.name}_{name}" for name in names]

        def contiguous(indices: list[int]) -> slice:
            assert indices == list(range(indices[0], indices[0] + len(indices)))
            return slice(indices[0], indices[0] + len(indices))

        # pylint: disable=protected-access
        actuator_ids = model._actuator_name2id
        for part, names in (
            ("base", named(_BASE_JOINTS)),
            ("arm", named(embodiment.arm_joints)),
        ):
            qpos = contiguous([model.get_joint_qpos_addr(n) for n in names])
            qvel = contiguous([model.get_joint_qvel_addr(n) for n in names])
            ctrl = contiguous([actuator_ids[n] for n in names])
            self.qpos[part] = data.qpos[qpos]
            self.qvel[part] = data.qvel[qvel]
            self.ctrl[part] = data.ctrl[ctrl]
            if part == "arm":
                self._arm_qvel_start, self._arm_qvel_end = qvel.start, qvel.stop

        gripper_joints = named(embodiment.gripper_joints)
        gripper_ctrl = [actuator_ids[n] for n in named(embodiment.gripper_actuators)]
        self.qpos["gripper"] = IndexedView(  # type: ignore[assignment]
            data.qpos, [model.get_joint_qpos_addr(n) for n in gripper_joints]
        )
        self.qvel["gripper"] = IndexedView(  # type: ignore[assignment]
            data.qvel, [model.get_joint_qvel_addr(n) for n in gripper_joints]
        )
        self.ctrl["gripper"] = IndexedView(  # type: ignore[assignment]
            data.ctrl, gripper_ctrl[:1]
        )
        # Grippers with one actuator per finger take the same command on each.
        self._extra_gripper_ctrl = gripper_ctrl[1:]

    def _randomize_arm_pose(self) -> None:
        assert self.sim is not None and self._embodiment is not None
        home = np.array(self._embodiment.home_qpos)
        self.qpos["arm"][:] = home
        self.ctrl["arm"][:] = home
        self.sim.forward()

    def _arm_penetrates(self) -> bool:
        """Whether the arm overlaps the base or anything in the scene."""
        assert self.sim is not None
        model = self.sim.model.mj_model
        data = self.sim.data.mj_data
        arm = f"{self.name}_{_ARM_PREFIX}"
        gripper = f"{arm}gripper/"
        for contact in data.contact[: data.ncon]:
            bodies = [
                model.body(model.geom_bodyid[geom]).name
                for geom in (contact.geom1, contact.geom2)
            ]
            if (
                contact.dist < -1e-3
                and any(body.startswith(arm) for body in bodies)
                and not all(body.startswith(gripper) for body in bodies)
            ):
                return True
        return False

    def set_robot_base_pos_yaw(self, x: float, y: float, yaw: float) -> None:
        """Place the base, then make sure the arm starts clear of the scene.

        A robot's home pose holds the hand out in front of the base, and how far depends
        on the robot. Where that would start inside furniture, the arm is swung about
        its first joint to the first clear direction.
        """
        super().set_robot_base_pos_yaw(x, y, yaw)
        assert self.sim is not None and self._embodiment is not None
        model = self.sim.model.mj_model
        first_joint = model.joint(f"{self.name}_{self._embodiment.arm_joints[0]}")
        if first_joint.limited[0]:
            return
        home = self._embodiment.home_qpos[0]
        for swing in _START_SWINGS:
            self.qpos["arm"][0] = home + swing
            self.ctrl["arm"][0] = home + swing
            self.sim.forward()
            if not self._arm_penetrates():
                return
        self.qpos["arm"][0] = home
        self.ctrl["arm"][0] = home
        self.sim.forward()

    def _update_ctrl(self, action: NDArray[Any]) -> None:
        super()._update_ctrl(action)
        if self._extra_gripper_ctrl:
            assert self.sim is not None
            self.sim.data.mj_data.ctrl[self._extra_gripper_ctrl] = action[-1]

    def _action_to_ctrl(self, action: NDArray[Any]) -> NDArray[Any]:
        if len(action) != 11:
            raise ValueError(
                "Action must have 11 elements (base 3, arm 7, gripper 1), got "
                f"{len(action)}; arm velocity targets are not supported for "
                "randomized embodiments"
            )
        targets = np.array(action[:10], dtype=np.float64)
        if self.act_delta:
            targets += np.concatenate([self.qpos["base"], self.qpos["arm"]])
        return np.concatenate([targets, [action[10] * 255.0]])


# Agent-facing text about the shape entries, per shape model; see _describe.
_HULL_SHAPE_NOTES = """\
- `link{i}_vertex{k}_*`: the collision shape rigidly attached to frame `i`, as
  48 points `(x, y, z)` in frame `i`, in metres. The shape is the
  convex hull of these points. A shape that needs fewer points repeats its last
  one. Link 0 is the arm's pedestal on the base (frame 0). Link 7 is the last arm
  link.
- `hand_vertex{k}_*`: the gripper's hand (palm and housing), fixed to the last
  link and given in frame 7.
- `fingers_vertex{k}_*`: the gripper's fingers, fully open, in frame 7. Their
  hull spans the gap between the open fingers."""
_SPHERE_SHAPE_NOTES = """\
- `link{i}_sphere{k}_*`: the collision shape rigidly attached to frame `i`,
  approximated by up to 6 spheres with centre `(x, y, z)` in frame `i` and
  `radius` in metres. A sphere with radius 0 is unused. Link 0 is the arm's
  pedestal on the base (frame 0). Link 7 is the last link with the gripper's palm.
- `fingers_sphere{k}_*`: the gripper's fingers, fully open, in frame 7."""
_HULL_TESTING_NOTES = """\
configuration before commanding it, transform each shape's points with the
chain below, truncated after joint `i`, and test whether the convex hulls of two
shapes intersect for the pairs flagged in `collide_*`. Two convex hulls
intersect exactly when some point is a convex combination of both point sets,
which is a small linear feasibility problem; the distance between two hulls can
be found with the GJK algorithm. For the base, test against the boxes.

The hulls are close to the simulator's shapes but not identical. A hull lies
inside the true shape by typically 3 mm and at most about 7 mm, because it
keeps only 48 of the shape's corners. Where a link is not convex, the
hull also fills its concave parts. An exact intersection test on these hulls
agrees with the simulator on about 97 of 100 random configurations, misses
fewer than 1 in 100 real collisions, and reports a collision in about 5 of 100
free configurations. The pose the robot starts in is always free of
self-collision, yet the hulls report an overlap there on roughly 1 robot in 5,
for a pair of shapes where one is not convex. Links two apart in the chain sit a
few millimetres from each other by design, so leave only a small safety margin
between such pairs or most poses will look blocked. A straight joint-space move
between two free configurations can still pass through a collision."""
_SPHERE_TESTING_NOTES = """\
configuration before commanding it, transform each shape's sphere centres with
the chain below, truncated after joint `i`, and compare centre distances with
the sum of radii for the pairs flagged in `collide_*`. The spheres are a fit,
not a bound: the distance they predict between two shapes is typically within
2 cm of the simulator's, in either direction, and a collision test built on them
agrees with the simulator on roughly 4 of 5 random configurations. Links two
apart in the chain sit close together by design, so the spheres can report an
overlap of a centimetre or so in a pose that is in fact free, including the pose
the robot starts in, which is always free of self-collision."""


def _unwrap_to_kinder(env: gymnasium.Env) -> ConstantObjectKinDEREnv:
    while isinstance(env, gymnasium.Wrapper):
        env = env.env  # type: ignore[assignment]
    assert isinstance(env, ConstantObjectKinDEREnv)
    return env


class EmbodimentRandomizedTidyBot3DEnv(
    EmbodimentRandomizedEnv[NDArray[Any], NDArray[Any]]
):
    """A KinDER TidyBot dynamic3d task whose robot is redrawn on every reset."""

    # The object-centric env under a ConstantObjectKinDEREnv holds the robot slot
    # and the state restore; reaching it is the integration point, as in
    # variable_object_count_env.py.
    # pylint: disable=protected-access

    def __init__(
        self,
        env_id: str,
        train_embodiments_dir: str,
        test_embodiments_dir: str | None = None,
        scene_bg: str | bool | None = None,
        shape_model: str = HULLS,
    ) -> None:
        self._env_id = env_id
        make_kwargs: dict[str, Any] = {}
        if scene_bg is not None:
            make_kwargs["scene_bg"] = scene_bg
        self._features = descriptor_features(shape_model)
        self._shape_model = shape_model
        self._kinder_env = _unwrap_to_kinder(kinder.make(env_id, **make_kwargs))
        oc_env = self._kinder_env._object_centric_env
        if not isinstance(oc_env, ObjectCentricTidyBot3DEnv):
            raise TypeError(
                f"{env_id} is not a TidyBot dynamic3d task; embodiment "
                "randomization supports only those"
            )
        self._oc_env = oc_env
        self._robot_env = self._swap_in_randomized_robot(oc_env)

        self._pools = {TRAIN_SPLIT: load_embodiment_pool(train_embodiments_dir)}
        if test_embodiments_dir is not None:
            self._pools[TEST_SPLIT] = load_embodiment_pool(test_embodiments_dir)
        self._split = TRAIN_SPLIT
        self._current: tuple[str, int] | None = None
        self._descriptor: NDArray[np.float32] | None = None
        self._descriptor_index: dict[bytes, tuple[str, int]] = {}
        self._current_obs: NDArray[Any] | None = None
        self._rng = np.random.default_rng()

        task_space = self._kinder_env.observation_space
        assert isinstance(task_space, Box) and task_space.shape is not None
        self._task_obs_dim = int(task_space.shape[0])
        self.observation_space = Box(
            -np.inf,
            np.inf,
            (self._task_obs_dim + len(self._features),),
            dtype=np.float32,
        )
        self.action_space = self._kinder_env.action_space
        super().__init__()

    @staticmethod
    def _swap_in_randomized_robot(
        oc_env: ObjectCentricTidyBot3DEnv,
    ) -> RandomizedTidyBotRobotEnv:
        """Replace the stock robot the task constructed with a randomized one."""
        stock = oc_env._robot_env
        robot_cameras = {f"{oc_env.robot_name}_base", f"{oc_env.robot_name}_wrist"}
        robot_env = RandomizedTidyBotRobotEnv(
            name=oc_env.robot_name,
            control_frequency=oc_env.config.control_frequency,
            act_delta=oc_env.config.act_delta,
            horizon=oc_env.config.horizon,
            camera_names=[c for c in oc_env.camera_names if c not in robot_cameras],
            camera_width=oc_env.config.camera_width,
            camera_height=oc_env.config.camera_height,
            seed=oc_env.seed,
            show_viewer=oc_env.config.show_viewer,
        )
        stock.close()
        oc_env._robot_env = robot_env
        return robot_env

    # ---- EmbodimentRandomizedEnv contract ----

    @property
    def embodiment_split(self) -> str:
        return self._split

    @property
    def current_embodiment(self) -> int | None:
        return None if self._current is None else self._current[1]

    @property
    def has_test_embodiments(self) -> bool:
        return TEST_SPLIT in self._pools

    def set_embodiment_split(self, split: str) -> None:
        if split not in self._pools:
            raise ValueError(
                f"No {split!r} embodiment pool configured; have {sorted(self._pools)}"
            )
        self._split = split

    def num_embodiments(self, split: str) -> int:
        return len(self._pools[split])

    # ---- descriptions ----

    @property
    def eval_fork_safe(self) -> bool:
        """MuJoCo's offscreen GL context does not survive a fork; see episode.py."""
        return False

    @property
    def env_description(self) -> str:
        return self._describe() + (
            "## Source Code\n\n"
            "The embodiment randomization lives in "
            "`robocode.environments.embodiment_randomized_tidybot3d_env`; the task "
            "logic lives in the `kinder` package under `kinder.envs.dynamic3d`.\n"
        )

    @property
    def env_description_blackbox(self) -> str:
        return self._describe()

    def _descriptor_rows(self) -> list[str]:
        """Table rows naming the descriptor entries; each shape's hull vertices
        share one row."""
        rows = []
        per_shape = 3 * VERTICES_PER_SHAPE
        index = 0
        while index < len(self._features):
            name = self._features[index]
            first = self._task_obs_dim + index
            if name.endswith("_vertex1_x"):
                shape = name[: -len("_vertex1_x")]
                rows.append(
                    f"| {first}-{first + per_shape - 1} | embodiment | "
                    f"{shape}_vertex{{k}}_{{x,y,z}} for k = 1..{VERTICES_PER_SHAPE}, "
                    "three entries per vertex |"
                )
                index += per_shape
            else:
                rows.append(f"| {first} | embodiment | {name} |")
                index += 1
        return rows

    def _describe(self) -> str:
        md = self._kinder_env.metadata
        task_intro = self._oc_env.task_config.get("description", "")
        num_train = self.num_embodiments(TRAIN_SPLIT)
        rows = "\n".join(self._descriptor_rows())
        shapes = (
            _HULL_SHAPE_NOTES if self._shape_model == HULLS else _SPHERE_SHAPE_NOTES
        )
        testing = (
            _HULL_TESTING_NOTES if self._shape_model == HULLS else _SPHERE_TESTING_NOTES
        )
        return f"""# {self._env_id} (randomized robot embodiments)

{task_intro}

## Variant

{md.get('variant_specific_description', '')}

## Robot Embodiments

The robot is a mobile manipulator: a holonomic base carrying an arm with seven
revolute joints and a two-finger gripper. **The robot itself changes from one
`reset` to the next.** Each reset draws one robot from a pool of {num_train}
embodiments that share this joint layout but differ in:

- kinematics: link lengths and offsets, the arm's mounting position and height on
  the base, joint limits, joint zero positions and rotation directions;
- dynamics: link masses, joint friction and damping, servo stiffness, torque and
  speed limits, so the same command is tracked differently by different robots;
- gripper: its type (parallel linkage, sliding fingers, or a single moving jaw),
  finger length, opening width and grip force;
- base: footprint, height and mass.

`env.reset(seed=s)` picks the embodiment as a function of `s`, so a seed always
gives the same robot and scene. `env.reset(seed=s, options={{"embodiment": k}})`
pins embodiment `k` (0 to {num_train - 1}) instead. `info["embodiment"]` reports the
index after `reset` and `step`.

**Your program is evaluated on robots that are not in this pool.** They are drawn
from the same distribution, and their descriptor arrives in the observation in the
same format, so the program must derive everything robot-specific from the
observation rather than from embodiment indices or memorized values.

## Observation Space

{md.get('observation_space_description', '')}

The entries above are followed by a descriptor of the current robot (kinematics,
servos, link shapes, gripper type), constant within an episode:

| **Index** | **Object** | **Feature** |
| --- | --- | --- |
{rows}

Poses are a position `(px, py, pz)` in metres and a unit quaternion
`(qw, qx, qy, qz)`. Frame 0 is the base frame: its origin is on the floor at
`(pos_base_x, pos_base_y, 0)` and it is rotated about the world z axis by
`pos_base_rot`. Frame `i` is rigidly attached to the link moved by arm joint `i`.

- `joint{{i}}_p*`, `joint{{i}}_q*`: the pose of frame `i` in frame `i-1` when joint
  `i` is at zero.
- `joint{{i}}_a*`: the unit rotation axis of joint `i`, expressed in frame `i`.
  Joint angle `q_i` rotates frame `i` about this axis through its own origin.
- `joint{{i}}_lower`, `joint{{i}}_upper`: the joint limits in radians. Both are 0
  for a joint without limits.
- `tool_*`: the pose of the tool frame in frame 7. Its origin is the grasp point
  between the fingertips, its z axis points out of the gripper along the approach
  direction, and the fingers close along its y axis.
- `gripper_open_width`: the gap between the finger pads when fully open, in metres.
- `gripper_type`: 0 = parallel linkage (both fingertips swing on four-bar links),
  1 = two sliding fingers, 2 = a single moving jaw closing against a fixed one.
- `joint{{i}}_stiffness` (N·m/rad), `joint{{i}}_damping` (N·m·s/rad),
  `joint{{i}}_torque_limit` (N·m, 0 = unlimited) and `joint{{i}}_friction` (N·m of
  dry friction in the joint): the servo of arm joint `i`. See *Action Space*.
{shapes}
- `base_box{{k}}_*`: the mobile base (chassis, the arm's mounting post and, on
  most robots, a tall thin mast behind the arm) as up to {BASE_BOXES} axis-aligned
  boxes in frame 0, each with centre `(cx, cy, cz)` and half extents
  `(hx, hy, hz)`. A box with zero extents is unused.
- `collide_{{a}}_{{b}}`: 1 if the simulator generates contacts between shapes `a`
  and `b`, 0 if it ignores that pair (neighbouring links, and other pairs that
  differ per robot).

The arm's links collide with each other, with the base and with the scene. A
commanded configuration in which two shapes of a `collide` pair would intersect
cannot be reached: the arm stalls against itself on the way, and a joint
saturates its torque limit. This is common. In a uniformly random arm
configuration some pair is in collision almost half the time. To test a
{testing}
With `T(p, q)` the homogeneous transform of a pose and `R(a, angle)` a rotation
about axis `a`, the tool pose in the world is

```
T_world_tool = T_world_base
    * T(joint1_p, joint1_q) * R(joint1_a, q_1)
    * ...
    * T(joint7_p, joint7_q) * R(joint7_a, q_7)
    * T(tool_p, tool_q)
```

where `q_i` is `pos_arm_joint{{i}}` from the observation. This reproduces the
simulator's kinematics exactly. `pos_gripper` is the last commanded gripper value.

## Action Space

An 11-dimensional vector, applied for one control step of 0.1 s:

| **Index** | **Meaning** | **Range** |
| --- | --- | --- |
| 0-2 | base target offset `(dx, dy, dyaw)` in the world frame | [-0.1, 0.1] |
| 3-9 | arm joint target offsets for joints 1-7, in radians | [-0.1, 0.1] |
| 10 | gripper command, 0 = open, 1 = closed (absolute, not an offset) | [0, 1] |

At every step the base and each arm joint are servoed toward *the position
measured at the start of the step plus the offset*. Arm targets are clipped to the
joint limits. A zero offset re-targets wherever the joint currently is.

Each arm servo applies the torque
`stiffness * (target - position) - damping * velocity`, clipped to
`+/- torque_limit`, with the robot's own values from the descriptor. Because the
target is at most 0.1 rad from the measured position, a joint is driven with at
most `0.1 * stiffness` N·m at the start of a step, and it only moves when the
drive exceeds `friction` plus whatever load it carries. Stiff servos reach the
target well within a step; soft ones cover a fraction of the offset per step,
lag, and sag under load, and the stiffness varies by orders of magnitude between
robots and between joints of one robot. Closed-loop control on the observed
positions (`pos_base_*`, `pos_arm_joint*`) is needed to reach a configuration
accurately. The arm is gravity compensated on every robot.

## Reward

{md.get('reward_description', '')}
"""

    # ---- gymnasium API ----

    def _draw_embodiment(self, seed: int | None, options: dict[str, Any]) -> int:
        count = self.num_embodiments(self._split)
        pinned = options.get("embodiment")
        if pinned is not None:
            index = int(pinned)
            if not 0 <= index < count:
                raise ValueError(f"embodiment must be in [0, {count}), got {pinned!r}")
            return index
        if seed is None:
            return int(self._rng.integers(count))
        rng = np.random.default_rng([seed, _EMBODIMENT_STREAM])
        return int(rng.integers(count))

    def _load_embodiment(self, split: str, index: int) -> None:
        embodiment = self._pools[split][index]
        self._robot_env.set_embodiment(embodiment)
        self._descriptor = compute_descriptor(embodiment, self._shape_model)
        self._descriptor_index[self._descriptor.tobytes()] = (split, index)
        self._current = (split, index)

    def _info(self) -> dict[str, Any]:
        assert self._current is not None
        return {
            "embodiment": self._current[1],
            "embodiment_split": self._current[0],
        }

    def _observe(self, task_obs: NDArray[Any]) -> NDArray[Any]:
        assert self._descriptor is not None
        obs = np.concatenate([task_obs, self._descriptor]).astype(np.float32)
        self._current_obs = obs
        return obs

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[Any], dict[str, Any]]:
        options = dict(options or {})
        index = self._draw_embodiment(seed, options)
        options.pop("embodiment", None)
        self._load_embodiment(self._split, index)
        task_obs, info = self._kinder_env.reset(seed=seed, options=options or None)
        return self._observe(task_obs), {**info, **self._info()}

    def step(
        self, action: NDArray[Any]
    ) -> tuple[NDArray[Any], SupportsFloat, bool, bool, dict[str, Any]]:
        action = np.array(action, dtype=np.float32)
        task_obs, reward, terminated, truncated, info = self._kinder_env.step(action)
        return (
            self._observe(task_obs),
            reward,
            terminated,
            truncated,
            {**info, **self._info()},
        )

    def get_state(self) -> NDArray[Any]:
        assert self._current_obs is not None, "Must call reset()"
        return self._current_obs.copy()

    def _embodiment_of(self, descriptor: NDArray[np.float32]) -> tuple[str, int]:
        """Find which embodiment a state's descriptor belongs to."""
        key = descriptor.tobytes()
        if key not in self._descriptor_index:
            # Descriptors are cached on disk after their first computation, so
            # this scan is slow at most once per pool.
            for split in (self._split, *(s for s in self._pools if s != self._split)):
                for index, embodiment in enumerate(self._pools[split]):
                    other = compute_descriptor(embodiment, self._shape_model).tobytes()
                    self._descriptor_index.setdefault(other, (split, index))
                if key in self._descriptor_index:
                    break
        if key not in self._descriptor_index:
            raise ValueError("State does not belong to any configured embodiment")
        return self._descriptor_index[key]

    def set_state(self, state: NDArray[Any]) -> None:
        state = np.asarray(state, dtype=np.float32)
        task_obs = state[: self._task_obs_dim]
        target = self._embodiment_of(state[self._task_obs_dim :])
        if target != self._current:
            # The simulation holds one robot; rebuild it for the state's robot.
            self._load_embodiment(*target)
            self._kinder_env.reset()
        task_space: Any = self._kinder_env.observation_space
        self._oc_env._set_state(task_space.devectorize(task_obs))
        self._observe(task_space.vectorize(self._oc_env._get_state()))

    def render(self) -> RenderFrame | list[RenderFrame] | None:
        return self._kinder_env.render()  # type: ignore[no-untyped-call]

    def close(self) -> None:
        self._kinder_env.close()
