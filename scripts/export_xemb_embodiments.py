"""Export a pool of randomized robot embodiments from an xemb-vla checkout.

xemb-vla (``molmo_spaces``) draws robots from a distribution fitted on real arms and
builds each one into a MuJoCo model. This script draws mobile robots of the Kinova
Gen3 kinematic design (seven revolute joints on a TidyBot++-style holonomic base) and
writes them as a self-contained pool that
:class:`robocode.environments.embodiment_randomized_env.EmbodimentRandomizedTidyBot3DEnv`
loads without xemb-vla installed::

    <out>/manifest.json            pool identity and one entry per robot
    <out>/meshes/<sha16>_<name>    content-addressed meshes, shared across robots
    <out>/robots/<slot>/model.xml  MJCF with mesh paths relative to this file
    <out>/robots/<slot>/params.json

A robot is identified by ``(population, root seed, slot)``. Pools drawn with different
root seeds share no robot, which is how the held-out test pool is kept disjoint from
the training pool.

Run it with the xemb-vla interpreter, from anywhere::

    /path/to/xemb-vla/.venv/bin/python scripts/export_xemb_embodiments.py \
        --xemb-root /path/to/xemb-vla --out assets/embodiments/xemb_gen3/train \
        --root-seed 2026112501 --count 100

Slots are tried in increasing order and the first ``--count`` that the generator
accepts are kept, so a pool is a deterministic function of its arguments. Each robot
is built in its own process: a build peaks at several GB and takes about a minute.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

POPULATION = "20261105_pop50_next_gen3_vb"
DATASET_NAME = "robocode_export"


def _build_robot(job: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    """Build one slot's robot in a fresh process; return its manifest entry."""
    slot, args = job
    out = Path(args["out"])
    # Imported here: the float pinning must precede numpy, and each build runs in
    # its own short-lived process.
    # pylint: disable=import-outside-toplevel,import-error
    from molmo_spaces.robots.unified.population import float_env

    float_env.pin()
    from types import SimpleNamespace

    from molmo_spaces.data_generation.collection.online_embodiment import (
        unified_source,
        xemb_candidate_ids,
    )
    from molmo_spaces.robots.unified.population.configs import NEXT_MOBILE_MOUNT

    # pylint: enable=import-outside-toplevel,import-error

    start = time.time()
    source = unified_source.OERUnifiedManifoldSource(
        mode="population",
        population=args["population"],
        population_sha256=unified_source.population_file_sha256(args["population"]),
        population_root_seed=args["root_seed"],
        max_draw_attempts=8,
        arm_reach="convention_free_v1",
        mount=unified_source.OERMobileMount(level="L5", **NEXT_MOBILE_MOUNT),
    )
    config = SimpleNamespace(
        unified_manifold_source=source,
        root_seed=args["root_seed"],
        robot_dataset_name=DATASET_NAME,
    )
    candidate = xemb_candidate_ids.POPULATION_PHYSICAL_BASE + slot
    scratch = out / ".scratch"
    artifact = unified_source.generate_unified_manifold_candidate(
        config, candidate, scratch
    )
    entry: dict[str, Any] = {
        "slot": slot,
        "valid": bool(artifact.valid),
        "build_seconds": round(time.time() - start, 1),
    }
    if not artifact.valid:
        entry["failure_stage"] = artifact.failure_stage
        entry["failure_reason"] = artifact.failure_reason
        return entry

    built = scratch / f"{DATASET_NAME}_{candidate:06d}"
    params = json.loads((built / "params.json").read_text(encoding="utf-8"))
    mechanism = params["runtime_interface"]["gripper_mechanism"]
    entry["gripper"] = params["oer_gripper"]["key"]
    entry["gripper_mechanism"] = mechanism
    allowed = args["gripper_mechanisms"]
    if allowed and mechanism not in allowed:
        entry["valid"] = False
        entry["failure_stage"] = "export_filter"
        entry["failure_reason"] = f"gripper mechanism {mechanism} not requested"
        shutil.rmtree(built)
        return entry

    robot_dir = out / "robots" / f"{slot:06d}"
    robot_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = out / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(built / "model.xml")
    for element in tree.iter():
        file_attr = element.get("file")
        if file_attr is None:
            continue
        src = Path(file_attr)
        dst = meshes_dir / src.name
        if not dst.exists():
            # Content-addressed names: a concurrent writer produces the same bytes.
            tmp = dst.with_name(f".{os.getpid()}_{dst.name}")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        element.set("file", f"../../meshes/{src.name}")
    tree.write(robot_dir / "model.xml", encoding="unicode")
    shutil.copyfile(built / "params.json", robot_dir / "params.json")
    shutil.rmtree(built)
    entry["dir"] = f"robots/{slot:06d}"
    return entry


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--xemb-root", required=True, help="xemb-vla checkout")
    parser.add_argument("--out", required=True, help="Pool directory to write")
    parser.add_argument("--root-seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True, help="Robots to keep")
    parser.add_argument("--population", default=POPULATION)
    parser.add_argument("--first-slot", type=int, default=0)
    parser.add_argument(
        "--max-slots", type=int, default=None, help="Default: 4 x count"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--gripper-mechanisms",
        nargs="*",
        default=[],
        help="Keep only these gripper mechanisms (default: all)",
    )
    return parser.parse_args()


def main() -> None:
    """Draw slots in order until enough robots are accepted, then write the pool."""
    args = _parse_args()
    xemb_root = Path(args.xemb_root).resolve()
    out = Path(args.out).resolve()
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already holds a pool; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    # The generator stages every mesh under the artifact root; keep that inside the
    # pool's scratch so the export never writes to a shared artifact store.
    os.environ["MLSPACES_ARTIFACT_ROOT"] = str(out / ".scratch" / "artifact")
    sys.path.insert(0, str(xemb_root))
    os.chdir(xemb_root)

    max_slots = args.max_slots or 4 * args.count
    job_args = {
        "out": str(out),
        "population": args.population,
        "root_seed": args.root_seed,
        "gripper_mechanisms": list(args.gripper_mechanisms),
    }
    jobs = [
        (slot, job_args) for slot in range(args.first_slot, args.first_slot + max_slots)
    ]
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers, maxtasksperchild=1) as pool:
        for entry in pool.imap(_build_robot, jobs):
            if entry["valid"] and len(kept) < args.count:
                kept.append(entry)
            elif entry["valid"]:
                # Built by a worker running ahead of the ordered cut-off.
                shutil.rmtree(out / entry["dir"])
            else:
                rejected.append(entry)
            print(
                f"slot {entry['slot']}: valid={entry['valid']} "
                f"({entry['build_seconds']}s) kept={len(kept)}/{args.count} "
                f"{entry.get('failure_reason') or ''}",
                flush=True,
            )
            if len(kept) >= args.count:
                pool.terminate()
                break

    shutil.rmtree(out / ".scratch", ignore_errors=True)
    kept_dirs = {entry["dir"] for entry in kept}
    for robot_dir in (out / "robots").iterdir():
        if f"robots/{robot_dir.name}" not in kept_dirs:
            shutil.rmtree(robot_dir)
    referenced = set()
    for entry in kept:
        for element in ET.parse(out / entry["dir"] / "model.xml").iter():
            if element.get("file") is not None:
                referenced.add(Path(element.get("file", "")).name)
    for mesh in (out / "meshes").iterdir():
        if mesh.name not in referenced:
            mesh.unlink()

    if len(kept) < args.count:
        print(f"WARNING: only {len(kept)} of {args.count} robots accepted")
    manifest = {
        "schema": "robocode_xemb_embodiment_pool_v1",
        "population": args.population,
        "root_seed": args.root_seed,
        "mount": "L5 NEXT_MOBILE_MOUNT",
        "first_slot": args.first_slot,
        "gripper_mechanisms": list(args.gripper_mechanisms),
        "embodiments": [
            {k: v for k, v in entry.items() if k not in ("valid", "build_seconds")}
            for entry in kept
        ],
        "rejected": rejected,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(kept)} robots to {out}")


if __name__ == "__main__":
    main()
