"""Converts PerAct-style ``*.replay`` keyframes into compact calibrated samples.

A compact sample keeps what the policy consumes: the RGB views, metric depth,
camera intrinsics / extrinsics, the instruction and the next-keyframe action.
The loader reconstructs point maps with calibrated unprojection (Eq. 4).
"""
from __future__ import annotations

import argparse
import os
import pickle
from multiprocessing import Pool

import numpy as np

from statevla.geometry.calibration import point_map_from_depth

CAMERAS = ["front", "left_shoulder", "right_shoulder", "wrist"]


def convert(job: tuple[str, str]) -> tuple[int, float]:
    src, dst = job
    if os.path.exists(dst):
        return 0, 0.0
    with open(src, "rb") as handle:
        d = pickle.load(handle)
    rgb = np.stack([d[f"{c}_rgb"] for c in CAMERAS]).astype(np.uint8)
    depth = np.stack([np.asarray(d[f"{c}_depth"]).reshape(rgb.shape[-2:]) for c in CAMERAS]).astype(np.float64)
    extr = np.stack([d[f"{c}_camera_extrinsics"] for c in CAMERAS]).astype(np.float64)
    intr = np.stack([d[f"{c}_camera_intrinsics"] for c in CAMERAS]).astype(np.float64)
    err = 0.0
    for v, c in enumerate(CAMERAS):
        rebuilt = point_map_from_depth(depth[v], intr[v], extr[v]).transpose(2, 0, 1)
        err = max(err, float(np.abs(rebuilt - d[f"{c}_point_cloud"]).max()))
    lang = d["lang_goal"]
    while isinstance(lang, (list, tuple, np.ndarray)):
        lang = lang[0]
    tmp = f"{dst}.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        tmp,
        rgb=rgb,
        depth=depth.astype(np.float32),
        intrinsics=intr,
        extrinsics=extr,
        gripper_pose=np.asarray(d["gripper_pose"], dtype=np.float64)[:7],
        grip=np.int64(np.asarray(d["rot_grip_action_indicies"]).reshape(-1)[-1]),
        collision=np.int64(np.asarray(d["ignore_collisions"]).reshape(-1)[0]),
        instruction=np.str_(str(lang)),
    )
    os.replace(tmp, dst)
    return 1, err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="replay buffer root with <task>/<i>.replay")
    parser.add_argument("--dst", required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--tasks", type=str, default=None)
    args = parser.parse_args()
    tasks = args.tasks.split(",") if args.tasks else sorted(
        t for t in os.listdir(args.src) if os.path.isdir(os.path.join(args.src, t))
    )
    for task in tasks:
        os.makedirs(os.path.join(args.dst, task), exist_ok=True)
        files = sorted(f for f in os.listdir(os.path.join(args.src, task)) if f.endswith(".replay"))
        jobs = [(os.path.join(args.src, task, f), os.path.join(args.dst, task, f.replace(".replay", ".npz"))) for f in files]
        done, worst = 0, 0.0
        with Pool(args.workers) as pool:
            for n, err in pool.imap_unordered(convert, jobs, chunksize=64):
                done += n
                worst = max(worst, err)
        print(f"{task}: {len(jobs)} samples ({done} new), max point reconstruction error {worst * 1000:.4f} mm", flush=True)


if __name__ == "__main__":
    main()
