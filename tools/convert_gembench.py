"""Converts GemBench keystep LMDBs into compact calibrated keyframe samples.

Every sample stores the RGB views, metric depth maps and the camera parameters
recovered from the stored point maps (``statevla.geometry.calibration``), plus
the next-keyframe action.  Only the key frames of every trajectory are used.
"""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from statevla.geometry.calibration import calibrate_from_point_map, depth_from_point_map, point_map_from_depth


def convert_taskvar(job: tuple[str, str, str, int]) -> dict:
    src, dst, taskvar, limit = job
    import lmdb
    import msgpack
    import msgpack_numpy

    msgpack_numpy.patch()
    out_dir = os.path.join(dst, taskvar)
    os.makedirs(out_dir, exist_ok=True)
    env = lmdb.open(os.path.join(src, taskvar), readonly=True, lock=False, meminit=False)
    count, worst_px, worst_mm, episodes = 0, 0.0, 0.0, 0
    with env.begin() as txn:
        for key, value in txn.cursor():
            if episodes >= limit:
                break
            episode = msgpack.unpackb(value)
            name = key.decode()
            steps = len(episode["key_frameids"])
            episodes += 1
            for i in range(steps - 1):
                path = os.path.join(out_dir, f"{name}_{i}.npz")
                rgb = np.asarray(episode["rgb"][i], dtype=np.uint8)
                pc = np.asarray(episode["pc"][i], dtype=np.float64)
                intr, extr, depth = [], [], []
                for cam in range(pc.shape[0]):
                    k, e, res = calibrate_from_point_map(pc[cam])
                    d = depth_from_point_map(pc[cam], e)
                    err = np.abs(point_map_from_depth(d, k, e) - pc[cam]).max() * 1000
                    worst_px, worst_mm = max(worst_px, res), max(worst_mm, err)
                    intr.append(k), extr.append(e), depth.append(d.astype(np.float32))
                np.savez_compressed(
                    path,
                    rgb=rgb,
                    depth=np.stack(depth),
                    intrinsics=np.stack(intr).astype(np.float32),
                    extrinsics=np.stack(extr).astype(np.float32),
                    action=np.asarray(episode["action"][i + 1], dtype=np.float32),
                    current=np.asarray(episode["action"][i], dtype=np.float32),
                    step=np.int32(i),
                    num_steps=np.int32(steps),
                )
                count += 1
    return {"taskvar": taskvar, "samples": count, "episodes": episodes, "max_px": worst_px, "max_mm": worst_mm}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help=".../keysteps_bbox/seed0")
    parser.add_argument("--dst", required=True)
    parser.add_argument("--instructions", required=True, help="taskvars_instructions_new.json")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=100000, help="episodes per task variation")
    parser.add_argument("--taskvars", type=str, default=None)
    args = parser.parse_args()
    taskvars = sorted(os.listdir(args.src)) if args.taskvars is None else args.taskvars.split(",")
    os.makedirs(args.dst, exist_ok=True)
    with open(args.instructions) as handle:
        instructions = json.load(handle)
    with open(os.path.join(args.dst, "instructions.json"), "w") as handle:
        json.dump(instructions, handle)
    jobs = [(args.src, args.dst, tv, args.limit) for tv in taskvars]
    with Pool(min(args.workers, len(jobs))) as pool:
        for result in pool.imap_unordered(convert_taskvar, jobs):
            print(result, flush=True)


if __name__ == "__main__":
    main()
