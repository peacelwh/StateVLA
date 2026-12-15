"""Build metadata for calibrated RLBench and COLOSSEUM keyframes.

Each task gets an _meta.npz index. skip.json identifies terminal records,
duplicate keyframes and observations close to their target pose. relabel.json
maps eligible near-arrival records to the following target. stage.json stores
the number of keyframe actions before each action. The compact loader uses
these three lists together.

    python -m tools.replay_meta --replay <buffer> --out <dataset>
    python -m tools.replay_meta --out <dataset> --from-meta
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np


def read(path: str) -> tuple:
    with open(path, "rb") as handle:
        d = pickle.load(handle)

    def scalar(key: str, default: float = -1) -> float:
        value = np.asarray(d.get(key, default)).reshape(-1)
        return float(value[0]) if value.size else float(default)

    terminal = scalar("terminal", 0)
    low = np.asarray(d["low_dim_state"], dtype=np.float64).reshape(-1)
    return (int(os.path.splitext(os.path.basename(path))[0]), int(terminal == -1), int(scalar("episode_idx")),
            int(scalar("keypoint_idx")), scalar("keypoint_frame"), scalar("next_keypoint_frame"), scalar("sample_frame"),
            float(low[0]), np.asarray(d["gripper_pose"], dtype=np.float64).reshape(-1)[:7],
            np.asarray(d["wrist_camera_extrinsics"], dtype=np.float64).reshape(4, 4),
            int(np.asarray(d["rot_grip_action_indicies"]).reshape(-1)[-1]))


EE_OFFSET = np.array([-0.002, -0.04179, 0.09608])  # tool centre point in the wrist-camera frame
EE_ROT_OFFSET = [0.030843, 0.030843, 0.706434, -0.706434]  # gripper orientation = R_wrist * this (xyzw)


def skipped_records(meta, near: float, near_angle: float, duplicate: float = 0.005, duplicate_angle: float = 5.0) -> dict:
    """Boolean masks of the three kinds of skipped records, from the fields of ``_meta.npz``."""
    from scipy.spatial.transform import Rotation

    terminal, target, wrist = meta["terminal"].astype(bool), meta["target"], meta["wrist"]
    first = np.zeros(len(terminal), bool)  # first transition of a chain: observation at an arbitrary frame
    first[0] = True
    first[1:] = terminal[:-1]
    first &= ~terminal
    keyframe = ~first & ~terminal  # observation at a keyframe
    position = wrist[:, :3, 3] + np.einsum("nij,j->ni", wrist[:, :3, :3], EE_OFFSET)
    rotation = Rotation.from_matrix(wrist[:, :3, :3]) * Rotation.from_quat(EE_ROT_OFFSET)
    distance = np.linalg.norm(position - target[:, :3], axis=1)
    angle = np.degrees((rotation.inv() * Rotation.from_quat(target[:, 3:7])).magnitude())
    same_grip = (meta["gripper_open"] > 0.5) == (meta["grip"] > 0.5)
    return {"terminal": terminal,
            "near_arrival": first & same_grip & (distance < near) & (angle < near_angle),
            "duplicate": keyframe & same_grip & (distance < duplicate) & (angle < duplicate_angle)}


def relabelled_records(meta, near: float, near_angle: float) -> dict[int, int]:
    """Near-arrival records that can be trained as "you are (almost) there, go on": {record idx: idx of the label}.

    A near-arrival record shows the gripper next to keyframe k with the gripper state of k.  Closed loop, this is what
    the policy sees after it has executed its own, slightly wrong, estimate of k; the demonstrations only ever show
    the exact pose there.  The record is given the label of the next transition of its chain (keyframe k+1) when that
    keyframe is a real move from the current pose (not near it as well); otherwise it stays skipped.
    """
    from scipy.spatial.transform import Rotation

    kinds = skipped_records(meta, near, near_angle)
    terminal, target, wrist = kinds["terminal"], meta["target"], meta["wrist"]
    position = wrist[:, :3, 3] + np.einsum("nij,j->ni", wrist[:, :3, :3], EE_OFFSET)
    rotation = Rotation.from_matrix(wrist[:, :3, :3]) * Rotation.from_quat(EE_ROT_OFFSET)
    source = np.where(kinds["near_arrival"])[0]
    source = source[source + 1 < len(terminal)]
    source = source[~terminal[source + 1]]  # the chain goes on after keyframe k
    nxt = source + 1
    distance = np.linalg.norm(position[source] - target[nxt, :3], axis=1)
    angle = np.degrees((rotation[source].inv() * Rotation.from_quat(target[nxt, 3:7])).magnitude())
    same_grip = (meta["gripper_open"][source] > 0.5) == (meta["grip"][nxt] > 0.5)
    move = ~(same_grip & (distance < near) & (angle < near_angle))
    same_episode = meta["episode"][source] == meta["episode"][nxt]
    use = move & same_episode
    return {int(i): int(j) for i, j in zip(meta["idx"][source[use]], meta["idx"][nxt[use]])}


def stage_index(meta, near: float, near_angle: float, duplicate: float = 0.005, duplicate_angle: float = 5.0) -> np.ndarray:
    """Number of keyframe actions executed before the action of every record (-1 for terminal records).

    This is what a step counter shows at test time when the policy follows the demonstration with the transitions
    it is trained on: a keyframe that repeats its predecessor (a pause, never trained) and a first keyframe that
    coincides with the start pose (trained as "go on" or skipped) are not counted.
    """
    from scipy.spatial.transform import Rotation

    terminal = meta["terminal"].astype(bool)
    episode, kidx = meta["episode"], meta["keypoint_idx"]
    target, grip, wrist = meta["target"], meta["grip"] > 0.5, meta["wrist"]
    stage = np.full(len(terminal), -1, dtype=np.int64)
    valid = np.where(~terminal)[0]
    order = valid[np.argsort(episode[valid], kind="stable")]
    bounds = np.flatnonzero(np.diff(episode[order])) + 1
    for rows in np.split(order, bounds):
        if len(rows) == 0:
            continue
        ks = kidx[rows].astype(np.int64)
        count = int(ks.max()) + 1
        rep = np.full(count, -1, dtype=np.int64)  # one record per keyframe (its label is the keyframe)
        rep[ks[::-1]] = rows[::-1]
        assert (rep >= 0).all(), "episode with a missing keyframe"
        executed = np.ones(count, dtype=bool)
        start = rows[np.argmin(meta["sample_frame"][rows] + 1e6 * (ks != 0))]  # earliest observation of the episode
        p0 = wrist[start, :3, 3] + wrist[start, :3, :3] @ EE_OFFSET
        r0 = Rotation.from_matrix(wrist[start, :3, :3]) * Rotation.from_quat(EE_ROT_OFFSET)
        t0 = target[rep[0]]
        angle0 = np.degrees((r0.inv() * Rotation.from_quat(t0[3:7])).magnitude())
        if (meta["gripper_open"][start] > 0.5) == grip[rep[0]] and np.linalg.norm(p0 - t0[:3]) < near and angle0 < near_angle:
            executed[0] = False
        for k in range(1, count):
            a, b = target[rep[k - 1]], target[rep[k]]
            angle = np.degrees((Rotation.from_quat(a[3:7]).inv() * Rotation.from_quat(b[3:7])).magnitude())
            if grip[rep[k - 1]] == grip[rep[k]] and np.linalg.norm(a[:3] - b[:3]) < duplicate and angle < duplicate_angle:
                executed[k] = False
        before = np.concatenate([[0], np.cumsum(executed)[:-1]])
        stage[rows] = before[ks]
    return stage


def write_skip(out: str, tasks: list[str], near: float, near_angle: float, suffix: str = "") -> None:
    skip, relabel, stages, total = {}, {}, {}, np.zeros(5, dtype=np.int64)
    for task in tasks:
        meta = np.load(os.path.join(out, task, "_meta.npz"))
        kinds = skipped_records(meta, near, near_angle)
        drop = kinds["terminal"] | kinds["near_arrival"] | kinds["duplicate"]
        skip[task] = meta["idx"][drop].tolist()
        relabel[task] = relabelled_records(meta, near, near_angle)
        stage = stage_index(meta, near, near_angle)
        stages[task] = {int(i): int(v) for i, v in zip(meta["idx"], stage) if v >= 0}
        counts = np.array([len(drop), kinds["terminal"].sum(), kinds["near_arrival"].sum(), kinds["duplicate"].sum(),
                           len(relabel[task])])
        total += counts
        kept = counts[0] - int(drop.sum())
        print(f"[skip] {task:<30} records {counts[0]:>6}  terminal {counts[1]:>6}  near-arrival {counts[2]:>5}  "
              f"duplicate {counts[3]:>5}  training transitions {kept:>6}  (+{counts[4]} near-arrival relabelled "
              f"with data.relabel_near)", flush=True)
    print(f"[skip] TOTAL records {total[0]}  terminal {total[1]}  near-arrival {total[2]}  duplicate {total[3]}  "
          f"relabelled near-arrival {total[4]}")
    for name, content in ((f"skip{suffix}.json", skip), (f"relabel{suffix}.json", relabel), (f"stage{suffix}.json", stages)):
        tmp = os.path.join(out, name + ".tmp")
        with open(tmp, "w") as handle:
            json.dump(content, handle)
        os.replace(tmp, os.path.join(out, name))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--from-meta", action="store_true", help="rebuild skip, relabel and stage lists from _meta.npz")
    parser.add_argument("--near", type=float, default=0.10, help="near-arrival distance [m] (0 keeps these records)")
    parser.add_argument("--near-angle", type=float, default=20.0)
    parser.add_argument("--suffix", default="", help="write skip<suffix>.json / relabel<suffix>.json / stage<suffix>.json "
                        "(a second set of lists next to the default one, see data.list_suffix)")
    args = parser.parse_args()
    if args.from_meta:
        tasks = args.tasks or sorted(t for t in os.listdir(args.out) if os.path.exists(os.path.join(args.out, t, "_meta.npz")))
        write_skip(args.out, tasks, args.near, args.near_angle, args.suffix)
        return
    tasks = args.tasks or sorted(t for t in os.listdir(args.replay) if os.path.isdir(os.path.join(args.replay, t)))
    skip_path = os.path.join(args.out, "skip.json")
    skip = json.load(open(skip_path)) if os.path.exists(skip_path) else {}
    with Pool(args.workers) as pool:
        for task in tasks:
            folder = os.path.join(args.replay, task)
            files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".replay")]
            rows = sorted(pool.imap_unordered(read, files, chunksize=64), key=lambda r: r[0])
            idx = np.array([r[0] for r in rows])
            terminal = np.array([r[1] for r in rows], dtype=bool)
            os.makedirs(os.path.join(args.out, task), exist_ok=True)
            np.savez(os.path.join(args.out, task, "_meta.npz"), idx=idx, terminal=terminal,
                     episode=np.array([r[2] for r in rows]), keypoint_idx=np.array([r[3] for r in rows]),
                     keypoint_frame=np.array([r[4] for r in rows]), next_keypoint_frame=np.array([r[5] for r in rows]),
                     sample_frame=np.array([r[6] for r in rows]), gripper_open=np.array([r[7] for r in rows]),
                     target=np.stack([r[8] for r in rows]), wrist=np.stack([r[9] for r in rows]),
                     grip=np.array([r[10] for r in rows]))
            skip[task] = idx[terminal].tolist()
            print(f"[meta] {task}: {len(rows)} records, {int(terminal.sum())} terminal ({terminal.mean() * 100:.1f}%)", flush=True)
            tmp = skip_path + ".tmp"
            with open(tmp, "w") as handle:
                json.dump(skip, handle)
            os.replace(tmp, skip_path)
    write_skip(args.out, tasks, args.near, args.near_angle)  # terminal + near-arrival + duplicate keyframes


if __name__ == "__main__":
    main()
