"""RLBench and COLOSSEUM keyframes from PerAct-style replay buffers.

A training transition pairs calibrated RGB-D views and an instruction with
the next keyframe action. Yaw and translation augmentation jointly transform
the points, camera extrinsics and target pose.
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import IterableDataset, get_worker_info

from statevla.utils.rotations import ROT_RESOLUTION, normalize_quaternion, quaternion_to_discrete_euler, quaternion_to_euler


def build_index(root: str, tasks: list[str], cache: str | None = None) -> dict[str, list[str]]:
    if cache and os.path.exists(cache):
        with open(cache) as handle:
            index = json.load(handle)
        if all(task in index for task in tasks):
            return {task: index[task] for task in tasks}
    index = {}
    for task in tasks:
        folder = os.path.join(root, task)
        files = sorted(f for f in os.listdir(folder) if f.endswith(".replay"))
        index[task] = files
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        tmp = f"{cache}.{os.getpid()}.tmp"
        with open(tmp, "w") as handle:
            json.dump(index, handle)
        os.replace(tmp, cache)
    return index


def se3_augment(pcd: np.ndarray, extr: np.ndarray, pose: np.ndarray, bounds: np.ndarray, xyz: np.ndarray,
                yaw_deg: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rigid workspace perturbation G = (R_G, t_G): yaw about the expert waypoint plus a translation.

    Points, camera extrinsics and the expert pose are transformed jointly; R_G is
    returned for callers that also transform the workspace frame.
    """
    position = pose[:3]
    yaw = np.deg2rad(rng.uniform(-yaw_deg, yaw_deg))
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    lo, hi = bounds[:3], bounds[3:]
    shift = rng.uniform(-1.0, 1.0, 3) * xyz * (hi - lo)
    new_position = np.clip(position + shift, lo, hi)
    trans = new_position - rot @ position
    pcd = np.einsum("ij,vjhw->vihw", rot.astype(np.float32), pcd.astype(np.float32), optimize=True)
    pcd = pcd + trans.astype(np.float32)[None, :, None, None]
    transform = np.eye(4)
    transform[:3, :3] = rot
    transform[:3, 3] = trans
    extr = transform[None] @ extr
    quat = (Rotation.from_matrix(rot) * Rotation.from_quat(pose[3:7])).as_quat()
    pose = np.concatenate([new_position, quat])
    return pcd.astype(np.float32), extr, pose, rot


class TerminalRecord(Exception):
    """Final observation with no next action. Exclude it from behavior cloning."""


class ReplayKeyframeDataset(IterableDataset):
    def __init__(self, root: str, tasks: list[str], cameras: list[str], bounds: list[float], aug_xyz: list[float],
                 aug_yaw: float, sample_mode: str = "task_uniform", seed: int = 0, rank: int = 0,
                 index_cache: str | None = None, augment: bool = True) -> None:
        super().__init__()
        self.root, self.tasks, self.cameras = root, list(tasks), list(cameras)
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.aug_xyz = np.asarray(aug_xyz, dtype=np.float64)
        self.aug_yaw, self.sample_mode = float(aug_yaw), sample_mode
        self.seed, self.rank, self.augment = seed, rank, augment
        self.index = build_index(root, self.tasks, index_cache)
        self.counts = np.array([len(self.index[t]) for t in self.tasks], dtype=np.float64)
        assert self.counts.min() > 0, "empty task folder"

    def __len__(self) -> int:
        return int(self.counts.sum())

    carry_frame = False  # data.aug_carry_frame, set by the training script

    def perturb(self, pcd: np.ndarray, extr: np.ndarray, pose: np.ndarray, rng: np.random.Generator) -> tuple:
        """Workspace perturbation of one sample -> (pcd, extr, pose, frame, orientation target).

        The orientation target is a pair: the three Euler bin indices and the same angles as continuous bin
        coordinates (the perturbed yaw falls anywhere inside a bin).
        """
        frame = np.eye(3)
        quat = normalize_quaternion(pose[3:7])
        if self.augment:
            pcd, extr, pose, rot_g = se3_augment(pcd, extr, pose, self.bounds, self.aug_xyz, self.aug_yaw, rng)
            if self.carry_frame:  # re-expression: the frame turns with the scene, the target read in it is unchanged
                frame = rot_g
            else:  # physical perturbation: fixed frame, the orientation target turns with the scene
                quat = normalize_quaternion(pose[3:7])
        rot = quaternion_to_discrete_euler(quat)
        rot_cont = ((quaternion_to_euler(quat) + 180.0) / ROT_RESOLUTION).astype(np.float32)
        return pcd, extr, pose, frame, (rot, rot_cont)

    def load(self, path: str, rng: np.random.Generator) -> dict:
        with open(path, "rb") as handle:
            d = pickle.load(handle)
        if int(np.asarray(d.get("terminal", 0)).reshape(-1)[0]) == -1:
            raise TerminalRecord(path)
        rgb = np.stack([d[f"{c}_rgb"] for c in self.cameras]).astype(np.uint8)
        pcd = np.stack([d[f"{c}_point_cloud"] for c in self.cameras]).astype(np.float32)
        extr = np.stack([d[f"{c}_camera_extrinsics"] for c in self.cameras]).astype(np.float64)
        intr = np.stack([d[f"{c}_camera_intrinsics"] for c in self.cameras]).astype(np.float64)
        pose = np.asarray(d["gripper_pose"], dtype=np.float64)[:7]
        pcd, extr, pose, frame, (rot, rot_cont) = self.perturb(pcd, extr, pose, rng)
        quat = normalize_quaternion(pose[3:7])
        lang = d["lang_goal"]
        while isinstance(lang, (list, tuple, np.ndarray)):
            lang = lang[0]
        return {
            "rgb": torch.from_numpy(rgb),
            "pcd": torch.from_numpy(pcd),
            "extrinsics": torch.from_numpy(extr.astype(np.float32)),
            "intrinsics": torch.from_numpy(intr.astype(np.float32)),
            "frame": torch.from_numpy(frame.astype(np.float32)),
            "trans": torch.from_numpy(pose[:3].astype(np.float32)),
            "quat": torch.from_numpy(quat.astype(np.float32)),
            "rot": torch.from_numpy(rot.astype(np.int64)),
            "rot_cont": torch.from_numpy(rot_cont),
            "grip": torch.tensor(int(np.asarray(d["rot_grip_action_indicies"]).reshape(-1)[-1]), dtype=torch.long),
            "collision": torch.tensor(int(np.asarray(d["ignore_collisions"]).reshape(-1)[0]), dtype=torch.long),
            "instruction": str(lang),
            "task": os.path.basename(os.path.dirname(path)),
        }

    def __iter__(self):
        info = get_worker_info()
        worker = info.id if info is not None else 0
        rng = np.random.default_rng([self.seed, self.rank, worker])
        probs = self.counts / self.counts.sum()
        while True:
            if self.sample_mode == "task_uniform":
                t = int(rng.integers(len(self.tasks)))
            else:
                t = int(rng.choice(len(self.tasks), p=probs))
            task = self.tasks[t]
            files = self.index[task]
            path = os.path.join(self.root, task, files[int(rng.integers(len(files)))])
            try:
                yield self.load(path, rng)
            except TerminalRecord:
                continue
            except Exception as error:  # corrupted / partially written sample
                print(f"[dataset] skipping {path}: {error!r}", flush=True)
                continue


def collate(samples: list[dict]) -> dict:
    out: dict = {}
    for key in samples[0]:
        values = [s[key] for s in samples]
        out[key] = torch.stack(values) if isinstance(values[0], torch.Tensor) else values
    return out


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
