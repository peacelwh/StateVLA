"""Calibrated keyframes for GemBench and compact RLBench/COLOSSEUM replay.

Unproject depth using Eq. (4) before spatial augmentation. GemBench uses
demonstration keyframes without the keyframe step input.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from sim.dataset import ReplayKeyframeDataset, se3_augment
from statevla.geometry.calibration import canonical_camera, point_map_from_depth
from statevla.utils.rotations import normalize_quaternion, quaternion_to_discrete_euler


class GemBenchKeyframeDataset(ReplayKeyframeDataset):
    def __init__(self, root: str, bounds: list[float], aug_xyz: list[float], aug_yaw: float,
                 sample_mode: str = "transition_uniform", seed: int = 0, rank: int = 0, augment: bool = True,
                 taskvars: list[str] | None = None) -> None:
        torch.utils.data.IterableDataset.__init__(self)
        self.root = root
        with open(os.path.join(root, "instructions.json")) as handle:
            self.instructions = json.load(handle)
        self.tasks = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        if taskvars is not None:
            self.tasks = [t for t in self.tasks if t in taskvars]
        self.index = {t: sorted(f for f in os.listdir(os.path.join(root, t)) if f.endswith(".npz")) for t in self.tasks}
        self.counts = np.array([len(self.index[t]) for t in self.tasks], dtype=np.float64)
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.aug_xyz = np.asarray(aug_xyz, dtype=np.float64)
        self.aug_yaw, self.sample_mode = float(aug_yaw), sample_mode
        self.seed, self.rank, self.augment = seed, rank, augment
        self.cameras = None

    def load(self, path: str, rng: np.random.Generator) -> dict:
        d = np.load(path)
        rgb = np.ascontiguousarray(d["rgb"].transpose(0, 3, 1, 2))
        intr, extr = d["intrinsics"].astype(np.float64), d["extrinsics"].astype(np.float64)
        # samples converted before the camera frame was made canonical carry either sign of the image axes
        fixed = [canonical_camera(intr[v], extr[v]) for v in range(intr.shape[0])]
        intr, extr = np.stack([f[0] for f in fixed]), np.stack([f[1] for f in fixed])
        pcd = np.stack([point_map_from_depth(d["depth"][v].astype(np.float64), intr[v], extr[v]) for v in range(rgb.shape[0])])
        pcd = np.ascontiguousarray(pcd.transpose(0, 3, 1, 2)).astype(np.float32)
        action = d["action"].astype(np.float64)
        pcd, extr, pose, frame, (rot, rot_cont) = self.perturb(pcd, extr, action[:7], rng)
        quat = normalize_quaternion(pose[3:7])
        taskvar = os.path.basename(os.path.dirname(path))
        choices = self.instructions[taskvar]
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
            "grip": torch.tensor(int(round(float(action[7]))), dtype=torch.long),
            "collision": torch.tensor(1, dtype=torch.long),
            "instruction": str(choices[int(rng.integers(len(choices)))]),
            "task": taskvar,
        }


class CompactKeyframeDataset(ReplayKeyframeDataset):
    """RLBench / COLOSSEUM keyframes converted with ``tools/convert_replay.py``."""

    def __init__(self, root: str, tasks: list[str], bounds: list[float], aug_xyz: list[float], aug_yaw: float,
                 sample_mode: str = "task_uniform", seed: int = 0, rank: int = 0, augment: bool = True,
                 relabel_near: bool = False, stage: bool = False, stage_jitter: tuple = (0.0, 0.0),
                 list_suffix: str = "", pair_near: float = 0.0, near_share: float = 0.0,
                 near_cap: float = 5.0) -> None:
        torch.utils.data.IterableDataset.__init__(self)
        self.root, self.tasks = root, list(tasks)
        # near-arrival pairs: the same observation as "action k not executed yet" (own label, own counter) and
        # as "executed: go on" (label and counter of the next keyframe); only the counter separates the two
        self.pair_near, self.near_share = float(pair_near), float(near_share)
        assert not (self.pair_near > 0 and not (relabel_near and stage)), "data.pair_near needs relabel_near and the step counter"
        self.index = {t: sorted(f for f in os.listdir(os.path.join(root, t)) if f.endswith(".npz") and f[0] != "_")
                      for t in self.tasks}
        # near-arrival records trained with the label of the following keyframe ("almost there: go on") instead of
        # being skipped: {task: {file: file that holds the label}}, see tools/replay_meta.py
        self.relabel: dict[str, dict[str, str]] = {t: {} for t in self.tasks}
        if relabel_near:
            with open(os.path.join(root, f"relabel{list_suffix}.json")) as handle:
                relabel = json.load(handle)
            present = {t: set(self.index[t]) for t in self.tasks}
            self.relabel = {t: {f"{i}.npz": f"{j}.npz" for i, j in relabel[t].items()
                                if f"{i}.npz" in present[t] and f"{j}.npz" in present[t]} for t in self.tasks}
        # step counter of every record (keyframe actions executed before its action), see tools/replay_meta.py
        self.stage: dict[str, dict[str, int]] | None = None
        self.stage_jitter = (float(stage_jitter[0]), float(stage_jitter[1]))
        if stage:
            with open(os.path.join(root, f"stage{list_suffix}.json")) as handle:
                stages = json.load(handle)
            self.stage = {t: {f"{i}.npz": int(v) for i, v in stages[t].items()} for t in self.tasks}
        # Exclude terminal and duplicate records. Keep eligible relabeled pairs.
        skip_path = os.path.join(root, f"skip{list_suffix}.json")
        if os.path.exists(skip_path):
            with open(skip_path) as handle:
                skip = json.load(handle)
            missing = [t for t in self.tasks if t not in skip]
            assert not missing, f"{skip_path} has no entry for {missing}"
            before = sum(len(v) for v in self.index.values())
            for t in self.tasks:
                drop = {f"{i}.npz" for i in skip[t]} - set(self.relabel[t])
                self.index[t] = [f for f in self.index[t] if f not in drop]
            if rank == 0:
                after = sum(len(v) for v in self.index.values())
                print(f"[dataset] {before - after} terminal / excluded records skipped, {after} training transitions", flush=True)
                if relabel_near:
                    print(f"[dataset] of these, {sum(len(v) for v in self.relabel.values())} near-arrival records carry "
                          f"the label of the following keyframe", flush=True)
                if self.pair_near > 0:
                    print(f"[dataset] near-arrival pairs: own keyframe + own counter with probability {self.pair_near:g}, "
                          f"else next keyframe + its counter; {self.near_share:g} of the samples of a task are "
                          f"near-arrival records (lists '{list_suffix}')", flush=True)
        else:
            raise FileNotFoundError(f"{skip_path} not found: create it with tools/replay_meta.py")
        self.counts = np.array([len(self.index[t]) for t in self.tasks], dtype=np.float64)
        assert self.counts.min() > 0, "empty task folder"
        self.near_files = {t: sorted(self.relabel[t]) for t in self.tasks}  # relabelled near-arrival records
        # share of a task's samples drawn from them: near_share, but a record is drawn at most near_cap times as
        # often as under uniform sampling (a task with three such records must not spend a tenth of its samples on them)
        self.near_prob = {t: min(self.near_share, float(near_cap) * len(self.near_files[t]) / max(len(self.index[t]), 1))
                          for t in self.tasks}
        if self.near_share > 0 and rank == 0:
            capped = {t: round(p, 4) for t, p in self.near_prob.items() if p < self.near_share}
            print(f"[dataset] near-arrival share limited to {near_cap:g}x the natural share for: {capped}", flush=True)
        # of these, the records whose own keyframe is an action of its own (the counter then differs by one between
        # "not executed yet" and "executed"); a pause or a first keyframe at the start pose has no such pair
        self.pairable: dict[str, set[str]] = {t: set() for t in self.tasks}
        if self.pair_near > 0:
            self.pairable = {t: {f for f, g in self.relabel[t].items() if self.stage[t][g] == self.stage[t][f] + 1}
                             for t in self.tasks}
            if rank == 0:
                print(f"[dataset] {sum(len(v) for v in self.pairable.values())} of the relabelled records have a "
                      f"\"not executed yet\" twin", flush=True)
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.aug_xyz = np.asarray(aug_xyz, dtype=np.float64)
        self.aug_yaw, self.sample_mode = float(aug_yaw), sample_mode
        self.seed, self.rank, self.augment = seed, rank, augment
        self.cameras = None

    def __iter__(self):
        if self.near_share <= 0:
            yield from super().__iter__()
            return
        info = torch.utils.data.get_worker_info()
        worker = info.id if info is not None else 0
        rng = np.random.default_rng([self.seed, self.rank, worker])
        probs = self.counts / self.counts.sum()
        while True:
            t = int(rng.integers(len(self.tasks))) if self.sample_mode == "task_uniform" else int(rng.choice(len(self.tasks), p=probs))
            task = self.tasks[t]
            files = self.index[task]
            if self.near_files[task] and rng.random() < self.near_prob[task]:
                files = self.near_files[task]
            path = os.path.join(self.root, task, files[int(rng.integers(len(files)))])
            try:
                yield self.load(path, rng)
            except Exception as error:  # corrupted / partially written sample
                print(f"[dataset] skipping {path}: {error!r}", flush=True)
                continue

    def load(self, path: str, rng: np.random.Generator) -> dict:
        d = np.load(path)
        rgb = d["rgb"]
        intr, extr = d["intrinsics"].astype(np.float64), d["extrinsics"].astype(np.float64)
        pcd = np.stack([point_map_from_depth(d["depth"][v].astype(np.float64), intr[v], extr[v]) for v in range(rgb.shape[0])])
        pcd = np.ascontiguousarray(pcd.transpose(0, 3, 1, 2)).astype(np.float32)
        task = os.path.basename(os.path.dirname(path))
        label = d
        other = self.relabel.get(task, {}).get(os.path.basename(path))
        if other is not None and os.path.basename(path) in self.pairable[task] and rng.random() < self.pair_near:
            other = None  # "not executed yet": finish the approach to the keyframe of this record (its own counter)
        if other is not None:  # observation of this record, action of the following keyframe
            label = np.load(os.path.join(os.path.dirname(path), other))
        pcd, extr, pose, frame, (rot, rot_cont) = self.perturb(pcd, extr, label["gripper_pose"].astype(np.float64), rng)
        quat = normalize_quaternion(pose[3:7])
        extra = {}
        if self.stage is not None:  # the counter belongs to the action: that of the label record
            count = self.stage[task][other or os.path.basename(path)]
            if self.augment:
                u = rng.random()
                count += -1 if u < self.stage_jitter[0] else (1 if u > 1.0 - self.stage_jitter[1] else 0)
            extra["stage"] = torch.tensor(max(count, 0), dtype=torch.long)
        return {
            **extra,
            "rgb": torch.from_numpy(np.ascontiguousarray(rgb)),
            "pcd": torch.from_numpy(pcd),
            "extrinsics": torch.from_numpy(extr.astype(np.float32)),
            "intrinsics": torch.from_numpy(intr.astype(np.float32)),
            "frame": torch.from_numpy(frame.astype(np.float32)),
            "trans": torch.from_numpy(pose[:3].astype(np.float32)),
            "quat": torch.from_numpy(quat.astype(np.float32)),
            "rot": torch.from_numpy(rot.astype(np.int64)),
            "rot_cont": torch.from_numpy(rot_cont),
            "grip": torch.tensor(int(label["grip"]), dtype=torch.long),
            "collision": torch.tensor(int(label["collision"]), dtype=torch.long),
            "instruction": str(d["instruction"]),
            "task": task,
        }
