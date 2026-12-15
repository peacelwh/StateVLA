"""Simulator-facing wrapper: calibrated observation dictionary -> 9D keyframe action."""
from __future__ import annotations

import os

import numpy as np
import torch

from statevla.config import NOOP_RADIUS, Config, load_config
from statevla.models import StateVLA
from statevla.utils.rotations import discrete_euler_to_quaternion


def load_model(checkpoint: str, device: str | torch.device, overrides: list[str] | None = None,
               half: bool = True) -> tuple[StateVLA, Config]:
    """Builds StateVLA with the configuration stored in the checkpoint and restores the trained tensors.

    ``overrides`` are ``section.key=value`` strings, e.g. ``model.paligemma_path=<dir>``.
    """
    state = torch.load(checkpoint, map_location="cpu")
    cfg = load_config(None, None)
    saved = state.get("config", {})
    for section, values in saved.items():
        if isinstance(values, dict) and section in cfg:
            cfg[section].update(values)
        else:
            cfg[section] = values
    cfg = Config(cfg)
    if overrides:
        import yaml

        for item in overrides:
            key, value = item.split("=", 1)
            section, name = key.split(".", 1)
            cfg[section][name] = yaml.safe_load(value)
    # the checkpoint only holds the trained tensors: the frozen ones (vision encoder, token embeddings) are
    # restored from the same pretrained weights that were used for training
    assert cfg.model.get("pretrain_path") is None or os.path.isdir(cfg.model["pretrain_path"]), (
        f"pretrained weights {cfg.model['pretrain_path']} not found: pass model.pretrain_path=<dir>")
    model = StateVLA(cfg)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    not_restored = [k for k in missing if k in trainable]
    assert not not_restored, f"checkpoint misses trainable tensors: {not_restored[:8]}"
    assert not unexpected, f"unexpected tensors in checkpoint: {unexpected[:8]}"
    if half:
        # the backbone then runs under bf16 autocast; storing it in bf16 halves the memory
        model.backbone.to(torch.bfloat16)
    model.to(device).eval()
    return model, cfg


def gripper_pose(model: StateVLA, extrinsics: torch.Tensor) -> tuple[np.ndarray, "Rotation"]:
    """Current tool centre point and gripper orientation from the calibrated wrist view (first sample of the batch)."""
    from scipy.spatial.transform import Rotation

    position, rotation = model.end_effector(extrinsics.float())
    offset = Rotation.from_quat(list(model.cfg.model.get("ee_rot_offset", [0.0, 0.0, 0.0, 1.0])))
    return position[0].cpu().numpy().astype(np.float64), Rotation.from_matrix(rotation[0].cpu().double().numpy()) * offset


def predicted_bins(out: dict) -> np.ndarray:
    """Orientation of the predicted action as discrete Euler bin indices."""
    return out["rot"][0].cpu().numpy()


def is_noop(out: dict, pose: tuple, grip_now: int, max_trans: float = 0.01, max_angle: float = 7.5) -> bool:
    """True when the predicted keyframe action changes nothing: same position (1 cm), same orientation (one
    rotation bin plus the discretisation error) and same gripper state as the robot has now."""
    from scipy.spatial.transform import Rotation

    position, rotation = pose
    trans = out["trans"][0].float().cpu().numpy()
    pred = Rotation.from_quat(discrete_euler_to_quaternion(out["rot"][0].cpu().numpy()))
    angle = np.degrees((pred * rotation.inv()).magnitude())
    return bool(np.linalg.norm(trans - position) < max_trans and angle < max_angle and int(out["grip"][0]) == int(grip_now))


@torch.no_grad()
def act_without_noop(model: StateVLA, batch: dict, grip_now: int, amp: bool, radius: float = NOOP_RADIUS) -> dict:
    """If the predicted pose and grip repeat, decode again with a 12 cm exclusion radius.

    Mask coarse waypoints and local anchors around the current gripper.
    Keep the original action if no distinct valid waypoint is available.
    """
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        out = model.act(batch)
    if not getattr(model, "ee_anchor", False):
        return out
    pose = gripper_pose(model, batch["extrinsics"])
    if not is_noop(out, pose, grip_now):
        return out
    avoid = model.end_effector(batch["extrinsics"].float())[0]
    distance = (out["cand_pos"] - avoid[:, None]).norm(dim=-1)
    if not (out["cand_mask"] & (distance >= radius)).any():
        return out
    again = dict(batch)
    again["avoid"] = avoid
    again["avoid_radius"] = (radius, radius)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        alt = model.act(again)["alt"]
    if is_noop(alt, pose, grip_now):
        return out
    alt["cand_pos"], alt["cand_mask"], alt["replaced"] = out["cand_pos"], out["cand_mask"], True
    return alt


class StateVLAAgent:
    """YARR-compatible agent used by the RLBench / COLOSSEUM rollout generators."""

    def __init__(self, model: StateVLA, cameras: list[str], device: str | torch.device, amp: bool = True,
                 reject_noop: bool = True, noop_radius: float = NOOP_RADIUS) -> None:
        self.model, self.cameras, self.device, self.amp = model, list(cameras), device, amp
        self.last = None
        self.reject_noop = reject_noop  # a predicted keyframe that equals the current pose is replaced
        self.noop_radius = noop_radius
        self.grip = 1  # commanded gripper state (episodes start with an open gripper)
        self.stage = 0  # keyframe actions executed in this episode (model.stage_input)

    def reset(self) -> None:
        self.last = None
        self.grip = 1
        self.stage = 0

    def eval(self) -> None:
        self.model.eval()

    def build_batch(self, observation: dict) -> dict:
        def view(key: str) -> torch.Tensor:
            value = observation[key]
            value = torch.as_tensor(value)
            return value.reshape(-1, *value.shape[2:])[-1:].to(self.device)

        instruction = observation["language_goal"]
        while isinstance(instruction, (list, tuple, np.ndarray)):
            instruction = instruction[0]
        return {
            "rgb": torch.stack([view(f"{c}_rgb") for c in self.cameras], 1),
            "pcd": torch.stack([view(f"{c}_point_cloud") for c in self.cameras], 1).float(),
            "extrinsics": torch.stack([view(f"{c}_camera_extrinsics") for c in self.cameras], 1).float(),
            "intrinsics": torch.stack([view(f"{c}_camera_intrinsics") for c in self.cameras], 1).float(),
            "instruction": [str(instruction)],
            "stage": torch.tensor([self.stage], dtype=torch.long, device=self.device),
        }

    @torch.no_grad()
    def predict(self, observation: dict) -> np.ndarray:
        batch = self.build_batch(observation)
        self.stage += 1
        if self.reject_noop:
            out = act_without_noop(self.model, batch, self.grip, self.amp, self.noop_radius)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                out = self.model.act(batch)
        trans = out["trans"][0].float().cpu().numpy()
        quat = discrete_euler_to_quaternion(predicted_bins(out))
        grip = out["grip"][0].float().cpu().numpy().reshape(1)
        collision = out["collision"][0].float().cpu().numpy().reshape(1)
        self.last = out
        self.grip = int(grip[0])
        return np.concatenate([trans, quat, grip, collision])

    def act(self, step: int, observation: dict, deterministic: bool = True, **kwargs):
        from yarr.agents.agent import ActResult

        return ActResult(self.predict(observation))
