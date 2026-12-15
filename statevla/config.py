"""Experiment configuration (YAML with attribute access)."""
from __future__ import annotations

import copy
from typing import Any

import yaml

NOOP_RADIUS = 0.12  # Minimum distance in meters for a replacement waypoint at inference.

DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "data": {
        "cameras": ["front", "left_shoulder", "right_shoulder", "wrist"],
        "bounds": [-0.3, -0.5, 0.6, 0.7, 0.5, 1.6],
        "image_size": 128,
        "num_workers": 6,
        "sample_mode": "task_uniform",
        "aug_xyz": [0.125, 0.125, 0.125],
        "aug_yaw": 45.0,
        # Training augmentation moves the scene in fixed workspace axes. The rigid
        # consistency loss separately transforms the state and axes together.
        "aug_carry_frame": False,
        # Eligible near-arrival samples can use the next keyframe label (tools/replay_meta.py).
        "relabel_near": True,
        # probabilities of showing the step counter one too low / one too high during training (the policy may need
        # one action more or less than the demonstration)
        "stage_jitter": [0.0, 0.0],
        # record lists of tools/replay_meta.py to use: skip<suffix>.json / relabel<suffix>.json / stage<suffix>.json
        "list_suffix": "",
        # Probability of keeping the original action and step in a near-arrival pair.
        # Otherwise the loader advances both the label and the step counter.
        "pair_near": 0.5,
        # share of the samples of a task that are drawn from its relabelled near-arrival records (0: as they come)
        "near_share": 0.1,
        # ... but no such record is drawn more than near_cap times as often as under uniform sampling
        "near_cap": 5.0,
        "image_aug_scale": 0.10,
        "image_aug_shift": 0.06,
        "color_jitter": 0.05,
        "mask_out_of_bounds": True,
        "wrist_view": 3,  # index of the wrist camera in the view stack (end-effector anchor)
    },
    "model": {
        "paligemma_path": "checkpoints/paligemma-3b-pt-224",  # google/paligemma-3b-pt-224
        "pretrain_path": "checkpoints/bridgevla_pretrain",  # pre-trained PaliGemma weights released by BridgeVLA
        "freeze_vision": True,
        "freeze_language_embeddings": True,
        "freeze_backbone": False,  # Fine-tune Gemma while keeping SigLIP and token embeddings frozen.
        # end-effector anchor from the calibrated wrist view: tool centre point = wrist camera + R_wrist @ ee_offset
        "ee_anchor": True,
        "ee_offset": [-0.002, -0.04179, 0.09608],
        "ee_rot_offset": [0.030843, 0.030843, 0.706434, -0.706434],  # gripper orientation = R_wrist * this (xyzw)
        # Keyframe step index for RLBench and COLOSSEUM. GemBench disables it.
        "stage_input": True,
        "stage_max": 32,
        "stage_scale": 10.0,  # scale applied to the step embeddings
        "gradient_checkpointing": True,
        "field_checkpointing": True,
        "use_heatmap": True,
        "semantic_dim": 256,
        "detail_dim": 32,
        "hidden_dim": 256,
        "scalar_dim": 128,
        "vector_dim": 64,
        "local_scalar_dim": 192,
        "task_tokens": 32,
        "relation_tokens": 8,
        "relation_anchors": 96,
        "token_layers": 2,
        "attention_heads": 8,
        "max_supports": 4096,
        "fine_voxel": 0.0075,
        "coarse_voxel": 0.02,
        "geometric_radii": [0.05, 0.10, 0.20],
        "geometric_neighbors": [16, 16, 16],
        "geometric_strides": [1, 4, 16],
        "field_radii": [0.05, 0.10, 0.20],
        "field_neighbors": [16, 16, 16],
        "field_strides": [1, 4, 16],
        "neighbor_pool": 256,
        "rbf_bins": 16,
        "dropout": 0.1,
        "candidate_grid": 16,
        "candidate_neighbors": 16,
        "tau_free": 0.02,
        "refinement_radius": 0.15,
        "refinement_points": 2048,
        "refinement_min_points": 256,
        "refinement_radii": [0.02, 0.03, 0.045, 0.06],
        "refinement_neighbors": [16, 16, 16, 16],
        "refinement_strides": [1, 2, 4, 8],
        "refinement_pool": 128,
        "peak_radius": 0.02,
        "center_jitter": 0.75,
        "rot_bins": 72,
        "patch_centers": 128,
        "patch_radius": 0.05,
        "patch_points": 32,
        "mask_ratio": 0.60,
    },
    "train": {
        "batch_size": 20,  # per GPU
        "accumulate": 1,
        "aux_batch": 4,
        "steps": 20000,
        "learning_rate": 8.0e-5,
        "head_lr_scale": 2.5,  # 8e-5 for the backbone, 2e-4 for the state modules
        "weight_decay": 1.0e-4,
        "warmup_steps": 500,
        "gradient_clip": 1.0,
        "mixed_precision": "bf16",
        "rot_teacher_noise": 2,
        "predicted_center_start": 0.3,
        "predicted_center_prob": 0.5,
        "rigid_yaw": 45.0,
        "rigid_translation": 0.125,
        "log_every": 20,
        "save_every": 2000,
        "save_last_every": 500,
    },
    "loss": {
        "coarse": 1.0,
        "coarse_sigma": 0.4,
        "point": 1.0,
        "point_sigma": 0.015,
        "vote": 20.0,
        "translation": 20.0,
        "rotation": 1.0,
        # orientation target: "hard" (bin index), "two_hot" (the two bins next to the continuous Euler angle share
        # the mass linearly) or "gaussian" (circular Gaussian of width rotation_sigma bins around it)
        "rotation_target": "two_hot",
        "rotation_sigma": 0.6,
        "gripper": 1.0,
        "collision": 1.0,
        "camera": 1.0,
        "camera_action": 1.0,
        "rigid": 1.0,
        "masked_geometry": 1.0,
        "mgp_normal": 1.0,
        "mgp_relation": 1.0,
    },
}


class Config(dict):
    """Dictionary with attribute access; nested dictionaries are wrapped on the fly."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as error:
            raise AttributeError(name) from error
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[name] = value
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def to_dict(self) -> dict[str, Any]:
        return {k: (Config(v).to_dict() if isinstance(v, dict) else v) for k, v in self.items()}


def _merge(base: dict, update: dict) -> dict:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _parse_value(text: str) -> Any:
    return yaml.safe_load(text)


def load_config(path: str | None = None, overrides: list[str] | None = None) -> Config:
    """Loads defaults <- YAML file <- ``section.key=value`` overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as handle:
            _merge(cfg, yaml.safe_load(handle) or {})
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_value(value)
    return Config(cfg)
