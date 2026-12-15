"""GemBench actioner: observation of ``genrobo3d.rlbench.environments.RLBenchEnv`` -> 8D keyframe action."""
from __future__ import annotations

import numpy as np
import torch

from sim.agent import act_without_noop, load_model, predicted_bins
from statevla.config import NOOP_RADIUS
from statevla.geometry.calibration import calibrate_from_point_map
from statevla.utils.rotations import discrete_euler_to_quaternion


class StateVLAActioner:
    def __init__(self, checkpoint: str, device: str = "cuda:0", overrides: list[str] | None = None) -> None:
        self.device = device
        self.model, self.cfg = load_model(checkpoint, device, overrides)
        self.reject_noop = True  # a predicted keyframe that equals the current pose is replaced
        self.noop_radius = NOOP_RADIUS
        self.replaced = 0

    @torch.no_grad()
    def predict(self, taskvar, episode_id, step_id, instruction, obs_state_dict) -> np.ndarray:
        rgb = np.asarray(obs_state_dict["rgb"], dtype=np.uint8)  # V,H,W,3
        pc = np.asarray(obs_state_dict["pc"], dtype=np.float64)  # V,H,W,3
        intr, extr = [], []
        for view in range(pc.shape[0]):
            k, e, _ = calibrate_from_point_map(pc[view])
            intr.append(k), extr.append(e)
        batch = {
            "rgb": torch.from_numpy(rgb.transpose(0, 3, 1, 2).copy())[None].to(self.device),
            "pcd": torch.from_numpy(pc.transpose(0, 3, 1, 2).astype(np.float32))[None].to(self.device),
            "intrinsics": torch.from_numpy(np.stack(intr).astype(np.float32))[None].to(self.device),
            "extrinsics": torch.from_numpy(np.stack(extr).astype(np.float32))[None].to(self.device),
            "instruction": [str(instruction)],
            "stage": torch.tensor([int(step_id)], dtype=torch.long, device=self.device),
        }
        if self.reject_noop and "gripper" in obs_state_dict:
            grip_now = int(round(float(np.asarray(obs_state_dict["gripper"], dtype=np.float64).reshape(-1)[7])))
            out = act_without_noop(self.model, batch, grip_now, True, self.noop_radius)
            if out.get("replaced"):
                self.replaced += 1
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.model.act(batch)
        trans = out["trans"][0].float().cpu().numpy()
        quat = discrete_euler_to_quaternion(predicted_bins(out))
        grip = out["grip"][0].float().cpu().numpy().reshape(1)
        return np.concatenate([trans, quat, grip]).astype(np.float32)
