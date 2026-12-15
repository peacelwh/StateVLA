"""StateVLA: persistent 3D state learning for geometry-grounded VLA models."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from statevla.config import NOOP_RADIUS
from statevla.geometry.candidates import CandidateSet, WorkspaceCandidateBuilder
from statevla.geometry.fusion import CalibratedFeatureLifter, Supports, identity_pixel_grid
from statevla.geometry.ops import gather
from statevla.losses import action_consistency, behavior_cloning, token_consistency
from statevla.utils.rotations import yaw_matrix

from .action_decoder import (
    ActionOutput,
    CoarseToFineActionDecoder,
    GlobalTranslationGrounding,
    LocalGeometry,
    WaypointPoseRefinement,
)
from .backbone import PaliGemmaBackbone
from .geometric_encoder import GeometricField, TransformationStructuredField
from .masked_geometry import MaskedGeometryHead
from .state_encoder import TaskRelationEncoder


def continuous_bins(rot_logits: Tensor) -> Tensor:
    """Sub-bin orientation estimate [..., 3]: the most likely bin, moved towards its more likely neighbour by that
    neighbour's share of their joint probability (the inverse of the two-bin orientation target)."""
    prob = torch.softmax(rot_logits.float(), dim=-1)
    bins = prob.shape[-1]
    peak = prob.argmax(-1)
    p0 = prob.gather(-1, peak[..., None]).squeeze(-1)
    lower = prob.gather(-1, ((peak - 1) % bins)[..., None]).squeeze(-1)
    upper = prob.gather(-1, ((peak + 1) % bins)[..., None]).squeeze(-1)
    shift = torch.where(upper >= lower, upper / (p0 + upper), -lower / (p0 + lower))
    return (peak.float() + shift) % bins


class StateVLA(nn.Module):
    def __init__(self, cfg, load_backbone_weights: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        bounds = list(cfg.data.bounds)
        self.backbone = PaliGemmaBackbone(
            m.paligemma_path,
            pretrain_path=m.pretrain_path,
            freeze_vision=m.freeze_vision,
            freeze_language_embeddings=m.freeze_language_embeddings,
            gradient_checkpointing=m.gradient_checkpointing,
            heatmap_head=m.use_heatmap,
            load_weights=load_backbone_weights,
        )
        if m.get("freeze_backbone", False):
            for p in self.backbone.parameters():
                p.requires_grad = False
        vlm_dim = self.backbone.hidden_size
        dim, ds, dv = m.hidden_dim, m.scalar_dim, m.vector_dim
        # Express the wrist-derived gripper pose relative to the workspace frame.
        ee_anchor = bool(m.get("ee_anchor", False))
        self.ee_anchor, self.wrist_view = ee_anchor, int(cfg.data.get("wrist_view", 3))
        self.register_buffer("ee_offset", torch.tensor(list(m.get("ee_offset", [0.0, 0.0, 0.0])), dtype=torch.float32),
                             persistent=False)
        self.lifter = CalibratedFeatureLifter(
            vlm_dim, m.semantic_dim, m.detail_dim, bounds, m.fine_voxel, m.coarse_voxel, m.max_supports, m.use_heatmap
        )
        sem_dim = self.lifter.out_dim
        ctx_dim = 32
        self.language_proj = nn.Sequential(nn.LayerNorm(vlm_dim), nn.Linear(vlm_dim, ctx_dim))
        # step counter (number of keyframe actions executed so far): zero-initialised embeddings added to the
        # instruction context of the field encoder and to the queries of the task / relation tokens
        self.stage_input, self.stage_max = bool(m.get("stage_input", False)), int(m.get("stage_max", 32))
        self.stage_scale = float(m.get("stage_scale", 1.0))
        if self.stage_input:
            self.stage_ctx = nn.Embedding(self.stage_max, ctx_dim)
            self.stage_tok = nn.Embedding(self.stage_max, dim)
            self.stage_out = nn.Embedding(self.stage_max, dim)  # added to the tokens the action decoder reads
            nn.init.zeros_(self.stage_ctx.weight)
            nn.init.zeros_(self.stage_tok.weight)
            nn.init.zeros_(self.stage_out.weight)
        self.field_encoder = TransformationStructuredField(
            sem_dim + 3 + 2, ds, dv, ctx_dim, dim, list(m.geometric_radii), list(m.geometric_neighbors),
            list(m.geometric_strides), list(m.field_radii), list(m.field_neighbors), list(m.field_strides),
            m.neighbor_pool, m.rbf_bins, m.dropout, m.field_checkpointing, ee_anchor,
        )
        self.token_encoder = TaskRelationEncoder(
            ds, dv, vlm_dim, dim, m.task_tokens, m.relation_tokens, m.attention_heads, m.token_layers,
            m.relation_anchors, m.rbf_bins, m.dropout,
        )
        self.candidates = WorkspaceCandidateBuilder(bounds, m.candidate_grid, tau_free=m.tau_free)
        cell = self.candidates.cell
        grounding = GlobalTranslationGrounding(
            ds, dv, dim, m.attention_heads, m.candidate_neighbors, float(cell.mean()), m.rbf_bins,
            2.0 * float(cell.mean()), m.dropout, m.field_checkpointing, ee_anchor,
        )
        refinement = WaypointPoseRefinement(
            sem_dim, ds, dv, m.local_scalar_dim, dim, m.attention_heads, list(m.refinement_radii),
            list(m.refinement_neighbors), list(m.refinement_strides), m.refinement_pool, m.refinement_radius,
            m.refinement_points, m.refinement_min_points,
            m.rbf_bins, m.rot_bins, m.peak_radius, m.dropout, m.field_checkpointing, ee_anchor,
        )
        if ee_anchor:
            from scipy.spatial.transform import Rotation

            offset = Rotation.from_quat(list(m.get("ee_rot_offset", [0.0, 0.0, 0.0, 1.0]))).as_matrix()
            refinement.ee_rot_offset.copy_(torch.as_tensor(offset, dtype=torch.float32))
        self.decoder = CoarseToFineActionDecoder(grounding, refinement, cell, m.center_jitter)
        self.masked_geometry = MaskedGeometryHead(
            ds, dv, dim, m.patch_centers, m.patch_radius, m.patch_points, m.mask_ratio, 16, m.rbf_bins, m.dropout
        )

    # ------------------------------------------------------------------ views
    def workspace_mask(self, pcd: Tensor) -> Tensor | None:
        """Pixels whose calibrated unprojection lies inside the bounded workspace, [B,V,1,H,W]."""
        if not self.cfg.data.mask_out_of_bounds:
            return None
        bounds = self.lifter.bounds
        lo, hi = bounds[:3].view(1, 1, 3, 1, 1), bounds[3:].view(1, 1, 3, 1, 1)
        return ((pcd > lo) & (pcd < hi)).all(2, keepdim=True)

    def encode_views(self, rgb: Tensor, instructions: list[str], theta: Tensor | None,
                     keep: Tensor | None = None) -> dict[str, Tensor]:
        """rgb [B,V,3,H,W] in [0,255]; returns view-aligned VLM features and the instruction feature.

        ``keep`` masks pixels without a valid in-workspace depth sample, so that the
        backbone only encodes measurements that can be lifted onto the state.
        """
        b, v = rgb.shape[:2]
        if keep is not None:
            rgb = rgb * keep.to(rgb.dtype)
        flat_theta = None if theta is None else theta.flatten(0, 1)
        images = self.backbone.preprocess_images(rgb.flatten(0, 1), flat_theta)
        images = images.reshape(b, v, *images.shape[1:])
        ids, text_mask = self.backbone.tokenize(instructions, rgb.device)
        out = self.backbone(images, ids, text_mask)
        tokens = out["tokens"]
        heat = None
        if self.backbone.heatmap_head is not None:
            grid_tokens = tokens.flatten(0, 1).permute(0, 3, 1, 2)
            heat = self.backbone.heatmap_head(grid_tokens).reshape(b, v, 1, 224, 224)
        text = out["text"].float()
        weight = text_mask.float()[..., None]
        language = (text * weight).sum(1) / weight.sum(1).clamp_min(1.0)
        return {"tokens": tokens, "heat": heat, "text": text, "text_mask": text_mask, "language": language}

    def sample_image_aug(self, b: int, v: int, h: int, w: int, device) -> tuple[Tensor | None, Tensor]:
        """Calibrated affine crop of every view; returns (theta, pixel grid in VLM image coordinates)."""
        grid = identity_pixel_grid(b, v, h, w, device)
        d = self.cfg.data
        if not self.training or (d.image_aug_scale <= 0 and d.image_aug_shift <= 0):
            return None, grid
        scale = 1.0 + (torch.rand(b, v, device=device) * 2 - 1) * d.image_aug_scale
        shift = (torch.rand(b, v, 2, device=device) * 2 - 1) * d.image_aug_shift
        theta = torch.zeros(b, v, 2, 3, device=device)
        theta[..., 0, 0] = scale
        theta[..., 1, 1] = scale
        theta[..., :, 2] = shift
        grid = (grid - shift[:, :, None, None, :]) / scale[:, :, None, None, None]
        return theta, grid

    def color_jitter(self, rgb: Tensor) -> Tensor:
        c = self.cfg.data.color_jitter
        rgb = rgb.float()
        if not self.training or c <= 0:
            return rgb
        b, v = rgb.shape[:2]
        gain = 1.0 + (torch.rand(b, v, 1, 1, 1, device=rgb.device) * 2 - 1) * c
        bias = (torch.rand(b, v, 1, 1, 1, device=rgb.device) * 2 - 1) * c * 255.0
        return (rgb * gain + bias).clamp(0, 255)

    # ------------------------------------------------------------------ state
    def build_state(self, enc: dict[str, Tensor], rgb: Tensor, pcd: Tensor, extr: Tensor, intr: Tensor,
                    grid: Tensor | None) -> tuple[Supports, Supports, CandidateSet]:
        fine, coarse = self.lifter(enc["tokens"], enc["heat"], pcd, rgb, extr, grid)
        cand = self.candidates(coarse.pos, coarse.mask, pcd, extr, intr)
        return fine, coarse, cand

    def end_effector(self, extr: Tensor) -> tuple[Tensor, Tensor] | None:
        """(position [B,3], orientation [B,3,3]) of the gripper from the calibrated wrist view."""
        if not self.ee_anchor:
            return None
        wrist = extr[:, self.wrist_view].float()
        rotation = wrist[:, :3, :3]
        return wrist[:, :3, 3] + torch.einsum("bij,j->bi", rotation, self.ee_offset), rotation

    def encode_state(self, coarse: Supports, frame: Tensor, enc: dict[str, Tensor], point_mask: Tensor | None = None,
                     readout: bool = True, ee: tuple[Tensor, Tensor] | None = None,
                     ) -> tuple[GeometricField, Tensor | None, Tensor | None]:
        """(Z, F) = Phi_state(P0, q_l), Eq. (7), followed by the relation readout, Eq. (9)."""
        ctx = self.language_proj(enc["language"]).float()
        stage = enc.get("stage") if self.stage_input else None
        extra = None
        if stage is not None:
            stage = stage.long().clamp(0, self.stage_max - 1)
            ctx = ctx + self.stage_ctx(stage).float() * self.stage_scale
            extra = self.stage_tok(stage) * self.stage_scale
        field = self.field_encoder(coarse, frame, ctx, point_mask, ee)
        if not readout:
            return field, None, None
        task, relation, _ = self.token_encoder(field, enc["language"], enc["text"], enc["text_mask"], extra)
        tokens = torch.cat([task, relation], 1)
        if stage is not None:  # the decoder reads the counter directly (candidate scoring, gripper and orientation)
            tokens = tokens + (self.stage_out(stage).float() * self.stage_scale)[:, None]
        return field, task, tokens

    @staticmethod
    def _slice_enc(enc: dict[str, Tensor], n: int) -> dict[str, Tensor]:
        return {k: (v[:n] if isinstance(v, Tensor) else v) for k, v in enc.items()}

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def act(self, batch: dict[str, Any]) -> dict[str, Tensor]:
        rgb, pcd = batch["rgb"].float(), batch["pcd"].float()
        extr, intr = batch["extrinsics"].float(), batch["intrinsics"].float()
        b = rgb.shape[0]
        enc = self.encode_views(rgb, batch["instruction"], None, self.workspace_mask(pcd))
        enc["stage"] = batch.get("stage")
        fine, coarse, cand = self.build_state(enc, rgb, pcd, extr, intr, None)
        frame = torch.eye(3, device=rgb.device)[None].expand(b, -1, -1)
        ee = self.end_effector(extr)
        field, _, tokens = self.encode_state(coarse, frame, enc, ee=ee)
        out = self.decoder(field, fine, cand, tokens, ee=ee)

        def pack(o) -> dict[str, Any]:
            return {"trans": o.translation_peak, "rot": o.rot_logits.argmax(-1), "grip": o.grip_logits.argmax(-1),
                    "rot_cont": continuous_bins(o.rot_logits),
                    "collision": o.collision_logits.argmax(-1), "center": o.center, "output": o}

        result = pack(out)
        result["cand_pos"], result["cand_mask"] = cand.pos, cand.mask
        if batch.get("avoid") is not None:
            # Repeated keyframe: exclude nearby coarse waypoints and local anchors.
            radius = batch.get("avoid_radius", (NOOP_RADIUS, NOOP_RADIUS))
            alt = self.decoder(field, fine, cand, tokens, logits=out.candidate_logits, avoid=batch["avoid"].float(),
                               avoid_radius=radius, ee=ee)
            result["alt"] = pack(alt)
        return result

    # ------------------------------------------------------------------ training
    def forward(self, batch: dict[str, Any], progress: float = 0.0) -> tuple[Tensor, dict[str, Tensor]]:
        cfg = self.cfg
        t, lw = cfg.train, cfg.loss
        rgb = self.color_jitter(batch["rgb"])
        pcd = batch["pcd"].float()
        extr, intr = batch["extrinsics"].float(), batch["intrinsics"].float()
        b, v, _, h, w = rgb.shape
        device = rgb.device
        target = {"trans": batch["trans"].float(), "rot": batch["rot"].long(), "grip": batch["grip"].long(),
                  "collision": batch["collision"].long(),
                  "rot_cont": batch["rot_cont"].float() if "rot_cont" in batch else None}
        rot_teacher = target["rot"]
        if t.rot_teacher_noise > 0:
            noise = torch.randint(-t.rot_teacher_noise, t.rot_teacher_noise + 1, rot_teacher.shape, device=device)
            rot_teacher = (rot_teacher + noise) % cfg.model.rot_bins
        predicted_prob = t.predicted_center_prob if progress >= t.predicted_center_start else 0.0
        cell = self.candidates.cell

        # ---- main branch: all calibrated views -------------------------------------------------
        theta, grid = self.sample_image_aug(b, v, h, w, device)
        enc = self.encode_views(rgb, batch["instruction"], theta, self.workspace_mask(pcd))
        enc["stage"] = batch.get("stage")
        fine, coarse, cand = self.build_state(enc, rgb, pcd, extr, intr, grid)
        # Workspace axes for the input scene. The rigid loss rotates these axes with the state.
        frame = batch["frame"].float() if "frame" in batch else torch.eye(3, device=device)[None].expand(b, -1, -1)
        ee = self.end_effector(extr)  # from the full calibration, also for the reduced view sets below
        field, task, tokens = self.encode_state(coarse, frame, enc, ee=ee)
        out = self.decoder(field, fine, cand, tokens, target=target["trans"], rot_teacher=rot_teacher,
                           predicted_prob=predicted_prob, ee=ee)
        loss_bc, logs = behavior_cloning(out, cand, target, lw, cell)
        logs = {f"bc/{k}": v for k, v in logs.items()}
        logs["supports"] = coarse.mask.float().sum(1).mean()
        logs["fine_supports"] = fine.mask.float().sum(1).mean()
        logs["candidates"] = cand.mask.float().sum(1).mean()
        logs["local_points"] = out.local.mask.float().sum(1).mean()
        total = loss_bc

        a = min(int(t.aux_batch), b)
        if a > 0:
            sub = slice(0, a)
            sub_target = {k: (None if val is None else val[sub]) for k, val in target.items()}
            sub_instr = batch["instruction"][:a]
            ee_sub = None if ee is None else (ee[0][sub], ee[1][sub])

            # Camera consistency (Eq. 13): compare all views with a random subset.
            if lw.camera > 0 and v > 1:
                size = int(torch.randint(max(1, v - 2), v, (1,)).item()) if v > 2 else 1
                views = torch.randperm(v, device=device)[:size].sort().values
                theta2, grid2 = self.sample_image_aug(a, size, h, w, device)
                rgb2, pcd2 = rgb[sub][:, views], pcd[sub][:, views]
                extr2, intr2 = extr[sub][:, views], intr[sub][:, views]
                enc2 = self.encode_views(rgb2, sub_instr, theta2, self.workspace_mask(pcd2))
                enc2["stage"] = None if enc["stage"] is None else enc["stage"][sub]
                fine2, coarse2, cand2 = self.build_state(enc2, rgb2, pcd2, extr2, intr2, grid2)
                field2, task2, tokens2 = self.encode_state(coarse2, frame[sub], enc2, ee=ee_sub)
                out2 = self.decoder(field2, fine2, cand2, tokens2, target=sub_target["trans"],
                                    rot_teacher=rot_teacher[sub], predicted_prob=predicted_prob, ee=ee_sub)
                loss_bc2, logs2 = behavior_cloning(out2, cand2, sub_target, lw, cell)
                out_sub = _slice_output(out, a)
                loss_tok = token_consistency(task[sub], task2)
                loss_act = action_consistency(out_sub, out2, lw.translation)
                loss_cam = loss_tok + lw.camera_action * loss_act
                total = total + lw.camera * (loss_cam + loss_bc2 * (a / b))
                logs.update({"cam/token": loss_tok, "cam/action": loss_act, "cam/bc": loss_bc2,
                             "cam/trans_err_cm": logs2["trans_err_cm"], "cam/views": torch.tensor(float(size))})

            # Rigid consistency (Eqs. 8, 12, 13): transform the state and action jointly.
            if lw.rigid > 0:
                yaw = (torch.rand(a, device=device) * 2 - 1) * math.radians(t.rigid_yaw)
                rot_g = yaw_matrix(yaw)
                trans_g = (torch.rand(a, 3, device=device) * 2 - 1) * t.rigid_translation
                coarse_g = coarse.select(sub).transformed(rot_g, trans_g)
                fine_g = fine.select(sub).transformed(rot_g, trans_g)
                cand_g = cand.select(sub).transformed(rot_g, trans_g)
                enc_sub = self._slice_enc(enc, a)
                ee_g = None if ee_sub is None else (torch.einsum("bij,bj->bi", rot_g, ee_sub[0]) + trans_g, rot_g @ ee_sub[1])
                field_g, task_g, tokens_g = self.encode_state(coarse_g, rot_g @ frame[sub], enc_sub, ee=ee_g)
                local_g = LocalGeometry(out.local.idx[sub], gather(fine_g.pos, out.local.idx[sub]), out.local.mask[sub])
                out_g = self.decoder(field_g, fine_g, cand_g, tokens_g, rot_teacher=rot_teacher[sub],
                                     center_index=out.coarse_index[sub], local=local_g, ee=ee_g)
                keep = field.mask[sub].float()
                denom = keep.sum().clamp_min(1.0)
                loss_h = ((field_g.h - field.h[sub]).square().mean(-1) * keep).sum() / denom
                u_ref = torch.einsum("bij,bmjc->bmic", rot_g, field.U[sub])
                loss_u = ((field_g.U - u_ref).square().sum(-2).mean(-1) * keep).sum() / denom
                loss_z = token_consistency(task[sub], task_g)
                x_ref = torch.einsum("bij,bj->bi", rot_g, out.translation[sub]) + trans_g
                loss_x = (out_g.translation - x_ref).abs().sum(-1).mean()
                out_sub = _slice_output(out, a)
                loss_r = action_consistency(out_sub, out_g, 0.0)
                loss_rig = loss_h + loss_u + loss_z + lw.translation * loss_x + loss_r
                total = total + lw.rigid * loss_rig
                logs.update({"rig/h": loss_h, "rig/U": loss_u, "rig/token": loss_z, "rig/x_mm": loss_x * 1000,
                             "rig/action": loss_r})

            # Masked geometric prediction (Eq. 13).
            if lw.masked_geometry > 0:
                coarse_sub = coarse.select(sub)
                patches = self.masked_geometry.sample_patches(coarse_sub)
                field_m, _, _ = self.encode_state(coarse_sub, frame[sub], self._slice_enc(enc, a),
                                                  point_mask=patches["point_mask"], readout=False, ee=ee_sub)
                pred = self.masked_geometry(field_m, patches)
                loss_mgp = self.masked_geometry.loss(pred, patches, lw.mgp_normal, lw.mgp_relation)
                total = total + lw.masked_geometry * loss_mgp
                logs["mgp"] = loss_mgp

        logs["loss"] = total
        logs = {k: v.detach().float() for k, v in logs.items()}
        return total, logs


def _slice_output(out: ActionOutput, n: int) -> ActionOutput:
    return ActionOutput(
        out.candidate_logits[:n], out.coarse_index[:n], out.center[:n],
        LocalGeometry(out.local.idx[:n], out.local.pos[:n], out.local.mask[:n]),
        out.point_logits[:n], out.votes[:n], out.translation[:n], out.translation_peak[:n],
        out.rot_logits[:n], out.grip_logits[:n], out.collision_logits[:n],
    )
