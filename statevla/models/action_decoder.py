"""Coarse-to-fine 3D action prediction on the factorized state.

Global translation grounding scores the candidate cells of the workspace lattice (Eq. 10); waypoint-centered
refinement (Eq. 11) predicts the translation offset, the orientation (discretised Euler angles), the gripper state and
the collision flag from the supports around the selected waypoint.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from statevla.geometry.candidates import CandidateSet
from statevla.geometry.fusion import Supports
from statevla.geometry.ops import (
    anchor_features,
    dilated_neighbors,
    gather,
    interpolate,
    masked_softmax,
    neighbor_pool,
    pairwise_distance,
    radial_basis,
    relative_geometry,
    select_neighbors,
    zero_linear,
)

from .geometric_encoder import ANCHOR_SCALE, GeometricField, TypedMessageBlock, mlp, vector_norm_scale


EULER_FREQUENCIES = (1, 2, 4, 8, 16, 32)


@torch.no_grad()
def euler_features(frame: Tensor, wrist_rotation: Tensor, offset: Tensor) -> Tensor:
    """sin / cos of the Euler angles of the gripper orientation read in the workspace frame, [B, 3 * 2 * F]."""
    from statevla.utils.rotations import matrix_to_quaternion_np, quaternion_to_euler

    relative = torch.einsum("bxa,bxc->bac", frame.float(), wrist_rotation.float()) @ offset.float()
    euler = quaternion_to_euler(matrix_to_quaternion_np(relative.double().cpu().numpy()))
    angle = torch.as_tensor(np.deg2rad(euler), dtype=torch.float32, device=frame.device)  # B,3
    scaled = angle[..., None] * torch.tensor(EULER_FREQUENCIES, dtype=torch.float32, device=frame.device)
    return torch.cat([scaled.sin(), scaled.cos()], -1).flatten(1)


@dataclass
class LocalGeometry:
    idx: Tensor  # [B,N] indices into the full-resolution supports
    pos: Tensor  # [B,N,3]
    mask: Tensor  # [B,N]


@dataclass
class ActionOutput:
    candidate_logits: Tensor  # [B,J]
    coarse_index: Tensor  # [B]
    center: Tensor  # [B,3] coarse waypoint used as refinement centre
    local: LocalGeometry
    point_logits: Tensor  # [B,N]
    votes: Tensor  # [B,N,3] per-support translation hypotheses
    translation: Tensor  # [B,3] soft estimate used for training
    translation_peak: Tensor  # [B,3] peak-restricted estimate used for acting
    rot_logits: Tensor  # [B,3,R]
    grip_logits: Tensor  # [B,2]
    collision_logits: Tensor  # [B,2]


class GlobalTranslationGrounding(nn.Module):
    """Scores lattice candidates with the invariant descriptor psi(y_j), Eq. (10)."""

    def __init__(self, ds: int, dv: int, dim: int, heads: int, neighbors: int, sigma: float, rbf_bins: int,
                 rbf_max: float, dropout: float, use_checkpoint: bool = True, ee_anchor: bool = False) -> None:
        super().__init__()
        self.neighbors, self.sigma, self.rbf_bins, self.rbf_max = neighbors, sigma, rbf_bins, rbf_max
        self.ee_extra = zero_linear(rbf_bins + 3, dim) if ee_anchor else None  # candidate relative to the end-effector
        self.use_checkpoint = use_checkpoint
        self.node = nn.Linear(ds, dim)
        self.pair_geo = nn.Linear(dv + rbf_bins + 3, dim, bias=False)
        self.pair = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim), nn.GELU())
        self.pair_attention = nn.Linear(dim, 1)
        self.extra = nn.Linear(3, dim)
        self.norm_q = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_c = nn.LayerNorm(2 * dim)
        self.score = mlp(2 * dim, 2 * dim, 1, dropout, layers=3)

    def descriptor(self, pos: Tensor, h: Tensor, U: Tensor, frame: Tensor, cand_pos: Tensor, idx: Tensor,
                   valid: Tensor) -> Tensor:
        """psi(y_j): kernel-weighted pooling of scalars and of projections U_i^T delta_ij."""
        delta, dist, direction = relative_geometry(cand_pos, gather(pos, idx))
        proj = torch.einsum("bjkxc,bjkx->bjkc", gather(U, idx), direction)
        frame_delta = torch.einsum("bxa,bjkx->bjka", frame, delta) / self.rbf_max
        geo = torch.cat([radial_basis(dist, self.rbf_bins, self.rbf_max), proj, frame_delta], -1)
        z = self.pair(gather(self.node(h), idx) + self.pair_geo(geo))
        kappa = -0.5 * (dist / self.sigma) ** 2
        weight = masked_softmax(self.pair_attention(z).squeeze(-1).float() + kappa, valid, dim=-1)
        return torch.einsum("bjk,bjkc->bjc", weight, z.float())

    def forward(self, field: GeometricField, cand: CandidateSet, tokens: Tensor,
                ee: tuple[Tensor, Tensor] | None = None) -> Tensor:
        idx, _, valid = select_neighbors(cand.distance, self.neighbors)
        args = (field.pos, field.h, field.U, field.frame, cand.pos, idx, valid)
        if self.use_checkpoint and self.training:
            psi = checkpoint(self.descriptor, *args, use_reentrant=False)
        else:
            psi = self.descriptor(*args)
        extra = torch.stack([cand.min_dist / self.rbf_max, cand.surface.float(), cand.free.float()], -1)
        psi = psi + self.extra(extra).float()
        if self.ee_extra is not None and ee is not None:
            psi = psi + self.ee_extra(anchor_features(cand.pos, ee[0], field.frame, self.rbf_bins, ANCHOR_SCALE)).float()
        xi = self.cross(self.norm_q(psi), tokens, tokens, need_weights=False)[0].float()
        logits = self.score(self.norm_c(torch.cat([psi, xi], -1))).squeeze(-1).float()
        return logits.masked_fill(~cand.mask, -1e4)


class WaypointPoseRefinement(nn.Module):
    """Refines the end-effector pose from waypoint-centered geometry (translation offset, orientation bins, gripper, collision)."""

    def __init__(self, sem_dim: int, ds: int, dv: int, ds_local: int, dim: int, heads: int, radii: list[float],
                 neighbors: list[int], strides: list[int], pool: int, radius: float, num_points: int, min_points: int,
                 rbf_bins: int, rot_bins: int, peak_radius: float, dropout: float, use_checkpoint: bool = True,
                 ee_anchor: bool = False) -> None:
        super().__init__()
        self.dv, self.ds_local = dv, ds_local
        # end-effector anchor: every local support relative to the gripper, and the gripper pose relative to the
        # refinement centre (offset and orientation in the workspace frame) for the pooled pose read-out
        self.ee_point = zero_linear(rbf_bins + 3, ds_local) if ee_anchor else None
        self.ee_pool = zero_linear(rbf_bins + 3 + 9, 2 * dim) if ee_anchor else None
        # current gripper orientation as Euler angles of the target convention (multi-frequency sin / cos): most
        # keyframes keep the orientation, which is then a direct function of this input
        self.ee_euler = zero_linear(3 * 2 * len(EULER_FREQUENCIES), 2 * dim) if ee_anchor else None
        self.register_buffer("ee_rot_offset", torch.eye(3), persistent=False)  # R_gripper = R_wrist @ ee_rot_offset
        self.radius, self.num_points, self.min_points = radius, num_points, min_points
        self.rbf_bins, self.rot_bins, self.peak_radius = rbf_bins, rot_bins, peak_radius
        self.radii, self.neighbors, self.strides, self.pool = radii, neighbors, strides, pool
        self.use_checkpoint = use_checkpoint
        self.scalar_in = mlp(sem_dim + 3 + 2 + ds + rbf_bins + 3, 2 * ds_local, ds_local, dropout)
        self.scalar_norm = nn.LayerNorm(ds_local)
        self.vector_in = nn.Linear(dv, dv, bias=False)
        self.vector_init = nn.Linear(ds_local, 5 * dv)
        ctx_dim = 32
        self.context = nn.Linear(dim, ctx_dim)
        self.blocks = nn.ModuleList(
            [TypedMessageBlock(ds_local, dv, ctx_dim, dim, rbf_bins, r, dropout) for r in radii]
        )
        self.token_norm = nn.ModuleList([nn.LayerNorm(ds_local) for _ in radii])
        self.token_attention = nn.ModuleList(
            [nn.MultiheadAttention(ds_local, heads, dropout=dropout, kdim=dim, vdim=dim, batch_first=True) for _ in radii]
        )
        self.point_head = mlp(ds_local, ds_local, 1, dropout, layers=3)
        self.vote_head = mlp(ds_local, ds_local, dv + 5, dropout, layers=3)
        self.pool_head = mlp(ds_local, ds_local, 1, dropout)
        pooled_dim = 3 * ds_local + 3 * dv + dv + dim
        self.pool_norm = nn.LayerNorm(pooled_dim)
        self.trunk = nn.Sequential(nn.Linear(pooled_dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, 2 * dim), nn.GELU())
        self.rot_embed = nn.Embedding(rot_bins, 2 * dim)
        self.rot_x = mlp(2 * dim, 2 * dim, rot_bins, dropout)
        self.rot_y = mlp(2 * dim, 2 * dim, rot_bins, dropout)
        self.rot_z = mlp(2 * dim, 2 * dim, rot_bins, dropout)
        self.grip = mlp(2 * dim, dim, 2, dropout)
        self.collision = mlp(2 * dim, dim, 2, dropout)
        self.token_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.token_pool = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

    @torch.no_grad()
    def select_local(self, fine: Supports, center: Tensor) -> LocalGeometry:
        """Supports inside the refinement ball N_r(y); falls back to the nearest supports for free-space waypoints."""
        d = (fine.pos - center[:, None]).norm(dim=-1).masked_fill(~fine.mask, float("inf"))
        if self.training:
            noise = torch.rand_like(d)
        else:
            generator = torch.Generator(device=d.device)
            generator.manual_seed(20260703)
            noise = torch.rand(d.shape, device=d.device, generator=generator)
        score = torch.where(d <= self.radius, noise, 2.0 + d)
        count = min(self.num_points, d.shape[1])
        idx = score.topk(count, dim=1, largest=False).indices
        sel = d.gather(1, idx)
        rank = torch.arange(count, device=d.device)[None]
        valid = torch.isfinite(sel) & ((sel <= self.radius) | (rank < self.min_points))
        # in-ball supports come first, so the valid entries form a prefix: drop the common padding
        used = max(int(valid.sum(1).max().item()), 16)
        idx, valid = idx[:, :used], valid[:, :used]
        return LocalGeometry(idx, gather(fine.pos, idx), valid)

    def forward(
        self,
        fine: Supports,
        field: GeometricField,
        center: Tensor,
        tokens: Tensor,
        local: LocalGeometry | None = None,
        rot_teacher: Tensor | None = None,
        avoid: Tensor | None = None,
        avoid_radius: float = 0.0,
        ee: tuple[Tensor, Tensor] | None = None,
    ) -> dict[str, Tensor | LocalGeometry]:
        if local is None:
            local = self.select_local(fine, center)
        b, n = local.idx.shape
        frame = field.frame
        pos, mask = local.pos, local.mask
        sem = gather(fine.sem, local.idx)
        color = gather(fine.color, local.idx)
        normal = gather(fine.normal, local.idx)
        conf = gather(fine.conf, local.idx)
        views = gather(fine.views, local.idx)
        h_g, U_g = interpolate(pos, field.pos, field.mask, [field.h, field.U], k=3)

        delta = pos - center[:, None]
        r = delta.norm(dim=-1)
        direction = delta / r.clamp_min(1e-6)[..., None]
        frame_delta = torch.einsum("bxa,bnx->bna", frame, delta) / self.radius
        scalars = torch.cat([sem, color, conf, views, h_g, radial_basis(r, self.rbf_bins, 2 * self.radius), frame_delta], -1)
        h = self.scalar_norm(self.scalar_in(scalars)).float()
        if self.ee_point is not None and ee is not None:
            h = h + self.ee_point(anchor_features(pos, ee[0], frame, self.rbf_bins, 2 * self.radius)).float()
        init = self.vector_init(h).float().reshape(b, n, 5, self.dv)
        U = self.vector_in(U_g)
        U = U + normal[..., None] * init[:, :, 0, None, :] + direction[..., None] * init[:, :, 1, None, :]
        U = U + torch.einsum("bxa,bnac->bnxc", frame, init[:, :, 2:, :])
        U, _ = vector_norm_scale(U)
        keep = mask[..., None].float()
        h, U = h * keep, U * keep[..., None]

        ctx = self.context(tokens.mean(1))
        pool_idx, pool_dist = neighbor_pool(pairwise_distance(pos, pos, mask), self.pool, exclude_self=True)
        for block, norm, attention, radius, k, stride in zip(self.blocks, self.token_norm, self.token_attention,
                                                             self.radii, self.neighbors, self.strides):
            idx, dist, valid = dilated_neighbors(pool_idx, pool_dist, k, stride, radius, stochastic=self.training)
            if self.use_checkpoint and self.training:
                h, U = checkpoint(block, pos, h, U, mask, frame, idx, dist, valid, ctx, use_reentrant=False)
            else:
                h, U = block(pos, h, U, mask, frame, idx, dist, valid, ctx)
            h = h + attention(norm(h), tokens, tokens, need_weights=False)[0].float() * keep

        point_logits = self.point_head(h).squeeze(-1).float().masked_fill(~mask, -1e4)
        if avoid is not None:  # inference only: the waypoint may not be anchored next to this position
            point_logits = point_logits.masked_fill((pos - avoid[:, None]).norm(dim=-1) < avoid_radius, -1e4)
        coef = self.vote_head(h).float()
        offset = torch.einsum("bnxc,bnc->bnx", U, coef[..., : self.dv]) * 0.02
        offset = offset + normal * coef[..., self.dv, None] * 0.05 + direction * coef[..., self.dv + 1, None] * 0.05
        offset = offset + torch.einsum("bxa,bna->bnx", frame, coef[..., self.dv + 2 :]) * 0.05
        votes = pos + offset

        alpha = masked_softmax(point_logits, mask, dim=-1)
        translation = torch.einsum("bn,bnx->bx", alpha, votes)
        peak = point_logits.argmax(-1)
        peak_pos = gather(pos, peak[:, None]).squeeze(1)
        near = mask & ((pos - peak_pos[:, None]).norm(dim=-1) <= self.peak_radius)
        alpha_peak = masked_softmax(point_logits, near, dim=-1)
        translation_peak = torch.einsum("bn,bnx->bx", alpha_peak, votes)

        # pooled invariant descriptor for orientation, gripper and collision
        pool_w = masked_softmax(self.pool_head(h).squeeze(-1), mask, dim=-1)
        a = alpha.detach()
        pooled_h = torch.cat(
            [
                torch.einsum("bn,bnc->bc", a, h),
                torch.einsum("bn,bnc->bc", pool_w, h),
                h.masked_fill(~mask[..., None], -1e4).max(1).values,
            ],
            -1,
        )
        pooled_U = torch.einsum("bn,bnxc->bxc", a, U)
        frame_proj = torch.einsum("bxa,bxc->bac", frame, pooled_U).reshape(b, 3 * self.dv)
        token_summary = self.token_pool(self.token_query.expand(b, -1, -1), tokens, tokens, need_weights=False)[0].squeeze(1)
        pooled = torch.cat([pooled_h, frame_proj, pooled_U.norm(dim=1), token_summary.float()], -1)
        feat = self.trunk(self.pool_norm(pooled))
        if self.ee_pool is not None and ee is not None:
            rel = anchor_features(center[:, None], ee[0], frame, self.rbf_bins, 2 * self.radius)[:, 0]
            orient = torch.einsum("bxa,bxc->bac", frame.float(), ee[1].float()).reshape(b, 9)
            feat = feat + self.ee_pool(torch.cat([rel, orient], -1))
            if self.ee_euler is not None:
                feat = feat + self.ee_euler(euler_features(frame, ee[1], self.ee_rot_offset))

        logit_x = self.rot_x(feat)
        rx = rot_teacher[:, 0] if rot_teacher is not None else logit_x.argmax(-1)
        feat_y = feat + self.rot_embed(rx)
        logit_y = self.rot_y(feat_y)
        ry = rot_teacher[:, 1] if rot_teacher is not None else logit_y.argmax(-1)
        logit_z = self.rot_z(feat_y + self.rot_embed(ry))
        rot_logits = torch.stack([logit_x, logit_y, logit_z], 1).float()
        return {
            "local": local,
            "point_logits": point_logits,
            "votes": votes,
            "translation": translation,
            "translation_peak": translation_peak,
            "rot_logits": rot_logits,
            "grip_logits": self.grip(feat).float(),
            "collision_logits": self.collision(feat).float(),
        }


class CoarseToFineActionDecoder(nn.Module):
    def __init__(self, grounding: GlobalTranslationGrounding, refinement: WaypointPoseRefinement, cell: Tensor,
                 center_jitter: float) -> None:
        super().__init__()
        self.grounding = grounding
        self.refinement = refinement
        self.register_buffer("cell", cell.clone(), persistent=False)
        self.center_jitter = center_jitter

    @torch.no_grad()
    def choose_center(self, cand: CandidateSet, logits: Tensor, target: Tensor | None, predicted_prob: float) -> tuple[Tensor, Tensor]:
        """Refinement centre: expert candidate (jittered) during training, argmax at inference."""
        predicted = logits.argmax(-1)
        if target is None:
            index = predicted
        else:
            noise = (torch.rand_like(target) * 2 - 1) * self.center_jitter * self.cell
            d = (cand.pos - (target + noise)[:, None]).norm(dim=-1).masked_fill(~cand.mask, float("inf"))
            index = d.argmin(-1)
            if predicted_prob > 0:
                pred_pos = gather(cand.pos, predicted[:, None]).squeeze(1)
                usable = (pred_pos - target).norm(dim=-1) < (self.refinement.radius - 0.03)
                use = usable & (torch.rand(target.shape[0], device=target.device) < predicted_prob)
                index = torch.where(use, predicted, index)
        center = gather(cand.pos, index[:, None]).squeeze(1)
        return index, center

    def forward(
        self,
        field: GeometricField,
        fine: Supports,
        cand: CandidateSet,
        tokens: Tensor,
        target: Tensor | None = None,
        rot_teacher: Tensor | None = None,
        predicted_prob: float = 0.0,
        center_index: Tensor | None = None,
        local: LocalGeometry | None = None,
        logits: Tensor | None = None,
        avoid: Tensor | None = None,
        avoid_radius: tuple[float, float] = (0.0, 0.0),
        ee: tuple[Tensor, Tensor] | None = None,
    ) -> ActionOutput:
        if logits is None:
            logits = self.grounding(field, cand, tokens, ee)
        if avoid is not None:  # inference only: best waypoint away from the given position
            near = (cand.pos - avoid[:, None]).norm(dim=-1) < avoid_radius[0]
            center_index = logits.masked_fill(near | ~cand.mask, -torch.inf).argmax(-1)
        if center_index is None:
            center_index, center = self.choose_center(cand, logits, target, predicted_prob)
        else:
            center = gather(cand.pos, center_index[:, None]).squeeze(1)
        out = self.refinement(fine, field, center, tokens, local=local, rot_teacher=rot_teacher, avoid=avoid,
                              avoid_radius=avoid_radius[1], ee=ee)
        return ActionOutput(
            candidate_logits=logits,
            coarse_index=center_index,
            center=center,
            local=out["local"],
            point_logits=out["point_logits"],
            votes=out["votes"],
            translation=out["translation"],
            translation_peak=out["translation_peak"],
            rot_logits=out["rot_logits"],
            grip_logits=out["grip_logits"],
            collision_logits=out["collision_logits"],
        )
