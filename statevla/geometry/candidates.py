"""Surface-supported and observed-free candidate waypoints for coarse grounding (Eq. 10)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .ops import camera_depth, pairwise_distance, project_points


@dataclass
class CandidateSet:
    pos: Tensor  # [B,J,3] lattice cell centres
    mask: Tensor  # [B,J] valid = surface-supported or verified free
    surface: Tensor  # [B,J] chi_surf
    free: Tensor  # [B,J] chi_free
    min_dist: Tensor  # [B,J] distance to the nearest fused support
    distance: Tensor  # [B,J,M] candidate-to-support distances (reused by the decoder)

    def transformed(self, rotation: Tensor, translation: Tensor) -> "CandidateSet":
        pos = torch.einsum("bij,bsj->bsi", rotation, self.pos) + translation[:, None]
        return CandidateSet(pos, self.mask, self.surface, self.free, self.min_dist, self.distance)

    def select(self, batch_slice) -> "CandidateSet":
        return CandidateSet(*(getattr(self, n)[batch_slice] for n in ("pos", "mask", "surface", "free", "min_dist", "distance")))


class WorkspaceCandidateBuilder(nn.Module):
    """Discretises the bounded workspace into a coarse lattice.

    A cell is surface-supported when its centre lies within ``tau_surf`` of a
    fused support.  A cell is verified free when at least ``min_rays``
    calibrated depth rays pass through it before reaching the measured surface
    (with a margin ``tau_free``).  Unknown cells are masked from the candidate
    softmax, so off-surface approach waypoints are allowed without treating
    unobserved space as free.
    """

    def __init__(self, bounds: list[float], grid_size: int, tau_surf: float | None = None,
                 tau_free: float = 0.02, min_rays: int = 1) -> None:
        super().__init__()
        bounds_t = torch.tensor(bounds, dtype=torch.float32)
        lo, hi = bounds_t[:3], bounds_t[3:]
        cell = (hi - lo) / grid_size
        axes = [lo[i] + (torch.arange(grid_size, dtype=torch.float32) + 0.5) * cell[i] for i in range(3)]
        centers = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("cell", cell, persistent=False)
        self.grid_size = grid_size
        self.tau_surf = float(tau_surf if tau_surf is not None else 0.5 * cell.norm())
        self.tau_free = tau_free
        self.min_rays = min_rays

    @torch.no_grad()
    def forward(
        self,
        support_pos: Tensor,
        support_mask: Tensor,
        point_map: Tensor,
        extrinsics: Tensor,
        intrinsics: Tensor,
        view_mask: Tensor | None = None,
    ) -> CandidateSet:
        b = support_pos.shape[0]
        v, h, w = point_map.shape[1], point_map.shape[-2], point_map.shape[-1]
        pos = self.centers[None].expand(b, -1, -1)
        distance = pairwise_distance(pos, support_pos, support_mask)  # B,J,M
        min_dist = distance.min(-1).values
        min_dist = torch.where(torch.isfinite(min_dist), min_dist, torch.full_like(min_dist, 2.0))
        surface = min_dist <= self.tau_surf

        depth_map = camera_depth(point_map, extrinsics)  # B,V,H,W
        pixel, depth = project_points(pos, extrinsics, intrinsics)  # B,V,J,2 / B,V,J
        col = pixel[..., 0].round().long()
        row = pixel[..., 1].round().long()
        inside = (col >= 0) & (col < w) & (row >= 0) & (row < h) & (depth > 1e-3)
        flat_index = (row.clamp(0, h - 1) * w + col.clamp(0, w - 1)).reshape(b, v, -1)
        measured = depth_map.reshape(b, v, -1).gather(2, flat_index)
        seen_free = inside & torch.isfinite(measured) & (depth < measured - self.tau_free)
        if view_mask is not None:
            seen_free = seen_free & view_mask[:, :, None]
        free = seen_free.sum(1) >= self.min_rays
        mask = surface | free
        return CandidateSet(pos, mask, surface, free, min_dist, distance)

    @torch.no_grad()
    def nearest_valid(self, candidates: CandidateSet, target: Tensor) -> Tensor:
        """Index j* of the valid candidate nearest to the expert translation."""
        d = (candidates.pos - target[:, None]).norm(dim=-1)
        d = d.masked_fill(~candidates.mask, float("inf"))
        return d.argmin(-1)
