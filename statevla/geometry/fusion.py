"""Calibrated feature lifting and metric support fusion (Sec. "Persistent 3D State Construction")."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .ops import VoxelAssignment, bilinear_taps, gather, point_map_normals


@dataclass
class Supports:
    """Point-supported state: fused metric supports and their attributes."""

    pos: Tensor  # [B,S,3]
    mask: Tensor  # [B,S]
    sem: Tensor  # [B,S,C] fused vision-language feature
    color: Tensor  # [B,S,3]
    normal: Tensor  # [B,S,3] confidence-weighted workspace-frame normal
    conf: Tensor  # [B,S,1] fused confidence
    views: Tensor  # [B,S,1] number of contributing views (normalised)

    def index(self, idx: Tensor) -> "Supports":
        return Supports(
            gather(self.pos, idx),
            gather(self.mask[..., None], idx).squeeze(-1),
            gather(self.sem, idx),
            gather(self.color, idx),
            gather(self.normal, idx),
            gather(self.conf, idx),
            gather(self.views, idx),
        )

    def select(self, batch_slice) -> "Supports":
        return Supports(*(getattr(self, name)[batch_slice] for name in ("pos", "mask", "sem", "color", "normal", "conf", "views")))

    def transformed(self, rotation: Tensor, translation: Tensor) -> "Supports":
        """Rigid re-expression G.(p, h, U) = (R p + t, h, R U) of the supports."""
        pos = torch.einsum("bij,bsj->bsi", rotation, self.pos) + translation[:, None]
        normal = torch.einsum("bij,bsj->bsi", rotation, self.normal)
        return Supports(pos, self.mask, self.sem, self.color, normal, self.conf, self.views)


def identity_pixel_grid(batch: int, views: int, height: int, width: int, device) -> Tensor:
    ys = (torch.arange(height, device=device, dtype=torch.float32) * 2 + 1) / height - 1
    xs = (torch.arange(width, device=device, dtype=torch.float32) * 2 + 1) / width - 1
    grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij")[::-1], dim=-1)  # (x, y)
    return grid[None, None].expand(batch, views, -1, -1, -1)


class CalibratedFeatureLifter(nn.Module):
    """Lifts view-aligned VLM features onto a fused point cloud (Eqs. 4-5).

    Every valid depth sample is already expressed in the common robot workspace
    by the calibrated unprojection of Eq. (4).  Its feature is read from the
    view feature map at the corresponding RGB coordinate, and samples that fall
    into the same metric voxel are merged with confidence weights
    given by the absolute cosine of the incidence angle, clipped to [0.05, 1].
    Invalid samples have zero weight.
    Two resolutions are kept: full-resolution supports that are re-read by the
    waypoint-centered refinement, and at most ``max_supports`` supports that
    carry the global geometric field.
    """

    def __init__(
        self,
        vlm_dim: int,
        semantic_dim: int,
        detail_dim: int,
        bounds: list[float],
        fine_voxel: float,
        coarse_voxel: float,
        max_supports: int,
        use_heatmap: bool = True,
        max_fine_supports: int = 24000,
    ) -> None:
        super().__init__()
        from statevla.models.backbone import ConvexUpSample

        self.register_buffer("bounds", torch.tensor(bounds, dtype=torch.float32), persistent=False)
        self.fine_voxel, self.coarse_voxel = fine_voxel, coarse_voxel
        self.max_supports = max_supports
        self.max_fine_supports = max_fine_supports
        self.token_norm = nn.LayerNorm(vlm_dim)
        self.token_proj = nn.Linear(vlm_dim, semantic_dim)
        self.detail_in = nn.Linear(vlm_dim, 512)
        self.detail_up = ConvexUpSample(512, detail_dim, up_ratio=8, hidden_dim=512)
        self.use_heatmap = use_heatmap
        self.out_dim = semantic_dim + detail_dim + (1 if use_heatmap else 0)

    def forward(
        self,
        tokens: Tensor,
        heatmap: Tensor | None,
        point_map: Tensor,
        rgb: Tensor,
        extrinsics: Tensor,
        grid: Tensor | None = None,
        view_mask: Tensor | None = None,
    ) -> tuple[Supports, Supports]:
        """tokens [B,V,g,g,D] view-aligned VLM features -> (fine supports, global supports)."""
        b, v, _, h, w = point_map.shape
        g = tokens.shape[2]
        device = point_map.device
        if grid is None:
            grid = identity_pixel_grid(b, v, h, w, device)
        grid = grid.float()

        lo, hi = self.bounds[:3], self.bounds[3:]
        points = point_map.float().permute(0, 1, 3, 4, 2)  # B,V,H,W,3
        valid = ((points > lo) & (points < hi)).all(-1) & torch.isfinite(points).all(-1)
        valid = valid & (grid.abs() <= 1.0).all(-1)
        if view_mask is not None:
            valid = valid & view_mask[:, :, None, None]

        camera_position = extrinsics[..., :3, 3].float()
        normals = point_map_normals(point_map, camera_position).permute(0, 1, 3, 4, 2)
        view_dir = camera_position[:, :, None, None] - points
        view_dir = view_dir / view_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        # Downweight grazing views before metric fusion (Eq. 5).
        cosine = (normals * view_dir).sum(-1).abs()
        weight = cosine.clamp(0.05, 1.0) * valid.float()

        n = v * h * w
        origin = lo - 1e-4
        assign = VoxelAssignment(points.reshape(b, n, 3), valid.reshape(b, n), weight.reshape(b, n), origin,
                                 self.fine_voxel, self.max_fine_supports, self.training)

        # f_{v,u}: bilinear read-out of the token map at the RGB coordinate of every depth sample,
        # merged with the confidence-weighted voxel average of Eq. (5)
        normed = self.token_norm(tokens.float())
        sem_table = self.token_proj(normed).reshape(b * v * g * g, -1)
        taps, tap_weight = bilinear_taps(grid, g)  # B,V,H,W,4
        view_offset = (torch.arange(b * v, device=device) * g * g).reshape(b, v, 1, 1, 1)
        sem = assign.fuse_sparse(sem_table, (taps + view_offset).reshape(b, n, 4), tap_weight.reshape(b, n, 4))

        detail = self.detail_in(normed).permute(0, 1, 4, 2, 3).reshape(b * v, -1, g, g)
        dense = [self.detail_up(detail)]
        if self.use_heatmap:
            assert heatmap is not None
            heat = heatmap.reshape(b * v, 1, *heatmap.shape[-2:]).float()
            heat = heat - heat.flatten(1).mean(1)[:, None, None, None]
            heat = heat / heat.flatten(1).std(1).clamp_min(1e-3)[:, None, None, None]
            dense.append(heat)
        flat_grid = grid.reshape(b * v, h, w, 2)
        dense = [F.grid_sample(d.float(), flat_grid, mode="bilinear", padding_mode="border", align_corners=False) for d in dense]
        dense = torch.cat(dense, 1).reshape(b, v, -1, h, w).permute(0, 1, 3, 4, 2).reshape(b, n, -1)

        view_onehot = torch.eye(v, device=device)[None, :, None, None].expand(b, v, h, w, v)
        f_feat = {
            "sem": torch.cat([sem, assign.fuse(dense)], -1),
            "color": assign.fuse(rgb.float().permute(0, 1, 3, 4, 2).reshape(b, n, 3) / 255.0),
            "normal": assign.fuse(normals.reshape(b, n, 3)),
            "views": assign.fuse(view_onehot.reshape(b, n, v)),
        }
        f_pos = assign.fuse(points.reshape(b, n, 3))
        f_total = assign.pad(assign.total[:, None])
        fine = self._pack(f_pos, assign.mask, f_feat, f_total, v)

        coarse_assign = VoxelAssignment(f_pos, assign.mask, f_total.squeeze(-1), origin, self.coarse_voxel,
                                        self.max_supports, self.training)
        c_feat = {name: coarse_assign.fuse(value) for name, value in f_feat.items()}
        c_pos = coarse_assign.fuse(f_pos)
        c_total = coarse_assign.pad(coarse_assign.total[:, None])
        coarse = self._pack(c_pos, coarse_assign.mask, c_feat, c_total, v)
        return fine, coarse

    @staticmethod
    def _pack(pos: Tensor, mask: Tensor, feat: dict[str, Tensor], total: Tensor, num_views: int) -> Supports:
        normal = feat["normal"]
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        views = (feat["views"] > 1e-6).float().sum(-1, keepdim=True) / num_views
        conf = 1.0 - torch.exp(-total)
        m = mask[..., None].float()
        return Supports(pos * m, mask, feat["sem"] * m, feat["color"] * m, normal * m, conf * m, views * m)
