"""Masked geometric prediction (the MGP term in Eq. 13).

Local point patches are removed from the supports that feed the geometric
field; the field computed from the remaining supports has to reconstruct the
relative geometry of every removed patch (point set, normal and the offset of
the patch centroid).  The head is discarded at inference.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from statevla.geometry.fusion import Supports
from statevla.geometry.ops import gather, masked_softmax, pairwise_distance, radial_basis, relative_geometry, select_neighbors

from .geometric_encoder import GeometricField, mlp


class MaskedGeometryHead(nn.Module):
    def __init__(self, ds: int, dv: int, dim: int, patch_centers: int, patch_radius: float, patch_points: int,
                 mask_ratio: float, context_neighbors: int, rbf_bins: int, dropout: float) -> None:
        super().__init__()
        self.dv = dv
        self.patch_centers, self.patch_radius, self.patch_points = patch_centers, patch_radius, patch_points
        self.mask_ratio, self.context_neighbors, self.rbf_bins = mask_ratio, context_neighbors, rbf_bins
        self.pair = nn.Sequential(mlp(ds + dv + rbf_bins + 3, 2 * dim, dim, dropout), nn.GELU())
        self.attention = nn.Linear(dim, 1)
        self.point_head = mlp(dim, 2 * dim, patch_points * (dv + 3), dropout)
        self.normal_head = mlp(dim, dim, dv + 3, dropout)
        self.relation_head = mlp(dim, dim, dv + 3, dropout)

    @torch.no_grad()
    def sample_patches(self, supports: Supports) -> dict[str, Tensor]:
        """Chooses patch centres and returns the point mask and reconstruction targets."""
        b, m, _ = supports.pos.shape
        device = supports.pos.device
        score = torch.rand(b, m, device=device).masked_fill(~supports.mask, 2.0)
        count = min(self.patch_centers, m)
        center_idx = score.topk(count, dim=1, largest=False).indices
        center_valid = gather(supports.mask[..., None], center_idx).squeeze(-1)
        num_masked = max(1, int(round(count * self.mask_ratio)))
        center_idx, center_valid = center_idx[:, :num_masked], center_valid[:, :num_masked]
        centers = gather(supports.pos, center_idx)
        distance = pairwise_distance(centers, supports.pos, supports.mask)  # B,P,M
        removed = (distance <= self.patch_radius).any(1)  # B,M
        idx, dist, valid = select_neighbors(distance, self.patch_points, self.patch_radius)
        valid = valid & center_valid[..., None]
        target_points = gather(supports.pos, idx) - centers[:, :, None]
        weight = valid.float() / valid.float().sum(-1, keepdim=True).clamp_min(1.0)
        normal = torch.einsum("bpk,bpkx->bpx", weight, gather(supports.normal, idx))
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        centroid = torch.einsum("bpk,bpkx->bpx", weight, target_points)
        return {
            "point_mask": ~removed,
            "centers": centers,
            "center_valid": center_valid & valid.any(-1),
            "target_points": target_points,
            "target_valid": valid,
            "target_normal": normal,
            "target_centroid": centroid,
        }

    def forward(self, field: GeometricField, patches: dict[str, Tensor]) -> dict[str, Tensor]:
        centers = patches["centers"]
        b, p, _ = centers.shape
        distance = pairwise_distance(centers, field.pos, field.mask)
        idx, dist, valid = select_neighbors(distance, self.context_neighbors)
        h_j = gather(field.h, idx)
        U_j = gather(field.U, idx)
        delta, dist, direction = relative_geometry(centers, gather(field.pos, idx))
        proj = torch.einsum("bpkxc,bpkx->bpkc", U_j, direction)
        frame_delta = torch.einsum("bxa,bpkx->bpka", field.frame, delta) / (4 * self.patch_radius)
        z = self.pair(torch.cat([h_j, radial_basis(dist, self.rbf_bins, 4 * self.patch_radius), proj, frame_delta], -1))
        weight = masked_softmax(self.attention(z).squeeze(-1), valid, dim=-1)
        context = torch.einsum("bpk,bpkc->bpc", weight, z.float())
        vectors = torch.einsum("bpk,bpkxc->bpxc", weight, U_j)  # equivariant context, B,P,3,dv
        basis = torch.cat([vectors, field.frame[:, None].expand(-1, p, -1, -1)], -1)  # B,P,3,dv+3

        point_coef = self.point_head(context).float().reshape(b, p, self.patch_points, self.dv + 3)
        points = torch.einsum("bpxc,bpnc->bpnx", basis, point_coef) * self.patch_radius
        normal = torch.einsum("bpxc,bpc->bpx", basis, self.normal_head(context).float())
        relation = torch.einsum("bpxc,bpc->bpx", basis, self.relation_head(context).float()) * self.patch_radius
        return {"points": points, "normal": normal, "relation": relation}

    @staticmethod
    def loss(pred: dict[str, Tensor], patches: dict[str, Tensor], normal_weight: float, relation_weight: float) -> Tensor:
        target, valid = patches["target_points"], patches["target_valid"]
        center_valid = patches["center_valid"].float()
        d = torch.cdist(pred["points"].float(), target.float())  # B,P,n_pred,n_target
        forward = d.masked_fill(~valid[:, :, None, :], 1e3).min(-1).values.mean(-1)
        backward = d.min(-2).values
        backward = (backward * valid.float()).sum(-1) / valid.float().sum(-1).clamp_min(1.0)
        chamfer = forward + backward
        normal = pred["normal"] / pred["normal"].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        normal_term = 1.0 - (normal * patches["target_normal"]).sum(-1).abs()
        relation_term = (pred["relation"] - patches["target_centroid"]).abs().sum(-1)
        per_patch = chamfer / 0.02 + normal_weight * normal_term + relation_weight * relation_term / 0.02
        return (per_patch * center_valid).sum() / center_valid.sum().clamp_min(1.0)
