"""Typed hierarchical geometric encoding and the SE(3)-equivariant field.

Features are organised by transformation type.  Scalar channels ``h`` are
invariant and vector channels ``U`` ([..., 3, d_v]) are equivariant under a
rigid re-expression ``G`` of the state: ``h -> h``, ``U -> R_G U``.  Every
coefficient that mixes vector channels is computed from invariant quantities
only (distances, inner products, projections), no coordinate-wise
non-linearity or fixed-axis bias touches a vector channel, and the workspace
frame ``E_w`` (gravity and base axes) is itself carried as vector attributes.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from statevla.geometry.fusion import Supports
from statevla.geometry.ops import (
    anchor_features,
    dilated_neighbors,
    gather,
    masked_softmax,
    neighbor_pool,
    pairwise_distance,
    radial_basis,
    relative_geometry,
    zero_linear,
)

ANCHOR_SCALE = 0.5  # metres covered by the radial basis of the end-effector anchor


@dataclass
class GeometricField:
    pos: Tensor  # [B,M,3]
    h: Tensor  # [B,M,ds] invariant scalars
    U: Tensor  # [B,M,3,dv] equivariant vectors
    mask: Tensor  # [B,M]
    frame: Tensor  # [B,3,3] workspace frame carried with the state (columns are axes)

    def select(self, batch_slice) -> "GeometricField":
        return GeometricField(self.pos[batch_slice], self.h[batch_slice], self.U[batch_slice], self.mask[batch_slice], self.frame[batch_slice])


def mlp(in_dim: int, hidden: int, out_dim: int, dropout: float = 0.0, layers: int = 2) -> nn.Sequential:
    mods: list[nn.Module] = []
    cur = in_dim
    for _ in range(layers - 1):
        mods += [nn.Linear(cur, hidden), nn.GELU()]
        if dropout > 0:
            mods.append(nn.Dropout(dropout))
        cur = hidden
    mods.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*mods)


def vector_norm_scale(U: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """Invariant rescaling of vector channels; returns (rescaled U, channel norms)."""
    norms = U.float().norm(dim=-2)  # [...,dv]
    rms = norms.square().mean(-1, keepdim=True).add(eps).sqrt()
    return U / rms[..., None, :], norms / rms


class TypedMessageBlock(nn.Module):
    """Typed message passing with the transformation law in Eq. (8).

    The edge features use distance, channel-wise vector inner products,
    projections onto the relative direction and its workspace coordinates.
    Node features and the instruction context are projected before gathering.
    """

    def __init__(self, ds: int, dv: int, ctx_dim: int, hidden: int, rbf_bins: int, rbf_max: float, dropout: float) -> None:
        super().__init__()
        self.ds, self.dv = ds, dv
        self.rbf_bins, self.rbf_max = rbf_bins, rbf_max
        self.node_i = nn.Linear(ds + ctx_dim, hidden)
        self.node_j = nn.Linear(ds, hidden, bias=False)
        self.pair_geo = nn.Linear(rbf_bins + 3 * dv + 3, hidden, bias=False)
        self.pair = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Linear(hidden, 1 + ds + 3 * dv)
        self.node_norm = nn.LayerNorm(ds + 3 * dv)
        self.node_update = mlp(ds + 3 * dv, 2 * ds, ds + 3 * dv, dropout)
        self.w0 = nn.Linear(dv, dv, bias=False)
        self.gate = nn.Linear(ds + dv, dv)

    def forward(self, pos: Tensor, h: Tensor, U: Tensor, mask: Tensor, frame: Tensor, idx: Tensor, dist: Tensor,
                valid: Tensor, ctx: Tensor) -> tuple[Tensor, Tensor]:
        b, m, k = idx.shape
        ds, dv = self.ds, self.dv
        _, dist, direction = relative_geometry(pos, gather(pos, idx))
        U_j = gather(U, idx)  # B,M,k,3,dv
        inner = torch.einsum("bmxc,bmkxc->bmkc", U, U_j)
        proj_i = torch.einsum("bmxc,bmkx->bmkc", U, direction)
        proj_j = torch.einsum("bmkxc,bmkx->bmkc", U_j, direction)
        frame_dir = torch.einsum("bxa,bmkx->bmka", frame, direction)
        geo = torch.cat([radial_basis(dist, self.rbf_bins, self.rbf_max), inner, proj_i, proj_j, frame_dir], dim=-1)
        node = self.node_i(torch.cat([h, ctx[:, None].expand(-1, m, -1)], -1))
        z = self.pair(node[:, :, None] + gather(self.node_j(h), idx) + self.pair_geo(geo))
        out = self.head(z)
        tau = masked_softmax(out[..., 0], valid, dim=-1)  # invariant attention weight
        weighted = out[..., 1:].float() * tau[..., None]
        h = h + weighted[..., :ds].sum(2)

        coef = weighted[..., ds:].reshape(b, m, k, 3, dv)
        vectors = self.w0(U).float() + U * coef[..., 0, :].sum(2)[:, :, None, :]
        vectors = vectors + (U_j * coef[..., 1, None, :]).sum(2)
        vectors = vectors + torch.einsum("bmkx,bmkc->bmxc", direction, coef[..., 2, :])

        frame_proj = torch.einsum("bxa,bmxc->bmac", frame, vectors).reshape(b, m, 3 * dv)
        update = self.node_update(self.node_norm(torch.cat([h, frame_proj], -1))).float()
        h = h + update[..., :ds]
        vectors = vectors + torch.einsum("bxa,bmac->bmxc", frame, update[..., ds:].reshape(b, m, 3, dv))
        vectors, norms = vector_norm_scale(vectors)
        gate = torch.sigmoid(self.gate(torch.cat([h, norms], -1)).float())
        vectors = vectors * gate[:, :, None, :]
        keep = mask[..., None].float()
        return h * keep, vectors * keep[..., None]


class HierarchicalGeometricEncoder(nn.Module):
    """Multi-scale aggregation over metric neighborhoods, Eq. (6)."""

    def __init__(self, in_dim: int, ds: int, dv: int, radii: list[float], neighbors: list[int], strides: list[int],
                 rbf_bins: int, dropout: float, use_checkpoint: bool = True, ee_anchor: bool = False) -> None:
        super().__init__()
        self.ds, self.dv = ds, dv
        self.radii, self.neighbors, self.strides, self.rbf_bins = radii, neighbors, strides, rbf_bins
        self.use_checkpoint = use_checkpoint
        self.scalar_in = mlp(in_dim, 2 * ds, ds, dropout)
        # end-effector anchor (position of the calibrated wrist view): every support knows where it lies
        # relative to the gripper, as an invariant attribute
        self.ee_in = zero_linear(rbf_bins + 3, ds) if ee_anchor else None
        self.normal_weight = nn.Parameter(torch.randn(dv) * 0.5)
        self.frame_weight = nn.Parameter(torch.randn(3, dv) * 0.5)
        self.node_j = nn.ModuleList([nn.Linear(ds, ds) for _ in radii])
        self.pair_geo = nn.ModuleList([nn.Linear(rbf_bins + 3 + 3, ds, bias=False) for _ in radii])
        self.pair = nn.ModuleList([nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(ds, ds), nn.GELU()) for _ in radii])
        self.head = nn.ModuleList([nn.Linear(ds, ds + 5 * dv) for _ in radii])
        self.norm = nn.LayerNorm(ds)
        self.gate = nn.Linear(ds + dv, dv)

    def scale(self, index: int, pos: Tensor, h: Tensor, normal: Tensor, frame: Tensor, idx: Tensor,
              valid: Tensor) -> tuple[Tensor, Tensor]:
        """Phi_s: invariant coefficients, vector outputs as combinations of input vectors and directions."""
        b, m, k = idx.shape
        ds, dv = self.ds, self.dv
        _, dist, direction = relative_geometry(pos, gather(pos, idx))
        normal_j = gather(normal, idx)
        geo = torch.cat(
            [
                radial_basis(dist, self.rbf_bins, self.radii[index]),
                (normal[:, :, None] * direction).sum(-1, keepdim=True),
                (normal_j * direction).sum(-1, keepdim=True),
                (normal[:, :, None] * normal_j).sum(-1, keepdim=True),
                torch.einsum("bxa,bmkx->bmka", frame, direction),
            ],
            -1,
        )
        z = self.pair[index](gather(self.node_j[index](h), idx) + self.pair_geo[index](geo))
        weight = valid.float() / valid.float().sum(-1, keepdim=True).clamp_min(1.0)
        out = self.head[index](z).float() * weight[..., None]
        coef = out[..., ds:].reshape(b, m, k, 5, dv)
        vectors = torch.einsum("bmkx,bmkc->bmxc", direction, coef[..., 0, :])
        vectors = vectors + torch.einsum("bmkx,bmkc->bmxc", normal_j, coef[..., 1, :])
        vectors = vectors + torch.einsum("bxa,bmac->bmxc", frame, coef[..., 2:, :].sum(2))
        return out[..., :ds].sum(2), vectors

    def forward(self, supports: Supports, frame: Tensor, pool_idx: Tensor, pool_dist: Tensor,
                ee: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
        pos, mask, normal = supports.pos, supports.mask, supports.normal
        attributes = torch.cat([supports.sem, supports.color, supports.conf, supports.views], -1)
        h = self.scalar_in(attributes).float()
        if self.ee_in is not None and ee is not None:
            h = h + self.ee_in(anchor_features(pos, ee[0], frame, self.rbf_bins, ANCHOR_SCALE)).float()
        U = normal[..., None] * self.normal_weight + torch.einsum("bxa,ac->bxc", frame, self.frame_weight)[:, None]
        for index, (radius, k, stride) in enumerate(zip(self.radii, self.neighbors, self.strides)):
            idx, _, valid = dilated_neighbors(pool_idx, pool_dist, k, stride, radius, stochastic=self.training)
            if self.use_checkpoint and self.training:
                dh, dU = checkpoint(self.scale, index, pos, h, normal, frame, idx, valid, use_reentrant=False)
            else:
                dh, dU = self.scale(index, pos, h, normal, frame, idx, valid)
            h, U = h + dh, U + dU
        h = self.norm(h).float()
        U, norms = vector_norm_scale(U)
        U = U * torch.sigmoid(self.gate(torch.cat([h, norms], -1)).float())[:, :, None, :]
        keep = mask[..., None].float()
        return h * keep, U * keep[..., None]


class TransformationStructuredField(nn.Module):
    """Hierarchical lifting followed by typed message passing: P0 -> F (Eq. 8)."""

    def __init__(self, in_dim: int, ds: int, dv: int, ctx_dim: int, hidden: int, geometric_radii: list[float],
                 geometric_neighbors: list[int], geometric_strides: list[int], field_radii: list[float],
                 field_neighbors: list[int], field_strides: list[int], pool: int, rbf_bins: int,
                 dropout: float, use_checkpoint: bool = True, ee_anchor: bool = False) -> None:
        super().__init__()
        self.hierarchical = HierarchicalGeometricEncoder(in_dim, ds, dv, geometric_radii, geometric_neighbors,
                                                        geometric_strides, rbf_bins, dropout, use_checkpoint, ee_anchor)
        self.field_strides, self.pool = field_strides, pool
        self.blocks = nn.ModuleList(
            [TypedMessageBlock(ds, dv, ctx_dim, hidden, rbf_bins, radius, dropout) for radius in field_radii]
        )
        self.field_radii, self.field_neighbors = field_radii, field_neighbors
        self.use_checkpoint = use_checkpoint

    def forward(self, supports: Supports, frame: Tensor, ctx: Tensor, point_mask: Tensor | None = None,
                ee: tuple[Tensor, Tensor] | None = None) -> GeometricField:
        mask = supports.mask if point_mask is None else (supports.mask & point_mask)
        if point_mask is not None:
            supports = Supports(supports.pos, mask, supports.sem, supports.color, supports.normal, supports.conf, supports.views)
        pool_idx, pool_dist = neighbor_pool(pairwise_distance(supports.pos, supports.pos, mask), self.pool, exclude_self=True)
        h, U = self.hierarchical(supports, frame, pool_idx, pool_dist, ee)
        for block, radius, k, stride in zip(self.blocks, self.field_radii, self.field_neighbors, self.field_strides):
            idx, dist, valid = dilated_neighbors(pool_idx, pool_dist, k, stride, radius, stochastic=self.training)
            if self.use_checkpoint and self.training:
                h, U = checkpoint(block, supports.pos, h, U, mask, frame, idx, dist, valid, ctx, use_reentrant=False)
            else:
                h, U = block(supports.pos, h, U, mask, frame, idx, dist, valid, ctx)
        return GeometricField(supports.pos, h, U, mask, frame)
