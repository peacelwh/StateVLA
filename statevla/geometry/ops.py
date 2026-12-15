"""Low-level batched point operations used by the persistent 3D state."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

INF = float("inf")


def gather(values: Tensor, indices: Tensor) -> Tensor:
    """Gather ``values`` [B,M,...] with ``indices`` [B,...] -> [B,...,...]."""
    batch = values.shape[0]
    index_shape = indices.shape[1:]
    feature_shape = values.shape[2:]
    flat = values.reshape(batch, values.shape[1], -1)
    idx = indices.reshape(batch, -1, 1).expand(-1, -1, flat.shape[-1])
    out = torch.gather(flat, 1, idx)
    return out.reshape(batch, *index_shape, *feature_shape)


@torch.no_grad()
def pairwise_distance(query: Tensor, reference: Tensor, reference_mask: Tensor | None = None) -> Tensor:
    """Euclidean distances [B,N,M]; masked references are at +inf."""
    distance = torch.cdist(query.float(), reference.float())
    if reference_mask is not None:
        distance = distance.masked_fill(~reference_mask[:, None, :], INF)
    return distance


@torch.no_grad()
def neighbor_pool(distance: Tensor, pool: int, exclude_self: bool = False) -> tuple[Tensor, Tensor]:
    """The ``pool`` nearest references per query, sorted by distance -> (indices, distances) [B,N,pool]."""
    if exclude_self:
        distance = distance.clone()
        n = min(distance.shape[1], distance.shape[2])
        eye = torch.arange(n, device=distance.device)
        distance[:, eye, eye] = INF
    pool = min(pool, distance.shape[-1])
    dist, idx = distance.topk(pool, dim=-1, largest=False, sorted=True)
    return idx, dist


@torch.no_grad()
def dilated_neighbors(
    pool_idx: Tensor,
    pool_dist: Tensor,
    k: int,
    stride: int = 1,
    radius: float | None = None,
    stochastic: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Metric neighborhood N_r(i) sampled from a sorted neighbor pool.

    Every ``stride``-th entry of the distance-sorted pool is taken (a random
    entry inside each stride window during training), which covers a ball of
    growing radius with a fixed number of neighbours.  Neighbours outside
    ``radius`` are flagged invalid.  Returns (indices, distances, valid).
    """
    pool = pool_idx.shape[-1]
    k = min(k, pool)
    stride = max(1, min(stride, pool // k))
    rank = torch.arange(k, device=pool_idx.device) * stride
    if stochastic and stride > 1:
        rank = rank + torch.randint(0, stride, (*pool_idx.shape[:-1], k), device=pool_idx.device)
        idx = pool_idx.gather(-1, rank)
        dist = pool_dist.gather(-1, rank)
    else:
        idx = pool_idx[..., rank]
        dist = pool_dist[..., rank]
    valid = torch.isfinite(dist)
    if radius is not None:
        valid = valid & (dist <= radius)
    dist = torch.where(torch.isfinite(dist), dist, torch.zeros_like(dist))
    return idx, dist, valid


@torch.no_grad()
def select_neighbors(distance: Tensor, k: int, radius: float | None = None, exclude_self: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """The k nearest references (optionally cut at ``radius``)."""
    idx, dist = neighbor_pool(distance, k, exclude_self)
    return dilated_neighbors(idx, dist, k, 1, radius)


def relative_geometry(pos_i: Tensor, pos_j: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Exact offsets r_ij = p_j - p_i, distances and unit directions for selected pairs.

    ``pos_i`` [B,N,3] and ``pos_j`` [B,N,k,3].  Distances are recomputed from the
    offsets (the matrix used for neighbour search is only accurate to ~1e-4 m).
    """
    rel = pos_j.float() - pos_i.float()[:, :, None]
    dist = rel.norm(dim=-1)
    direction = rel / dist.clamp_min(1e-6)[..., None]
    return rel, dist, direction


def radial_basis(distance: Tensor, bins: int, max_distance: float) -> Tensor:
    centers = torch.linspace(0.0, max_distance, bins, device=distance.device, dtype=distance.dtype)
    bandwidth = max_distance / bins
    return torch.exp(-0.5 * ((distance.clamp(max=max_distance)[..., None] - centers) / bandwidth) ** 2)


def anchor_features(pos: Tensor, anchor: Tensor, frame: Tensor, bins: int, scale: float) -> Tensor:
    """Invariant description of positions [B,N,3] relative to an anchor point [B,3] (the end-effector):
    radial basis of the distance and the offset expressed in the workspace frame, [B,N,bins+3]."""
    delta = anchor[:, None].float() - pos.float()
    local = torch.einsum("bxa,bnx->bna", frame.float(), delta) / scale
    return torch.cat([radial_basis(delta.norm(dim=-1), bins, scale), local.clamp(-3.0, 3.0)], -1)


def zero_linear(in_dim: int, out_dim: int) -> "torch.nn.Linear":
    """Linear layer that starts as the zero map (an added input that leaves the trained function unchanged)."""
    layer = torch.nn.Linear(in_dim, out_dim)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    return layer


def masked_softmax(logits: Tensor, mask: Tensor, dim: int = -1) -> Tensor:
    logits = logits.float().masked_fill(~mask, -1e4)
    prob = torch.softmax(logits, dim=dim) * mask.to(logits.dtype)
    return prob / prob.sum(dim=dim, keepdim=True).clamp_min(1e-8)


def unit(vector: Tensor, eps: float = 1e-6) -> Tensor:
    return vector / vector.norm(dim=-1, keepdim=True).clamp_min(eps)


# ---------------------------------------------------------------------------
# Organised point maps
# ---------------------------------------------------------------------------


def point_map_normals(point_map: Tensor, camera_position: Tensor) -> Tensor:
    """Surface normals of organised point maps.

    point_map: [B,V,3,H,W] workspace-frame points, camera_position: [B,V,3].
    Returns unit normals [B,V,3,H,W] oriented towards the observing camera.
    """
    b, v, _, h, w = point_map.shape
    p = point_map.reshape(b * v, 3, h, w).float()
    padded = F.pad(p, (1, 1, 1, 1), mode="replicate")
    du = padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]
    dv = padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]
    normal = torch.cross(du, dv, dim=1)
    normal = normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-9)
    to_camera = camera_position.reshape(b * v, 3, 1, 1).float() - p
    sign = torch.sign((normal * to_camera).sum(1, keepdim=True))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    return (normal * sign).reshape(b, v, 3, h, w)


def camera_depth(point_map: Tensor, extrinsics: Tensor) -> Tensor:
    """Depth along the optical axis for organised point maps -> [B,V,H,W]."""
    rotation = extrinsics[..., :3, :3].float()
    position = extrinsics[..., :3, 3].float()
    relative = point_map.float() - position[..., None, None]
    # camera coordinates = R^T (p - C); third row of R^T is the third column of R
    axis = rotation[..., :, 2]
    return (relative * axis[..., None, None]).sum(2)


def project_points(points: Tensor, extrinsics: Tensor, intrinsics: Tensor) -> tuple[Tensor, Tensor]:
    """Project workspace points [B,N,3] into every view.

    Returns pixel coordinates [B,V,N,2] as (column, row) and depths [B,V,N].
    Follows the calibrated pinhole model ``d * [u, v, 1]^T = K R^T (p - C)``.
    """
    rotation = extrinsics[..., :3, :3].float()
    position = extrinsics[..., :3, 3].float()
    relative = points[:, None].float() - position[:, :, None]  # B,V,N,3
    camera = torch.einsum("bvji,bvnj->bvni", rotation, relative)  # R^T (p - C)
    homogeneous = torch.einsum("bvij,bvnj->bvni", intrinsics.float(), camera)
    depth = homogeneous[..., 2]
    pixel = homogeneous[..., :2] / depth[..., None].clamp_min(1e-6)
    return pixel, depth


# ---------------------------------------------------------------------------
# Metric voxel pooling
# ---------------------------------------------------------------------------


class VoxelAssignment:
    """Association O_i of valid samples to metric voxels (support sets of Eq. 5)."""

    def __init__(self, points: Tensor, mask: Tensor, weights: Tensor, origin: Tensor, voxel_size: float,
                 max_supports: int | None = None, stochastic: bool = True) -> None:
        batch, count, _ = points.shape
        device = points.device
        self.batch, self.count = batch, count
        coords = torch.floor((points.float() - origin) / voxel_size).long().clamp_(0, 2047)
        key = (coords[..., 0] * 2048 + coords[..., 1]) * 2048 + coords[..., 2]
        key = key + torch.arange(batch, device=device)[:, None] * (2048**3)
        self.flat_mask = mask.reshape(-1)
        unique, self.inverse = torch.unique(key.reshape(-1)[self.flat_mask], return_inverse=True)
        self.num_unique = unique.shape[0]
        self.w = weights.reshape(-1)[self.flat_mask].float()
        self.total = torch.zeros(self.num_unique, device=device).index_add_(0, self.inverse, self.w).clamp_min(1e-8)
        self.batch_index = torch.div(unique, 2048**3, rounding_mode="floor")
        counts = torch.bincount(self.batch_index, minlength=batch)
        offsets = torch.cumsum(counts, 0) - counts
        self.position = torch.arange(self.num_unique, device=device) - offsets[self.batch_index]
        self.width = max(int(counts.max().item()) if self.num_unique > 0 else 1, 1)
        self.mask = torch.zeros(batch, self.width, dtype=torch.bool, device=device)
        self.mask[self.batch_index, self.position] = True
        self.keep = None
        if max_supports is not None and self.width > max_supports:
            if stochastic:
                score = torch.rand(batch, self.width, device=device)
            else:
                generator = torch.Generator(device=device)
                generator.manual_seed(20260702)
                score = torch.rand(batch, self.width, device=device, generator=generator)
            score = score.masked_fill(~self.mask, 2.0)
            self.keep = score.topk(max_supports, dim=1, largest=False).indices.sort(dim=1).values
            self.mask = gather(self.mask[..., None], self.keep).squeeze(-1)

    def pad(self, values: Tensor) -> Tensor:
        """Per-voxel values [U,C] -> padded [B,S,C]."""
        out = torch.zeros(self.batch, self.width, values.shape[-1], device=values.device, dtype=values.dtype)
        out[self.batch_index, self.position] = values
        if self.keep is not None:
            out = gather(out, self.keep)
        return out

    def fuse(self, values: Tensor) -> Tensor:
        """Confidence-weighted mean of per-sample values [B,N,C] -> [B,S,C]."""
        flat = values.reshape(self.batch * self.count, -1)[self.flat_mask]
        out = torch.zeros(self.num_unique, flat.shape[-1], device=flat.device, dtype=torch.float32)
        out.index_add_(0, self.inverse, flat.float() * self.w[:, None])
        return self.pad(out / self.total[:, None])

    def fuse_sparse(self, source: Tensor, source_index: Tensor, source_weight: Tensor) -> Tensor:
        """Fuses values that are linear interpolations of a small source table.

        Every sample n reads ``sum_k source_weight[n,k] * source[source_index[n,k]]``.
        source [T,C]; source_index / source_weight [B,N,K].  The interpolation and the
        voxel average are merged into one sparse product, so per-sample feature
        maps are never materialised.
        """
        k = source_index.shape[-1]
        idx = source_index.reshape(-1, k)[self.flat_mask]
        wgt = source_weight.reshape(-1, k)[self.flat_mask].float() * (self.w / self.total[self.inverse])[:, None]
        rows = self.inverse[:, None].expand(-1, k).reshape(-1)
        with torch.autocast("cuda", enabled=False):
            matrix = torch.sparse_coo_tensor(torch.stack([rows, idx.reshape(-1)]), wgt.reshape(-1),
                                             (self.num_unique, source.shape[0]))
            fused = torch.sparse.mm(matrix, source.float())
        return self.pad(fused)


def bilinear_taps(grid: Tensor, size: int) -> tuple[Tensor, Tensor]:
    """Bilinear taps of normalised coordinates on a ``size`` x ``size`` map (align_corners=False, border).

    grid [...,2] as (x, y) in [-1, 1]; returns flat indices [...,4] (row * size + col) and weights [...,4].
    """
    px = ((grid[..., 0] + 1) * size - 1) / 2
    py = ((grid[..., 1] + 1) * size - 1) / 2
    x0, y0 = torch.floor(px), torch.floor(py)
    wx, wy = px - x0, py - y0
    x0c, x1c = x0.clamp(0, size - 1).long(), (x0 + 1).clamp(0, size - 1).long()
    y0c, y1c = y0.clamp(0, size - 1).long(), (y0 + 1).clamp(0, size - 1).long()
    index = torch.stack([y0c * size + x0c, y0c * size + x1c, y1c * size + x0c, y1c * size + x1c], -1)
    weight = torch.stack([(1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy], -1)
    return index, weight


def interpolate(
    query: Tensor,
    reference: Tensor,
    reference_mask: Tensor,
    values: list[Tensor],
    k: int = 3,
) -> list[Tensor]:
    """Inverse-distance interpolation of reference features at query points."""
    distance = pairwise_distance(query, reference, reference_mask)
    idx, dist, valid = select_neighbors(distance, k)
    weight = valid.float() / (dist + 1e-3)
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
    out = []
    for value in values:
        neighbours = gather(value, idx)
        extra = neighbours.dim() - weight.dim()
        w = weight.reshape(*weight.shape, *([1] * extra)).to(neighbours.dtype)
        out.append((neighbours * w).sum(2))
    return out
