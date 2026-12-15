"""Camera-invariant task tokens and the language-conditioned relation readout."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from statevla.geometry.ops import gather, radial_basis

from .geometric_encoder import GeometricField, mlp


class TaskTokenLayer(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.field_attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.text_attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.self_attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2, self.norm3, self.norm4 = (nn.LayerNorm(dim) for _ in range(4))
        self.ffn = mlp(dim, 4 * dim, dim, dropout)

    def forward(self, queries: Tensor, keys: Tensor, values: Tensor, key_mask: Tensor, text: Tensor,
                text_mask: Tensor) -> tuple[Tensor, Tensor]:
        q = self.norm1(queries)
        attended, weights = self.field_attention(q, keys, values, key_padding_mask=~key_mask, need_weights=True,
                                                 average_attn_weights=True)
        queries = queries + attended
        q = self.norm2(queries)
        queries = queries + self.text_attention(q, text, text, key_padding_mask=~text_mask, need_weights=False)[0]
        q = self.norm3(queries)
        queries = queries + self.self_attention(q, q, q, need_weights=False)[0]
        queries = queries + self.ffn(self.norm4(queries))
        return queries, weights


class TaskRelationEncoder(nn.Module):
    """Reads (Z, rho) from the geometric field.

    Ordered, instruction-conditioned queries for the task tokens (Eq. 7) attend
    to invariant field descriptors. The relation readout (Eq. 9) pools
    pairwise geometry from the supports selected by these tokens.
    """

    def __init__(self, ds: int, dv: int, lang_dim: int, dim: int, task_tokens: int, relation_tokens: int, heads: int,
                 layers: int, anchors: int, rbf_bins: int, dropout: float) -> None:
        super().__init__()
        self.dim, self.dv, self.anchors, self.rbf_bins = dim, dv, anchors, rbf_bins
        self.task_queries = nn.Parameter(torch.randn(task_tokens, dim) * 0.02)
        self.task_language = nn.Linear(lang_dim, dim)
        self.text_proj = nn.Sequential(nn.LayerNorm(lang_dim), nn.Linear(lang_dim, dim))
        self.key_proj = nn.Sequential(nn.LayerNorm(ds), nn.Linear(ds, dim))
        self.value_proj = nn.Sequential(nn.LayerNorm(ds), nn.Linear(ds, dim))
        self.layers = nn.ModuleList([TaskTokenLayer(dim, heads, dropout) for _ in range(layers)])
        self.task_norm = nn.LayerNorm(dim)

        pair_in = 2 * ds + 3 * dv + rbf_bins + 3
        self.pair_embedding = mlp(pair_in, 2 * dim, dim, dropout)
        self.relation_queries = nn.Parameter(torch.randn(relation_tokens, dim) * 0.02)
        self.relation_condition = nn.Linear(dim + lang_dim, dim)
        self.relation_attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.relation_norm_q = nn.LayerNorm(dim)
        self.relation_ffn = mlp(dim, 4 * dim, dim, dropout)
        self.relation_norm = nn.LayerNorm(dim)

    def forward(self, field: GeometricField, language: Tensor, text: Tensor, text_mask: Tensor,
                extra: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """language [B,Dl] pooled instruction feature, text [B,T,Dl] instruction tokens, extra [B,D] added to the
        queries (step-counter embedding)."""
        b = field.pos.shape[0]
        keys = self.key_proj(field.h)
        values = self.value_proj(field.h)
        text_tokens = self.text_proj(text.float())
        queries = self.task_queries[None].expand(b, -1, -1) + self.task_language(language.float())[:, None]
        if extra is not None:
            queries = queries + extra.float()[:, None]
        weights = None
        for layer in self.layers:
            queries, weights = layer(queries, keys, values, field.mask, text_tokens, text_mask)
        task = self.task_norm(queries).float()

        # anchors: supports that receive the largest task attention
        saliency = weights.float().mean(1).masked_fill(~field.mask, -1.0)  # B,M
        count = min(self.anchors, field.pos.shape[1])
        anchor_idx = saliency.topk(count, dim=1).indices
        pos = gather(field.pos, anchor_idx)
        h = gather(field.h, anchor_idx)
        U = gather(field.U, anchor_idx)
        anchor_mask = gather(field.mask[..., None], anchor_idx).squeeze(-1)
        rel = pos[:, None, :, :] - pos[:, :, None, :]  # B,A,A,3 (i -> j)
        dist = rel.norm(dim=-1)
        direction = rel / dist.clamp_min(1e-6)[..., None]
        inner = torch.einsum("bixc,bjxc->bijc", U, U)
        proj_i = torch.einsum("bixc,bijx->bijc", U, direction)
        proj_j = torch.einsum("bjxc,bijx->bijc", U, direction)
        frame_dir = torch.einsum("bxa,bijx->bija", field.frame, direction)
        descriptor = torch.cat(
            [
                h[:, :, None].expand(-1, -1, count, -1),
                h[:, None].expand(-1, count, -1, -1),
                radial_basis(dist, self.rbf_bins, 1.0),
                inner,
                proj_i,
                proj_j,
                frame_dir,
            ],
            -1,
        )
        pair_tokens = self.pair_embedding(descriptor).reshape(b, count * count, self.dim)
        pair_mask = (anchor_mask[:, :, None] & anchor_mask[:, None, :]).reshape(b, count * count)
        pooled = task.mean(1)
        queries = self.relation_queries[None].expand(b, -1, -1)
        queries = queries + self.relation_condition(torch.cat([pooled, language.float()], -1))[:, None]
        if extra is not None:
            queries = queries + extra.float()[:, None]
        attended = self.relation_attention(self.relation_norm_q(queries), pair_tokens.float(), pair_tokens.float(),
                                           key_padding_mask=~pair_mask, need_weights=False)[0]
        queries = queries + attended
        queries = queries + self.relation_ffn(queries)
        relation = self.relation_norm(queries).float()
        return task, relation, saliency
