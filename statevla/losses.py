"""Behavior cloning and the structured auxiliary objectives of Eq. (13)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from statevla.geometry.candidates import CandidateSet
from statevla.geometry.ops import gather

if TYPE_CHECKING:
    from statevla.models.action_decoder import ActionOutput


def soft_cross_entropy(logits: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """-sum q log p over the valid entries; ``target`` is a distribution over valid entries."""
    logp = torch.log_softmax(logits.float().masked_fill(~mask, -1e4), dim=-1)
    return -(target * logp).masked_fill(~mask, 0.0).sum(-1)


def bin_distance(a: Tensor, b: Tensor, bins: int) -> Tensor:
    d = (a - b).abs() % bins
    return torch.minimum(d, bins - d)


def gaussian_target(distance: Tensor, sigma: float | Tensor, mask: Tensor) -> Tensor:
    logit = -0.5 * (distance / sigma) ** 2
    logit = logit.masked_fill(~mask, -1e4)
    return torch.softmax(logit, dim=-1) * mask.float()


def circular_target(center: Tensor, bins: int, sigma: float) -> Tensor:
    """Distribution over ``bins`` circular bins around the continuous bin coordinate ``center`` ([...] -> [..., bins]).

    ``sigma > 0``: circular Gaussian of that width (in bins).  ``sigma == 0``: the two neighbouring bins share the
    mass linearly (one-hot when the angle sits on a bin centre).
    """
    center = center.float()
    if sigma > 0:
        index = torch.arange(bins, device=center.device, dtype=torch.float32)
        d = (index - center[..., None]).abs() % bins
        d = torch.minimum(d, bins - d)
        return torch.softmax(-0.5 * (d / sigma) ** 2, dim=-1)
    lower = torch.floor(center)
    upper_mass = (center - lower).clamp(0.0, 1.0)
    lower = lower.long() % bins
    q = torch.zeros(*center.shape, bins, device=center.device, dtype=torch.float32)
    q.scatter_add_(-1, lower[..., None], (1.0 - upper_mass)[..., None])
    q.scatter_add_(-1, ((lower + 1) % bins)[..., None], upper_mass[..., None])
    return q


def js_divergence(logits_a: Tensor, logits_b: Tensor) -> Tensor:
    """Jensen-Shannon divergence between categorical predictions (last dim)."""
    pa, pb = torch.softmax(logits_a.float(), -1), torch.softmax(logits_b.float(), -1)
    mean = 0.5 * (pa + pb)
    kl_a = (pa * (torch.log(pa.clamp_min(1e-8)) - torch.log(mean.clamp_min(1e-8)))).sum(-1)
    kl_b = (pb * (torch.log(pb.clamp_min(1e-8)) - torch.log(mean.clamp_min(1e-8)))).sum(-1)
    return 0.5 * (kl_a + kl_b)


def behavior_cloning(out: ActionOutput, cand: CandidateSet, target: dict[str, Tensor], cfg, cell: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
    """Behavior cloning: coarse candidate likelihood, refined translation, categorical orientation, gripper and collision."""
    x = target["trans"].float()
    # coarse: (soft) likelihood of the nearest valid candidates
    d_c = (cand.pos - x[:, None]).norm(dim=-1)
    q_c = gaussian_target(d_c, cfg.coarse_sigma * float(cell.mean()), cand.mask)
    coarse = soft_cross_entropy(out.candidate_logits, q_c, cand.mask)

    # fine: support-level attention alpha_i and per-support translation hypotheses
    mask = out.local.mask
    d_p = (out.local.pos - x[:, None]).norm(dim=-1)
    q_p = gaussian_target(d_p, cfg.point_sigma, mask)
    point = soft_cross_entropy(out.point_logits, q_p, mask)
    vote_err = (out.votes - x[:, None]).abs().sum(-1)
    near = (mask & (d_p < 0.06)).float()
    vote = (q_p * vote_err).sum(-1) + (near * vote_err).sum(-1) / near.sum(-1).clamp_min(1.0)
    trans = F.smooth_l1_loss(out.translation, x, beta=0.01, reduction="none").sum(-1)

    mode = str(cfg.get("rotation_target", "hard"))
    if mode != "hard" and target.get("rot_cont") is not None:
        # soft bins around the continuous angle: a perturbed yaw next to a bin edge is not an arbitrary 0/1 label
        q_r = circular_target(target["rot_cont"], out.rot_logits.shape[-1],
                              float(cfg.get("rotation_sigma", 0.6)) if mode == "gaussian" else 0.0)
        rot = -(q_r * torch.log_softmax(out.rot_logits.float(), dim=-1)).sum(-1).sum(-1)
    else:
        rot = sum(F.cross_entropy(out.rot_logits[:, i], target["rot"][:, i], reduction="none") for i in range(3))
    grip = F.cross_entropy(out.grip_logits, target["grip"], reduction="none")
    coll = F.cross_entropy(out.collision_logits, target["collision"], reduction="none")

    total = (
        cfg.coarse * coarse
        + cfg.point * point
        + cfg.vote * vote
        + cfg.translation * trans
        + cfg.rotation * rot
        + cfg.gripper * grip
        + cfg.collision * coll
    ).mean()
    with torch.no_grad():
        pred_center = gather(cand.pos, out.candidate_logits.argmax(-1)[:, None]).squeeze(1)
        logs = {
            "coarse": coarse.mean(),
            "point": point.mean(),
            "vote": vote.mean(),
            "trans": trans.mean(),
            "rot": rot.mean(),
            "grip": grip.mean(),
            "coll": coll.mean(),
            "coarse_err_cm": (pred_center - x).norm(dim=-1).mean() * 100,
            "coarse_hit": ((pred_center - x).norm(dim=-1) < 0.12).float().mean(),
            "trans_err_cm": (out.translation_peak - x).norm(dim=-1).mean() * 100,
            "trans_med_cm": (out.translation_peak - x).norm(dim=-1).median() * 100,
            "rot_acc": (out.rot_logits.argmax(-1) == target["rot"]).all(-1).float().mean(),
            "rot_near": (bin_distance(out.rot_logits.argmax(-1), target["rot"], out.rot_logits.shape[-1]) <= 1).all(-1).float().mean(),
            "grip_acc": (out.grip_logits.argmax(-1) == target["grip"]).float().mean(),
        }
    return total, logs


def token_consistency(z_a: Tensor, z_b: Tensor) -> Tensor:
    """Mean squared distance between ordered, normalised task tokens."""
    za = F.normalize(z_a.float(), dim=-1)
    zb = F.normalize(z_b.float(), dim=-1)
    return (za - zb).square().sum(-1).mean()


def action_consistency(out_a: ActionOutput, out_b: ActionOutput, translation_weight: float) -> Tensor:
    """Action consistency in Eq. (13): translation L1 and categorical Jensen-Shannon divergences."""
    trans = (out_a.translation - out_b.translation).abs().sum(-1)
    rot = js_divergence(out_a.rot_logits, out_b.rot_logits).sum(-1)
    grip = js_divergence(out_a.grip_logits, out_b.grip_logits)
    coll = js_divergence(out_a.collision_logits, out_b.collision_logits)
    return (translation_weight * trans + rot + grip + coll).mean()
