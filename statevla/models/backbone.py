"""PaliGemma vision-language backbone.

The backbone encodes the calibrated camera views together with the language
instruction in a single forward pass.  The SigLIP vision encoder and the
language token embeddings stay frozen; the multi-modal projector and the Gemma
transformer layers are fine-tuned.  Image tokens of the last layer are returned
as view-aligned feature maps that are subsequently lifted onto the fused point
cloud, and the text tokens provide the instruction feature ``q_l``.
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ConvexUpSample(nn.Module):
    """Learned convex upsampling (RAFT); same layout as the BridgeVLA heatmap head."""

    def __init__(self, in_dim: int, out_dim: int, up_ratio: int, up_kernel: int = 3, mask_scale: float = 0.1,
                 hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or 2 * in_dim
        self.in_dim, self.out_dim = in_dim, out_dim
        self.up_ratio, self.up_kernel, self.mask_scale = up_ratio, up_kernel, mask_scale
        self.net_out = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_dim, 3, padding=1),
        )
        mask_dim = (up_ratio**2) * (up_kernel**2)
        self.net_mask = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, mask_dim, 1, padding=0),
        )

    def forward(self, x: Tensor) -> Tensor:
        bs, _, h, w = x.shape
        out_low = self.net_out(x)
        mask = self.mask_scale * self.net_mask(x)
        mask = mask.view(bs, 1, self.up_kernel**2, self.up_ratio, self.up_ratio, h, w)
        mask = torch.softmax(mask.float(), dim=2)
        out = F.unfold(out_low.float(), kernel_size=[self.up_kernel, self.up_kernel], padding=self.up_kernel // 2)
        out = out.view(bs, self.out_dim, self.up_kernel**2, 1, 1, h, w)
        out = torch.sum(out * mask, dim=2)
        out = out.permute(0, 1, 4, 2, 5, 3)
        return out.reshape(bs, self.out_dim, h * self.up_ratio, w * self.up_ratio)


def _load_safetensors_dir(checkpoint_dir: str) -> dict[str, Tensor]:
    from safetensors import safe_open

    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as handle:
        index = json.load(handle)
    params: dict[str, Tensor] = {}
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(os.path.join(checkpoint_dir, shard), framework="pt") as handle:
            for key in handle.keys():
                params[key.replace("module.", "")] = handle.get_tensor(key)
    return params


class PaliGemmaBackbone(nn.Module):
    IMAGE_TOKENS = 256
    GRID = 16
    IMAGE_SIZE = 224

    def __init__(
        self,
        model_path: str,
        pretrain_path: str | None = None,
        freeze_vision: bool = True,
        freeze_language_embeddings: bool = True,
        gradient_checkpointing: bool = False,
        heatmap_head: bool = True,
        load_weights: bool = True,
    ) -> None:
        super().__init__()
        from transformers import AutoTokenizer, PaliGemmaConfig, PaliGemmaForConditionalGeneration

        if load_weights:
            try:
                self.model = PaliGemmaForConditionalGeneration.from_pretrained(
                    model_path, torch_dtype=torch.float32, attn_implementation="sdpa"
                )
            except (ValueError, TypeError):
                self.model = PaliGemmaForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float32)
        else:  # weights are restored from a StateVLA checkpoint afterwards
            config = PaliGemmaConfig.from_pretrained(model_path)
            try:
                self.model = PaliGemmaForConditionalGeneration(config)
            except Exception:
                self.model = PaliGemmaForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.padding_side = "right"
        self.hidden_size = self.model.config.text_config.hidden_size
        self.heatmap_head = ConvexUpSample(self.hidden_size, 1, 14) if heatmap_head else None

        if pretrain_path and load_weights:
            params = _load_safetensors_dir(pretrain_path)
            base = {k: v for k, v in params.items() if not k.startswith("up0.")}
            missing, unexpected = self.model.load_state_dict(base, strict=False)
            print(f"[backbone] loaded pretrain {pretrain_path}: missing={missing} unexpected={unexpected}")
            if self.heatmap_head is not None:
                head = {k.replace("up0.", ""): v for k, v in params.items() if k.startswith("up0.")}
                if head:
                    self.heatmap_head.load_state_dict(head, strict=True)
                    print("[backbone] loaded pretrained heatmap head")

        self.freeze_vision = freeze_vision
        if freeze_vision:
            for p in self.model.vision_tower.parameters():
                p.requires_grad = False
        if freeze_language_embeddings:
            for name, p in self.model.language_model.named_parameters():
                if "embed_tokens" in name or "lm_head" in name:
                    p.requires_grad = False
        if gradient_checkpointing:
            self.model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.model.config.text_config.use_cache = False

    # ------------------------------------------------------------------
    def tokenize(self, instructions: list[str], device: torch.device) -> tuple[Tensor, Tensor]:
        bos = self.tokenizer.bos_token
        texts = [f"{bos}{text.strip()}\n" for text in instructions]
        encoded = self.tokenizer(texts, add_special_tokens=False, padding="longest", return_tensors="pt")
        return encoded["input_ids"].to(device), encoded["attention_mask"].to(device).bool()

    @staticmethod
    def preprocess_images(rgb: Tensor, theta: Tensor | None = None) -> Tensor:
        """uint8/float RGB [N,3,H,W] in [0,255] -> SigLIP input [N,3,224,224].

        ``theta`` [N,2,3] is an optional calibrated affine crop that maps output
        to input normalised coordinates (used as image-space augmentation).
        """
        image = rgb.float() / 255.0
        size = PaliGemmaBackbone.IMAGE_SIZE
        if theta is None:
            image = F.interpolate(image, size=(size, size), mode="bicubic", align_corners=False)
        else:
            grid = F.affine_grid(theta.float(), (image.shape[0], 3, size, size), align_corners=False)
            image = F.grid_sample(image, grid, mode="bicubic", padding_mode="zeros", align_corners=False)
        return (image.clamp(0.0, 1.0) - 0.5) / 0.5

    def forward(self, images: Tensor, input_ids: Tensor, text_mask: Tensor) -> dict[str, Tensor]:
        """images [B,V,3,224,224] (normalised), input_ids/text_mask [B,T]."""
        batch, views = images.shape[:2]
        dtype = self.model.language_model.get_input_embeddings().weight.dtype
        flat = images.flatten(0, 1)
        if self.freeze_vision:
            with torch.no_grad():
                vision = self.model.vision_tower(flat.to(dtype)).last_hidden_state
        else:
            vision = self.model.vision_tower(flat.to(dtype)).last_hidden_state
        image_embeds = self.model.multi_modal_projector(vision)
        image_embeds = image_embeds / math.sqrt(self.hidden_size)
        image_embeds = image_embeds.reshape(batch, views * self.IMAGE_TOKENS, self.hidden_size)
        text_embeds = self.model.language_model.get_input_embeddings()(input_ids)
        embeds = torch.cat([image_embeds, text_embeds.to(image_embeds.dtype)], dim=1)
        keep = torch.cat(
            [torch.ones(batch, views * self.IMAGE_TOKENS, dtype=torch.bool, device=embeds.device), text_mask], dim=1
        )
        length = embeds.shape[1]
        # prefix-style full attention between image and instruction tokens
        attention = torch.zeros(batch, 1, length, length, device=embeds.device, dtype=embeds.dtype)
        attention = attention.masked_fill(~keep[:, None, None, :], torch.finfo(embeds.dtype).min)
        position_ids = torch.arange(length, device=embeds.device)[None].expand(batch, -1)
        out = self.model.language_model.model(
            inputs_embeds=embeds,
            attention_mask=attention,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        )
        hidden = out.last_hidden_state
        tokens = hidden[:, : views * self.IMAGE_TOKENS].reshape(batch, views, self.GRID, self.GRID, self.hidden_size)
        text = hidden[:, views * self.IMAGE_TOKENS :]
        return {"tokens": tokens, "text": text, "text_mask": text_mask}
