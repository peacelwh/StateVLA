"""Distributed behavior-cloning training of StateVLA on replay keyframes.

    torchrun --nproc_per_node=8 -m sim.train --config configs/colosseum.yaml \
        --data-root /path/to/colosseum_train --output-dir runs/colosseum --tasks colosseum
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from sim.dataset import ReplayKeyframeDataset, collate, to_device
from sim.tasks import resolve_tasks
from statevla.config import load_config
from statevla.models import StateVLA


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--tasks", type=str, default="rlbench18")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--init", type=str, default=None, help="initialise model weights from a checkpoint")
    parser.add_argument("--max-steps", type=int, default=None, help="stop after this many steps of the schedule")
    parser.add_argument("--stop-file", type=str, default=None)
    parser.add_argument("opts", nargs="*", help="section.key=value overrides")
    return parser.parse_args()


def trainable_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """State without the frozen pretrained tensors (they are restored from the base weights)."""
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    # lm_head shares its (frozen) weight with the token embedding
    return {k: v for k, v in model.state_dict().items() if k not in frozen and not k.endswith("lm_head.weight")}


def save_checkpoint(path: str, model, optimizer, scheduler, step: int, cfg, full: bool) -> None:
    state = {"step": step, "model": trainable_state(model), "config": cfg.to_dict()}
    if full:
        state["optimizer"] = optimizer.state_dict()
        state["scheduler"] = scheduler.state_dict()
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def build_optimizer(model: StateVLA, cfg) -> torch.optim.Optimizer:
    t = cfg.train
    groups: dict[tuple[float, float], list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pretrained = name.startswith("backbone.")
        lr = t.learning_rate * (1.0 if pretrained else t.head_lr_scale)
        wd = 0.0 if (p.ndim <= 1 or pretrained) else t.weight_decay
        groups.setdefault((lr, wd), []).append(p)
    param_groups = [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in groups.items()]
    # The fused kernel of torch < 2.5 rejects gradients whose strides differ from the parameter's (the 1x1
    # convolutions of the up-sampler produce such gradients under cuDNN); the default implementation applies
    # the same update rule.
    version = tuple(int("".join(ch for ch in part if ch.isdigit()) or 0) for part in torch.__version__.split("+")[0].split(".")[:2])
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8, fused=True if version >= (2, 5) else None)


def lr_lambda(step: int, warmup: int, total: int, floor: float = 0.01) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.opts)
    distributed = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if distributed:
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed * 1000 + rank)
    main_proc = rank == 0

    os.makedirs(args.output_dir, exist_ok=True)
    tasks = resolve_tasks(args.tasks)
    if args.tasks == "gembench":
        tasks = sorted(t for t in os.listdir(args.data_root) if os.path.isdir(os.path.join(args.data_root, t))
                       and (cfg.data.get("taskvars") is None or t in cfg.data.taskvars))
    if main_proc:
        with open(os.path.join(args.output_dir, "config.yaml"), "w") as handle:
            yaml.safe_dump({"config": cfg.to_dict(), "args": vars(args), "tasks": tasks}, handle)
        effective_batch = cfg.train.batch_size * world * cfg.train.accumulate
        print(f"[train] world={world} effective_batch={effective_batch} steps={cfg.train.steps} "
              f"output={args.output_dir}", flush=True)
        if effective_batch != 160:
            print("[train] The paper uses a global batch of 160. Check batch_size and accumulate.", flush=True)

    if args.tasks == "gembench":
        from sim.dataset_gembench import GemBenchKeyframeDataset

        dataset = GemBenchKeyframeDataset(args.data_root, cfg.data.bounds, cfg.data.aug_xyz, cfg.data.aug_yaw,
                                          cfg.data.sample_mode, seed=cfg.seed, rank=rank,
                                          taskvars=cfg.data.get("taskvars"))
    elif os.path.isdir(os.path.join(args.data_root, tasks[0])) and any(
        f.endswith(".npz") for f in os.listdir(os.path.join(args.data_root, tasks[0]))[:50]
    ):
        from sim.dataset_gembench import CompactKeyframeDataset

        dataset = CompactKeyframeDataset(args.data_root, tasks, cfg.data.bounds, cfg.data.aug_xyz, cfg.data.aug_yaw,
                                         cfg.data.sample_mode, seed=cfg.seed, rank=rank,
                                         relabel_near=bool(cfg.data.get("relabel_near", False)),
                                         stage=bool(cfg.model.get("stage_input", False)),
                                         stage_jitter=tuple(cfg.data.get("stage_jitter", [0.0, 0.0])),
                                         list_suffix=str(cfg.data.get("list_suffix", "") or ""),
                                         pair_near=float(cfg.data.get("pair_near", 0.0)),
                                         near_share=float(cfg.data.get("near_share", 0.0)),
                                         near_cap=float(cfg.data.get("near_cap", 5.0)))
    else:
        dataset = ReplayKeyframeDataset(
            args.data_root, tasks, cfg.data.cameras, cfg.data.bounds, cfg.data.aug_xyz, cfg.data.aug_yaw,
            cfg.data.sample_mode, seed=cfg.seed, rank=rank,
            index_cache=os.path.join(args.output_dir, "replay_index.json") if main_proc else None,
        )
    dataset.carry_frame = bool(cfg.data.get("aug_carry_frame", False))
    if main_proc:
        print(f"[train] dataset: {len(dataset)} keyframe samples, workspace perturbation: "
              f"{'re-expression (frame carried)' if dataset.carry_frame else 'physical (fixed frame)'}", flush=True)
    loader = DataLoader(dataset, batch_size=cfg.train.batch_size, num_workers=cfg.data.num_workers, collate_fn=collate,
                        pin_memory=True, persistent_workers=cfg.data.num_workers > 0,
                        prefetch_factor=4 if cfg.data.num_workers > 0 else None)
    iterator = iter(loader)

    model = StateVLA(cfg)
    if cfg.model.get("freeze_backbone", False):
        model.backbone.to(torch.bfloat16)  # frozen and run under bf16 autocast: store it in bf16
    model.to(device)
    if args.init:
        state = torch.load(args.init, map_location="cpu")
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        if main_proc:
            print(f"[train] init from {args.init}: unexpected={unexpected}", flush=True)
    optimizer = build_optimizer(model, cfg)
    total_steps = int(cfg.train.steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_lambda(s, int(cfg.train.warmup_steps), total_steps)
    )
    start_step = 0
    resume = args.resume
    if resume is None and os.path.exists(os.path.join(args.output_dir, "last.pt")):
        resume = os.path.join(args.output_dir, "last.pt")
    if resume:
        state = torch.load(resume, map_location="cpu")
        model.load_state_dict(state["model"], strict=False)
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
        start_step = int(state["step"])
        if main_proc:
            print(f"[train] resumed from {resume} at step {start_step}", flush=True)
        del state

    if main_proc:
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_new = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone."))
        print(f"[train] trainable params: {n_train / 1e6:.1f}M (state modules: {n_new / 1e6:.1f}M)", flush=True)

    net = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if distributed else model
    net.train()
    amp_dtype = torch.bfloat16 if cfg.train.mixed_precision == "bf16" else torch.float32
    accumulate = int(cfg.train.accumulate)
    params = [p for p in model.parameters() if p.requires_grad]
    log_path = os.path.join(args.output_dir, "train_log.jsonl")
    end_step = total_steps if args.max_steps is None else min(total_steps, start_step + args.max_steps)
    window_start, window_samples, running = time.time(), 0, {}
    optimizer.zero_grad(set_to_none=True)

    stopped = False
    for step in range(start_step, end_step):
        progress = step / max(1, total_steps)
        skipped = False
        for _ in range(accumulate):
            batch = to_device(next(iterator), device)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype != torch.float32):
                loss, logs = net(batch, progress)
            if not torch.isfinite(loss):
                skipped = True
                print(f"[train] rank {rank} non-finite loss at step {step}; skipping", flush=True)
                loss = sum((p * 0.0).sum() for p in params[:1])
            (loss / accumulate).backward()
            window_samples += cfg.train.batch_size * world
            for k, v in logs.items():
                running.setdefault(k, []).append(float(v))
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.train.gradient_clip)
        if skipped or not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
        else:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        done = step + 1
        if main_proc and (done % cfg.train.log_every == 0 or done == end_step):
            elapsed = time.time() - window_start
            record = {k: sum(v) / len(v) for k, v in running.items()}
            record.update({"step": done, "lr": scheduler.get_last_lr()[0], "grad_norm": float(grad_norm),
                           "samples_per_s": window_samples / max(elapsed, 1e-6),
                           "mem_gb": torch.cuda.max_memory_allocated(device) / 2**30})
            with open(log_path, "a") as handle:
                handle.write(json.dumps(record) + "\n")
            eta_h = (total_steps - done) * (elapsed / cfg.train.log_every) / 3600
            keys = ["loss", "bc/coarse", "bc/point", "bc/trans", "bc/rot", "bc/coarse_hit", "bc/trans_err_cm",
                    "bc/trans_med_cm", "bc/rot_acc", "bc/rot_near", "bc/grip_acc", "cam/token", "rig/h", "mgp"]
            text = " ".join(f"{k}={record[k]:.3f}" for k in keys if k in record)
            print(f"[{done}/{total_steps}] {text} lr={record['lr']:.2e} gn={record['grad_norm']:.2f} "
                  f"{record['samples_per_s']:.1f} smp/s mem={record['mem_gb']:.1f}G eta={eta_h:.1f}h", flush=True)
            window_start, window_samples, running = time.time(), 0, {}
        if main_proc and (done % cfg.train.save_every == 0 or done == end_step):
            save_checkpoint(os.path.join(args.output_dir, f"model_{done}.pt"), model, optimizer, scheduler, done, cfg, full=False)
            print(f"[train] saved checkpoint at step {done}", flush=True)
        if main_proc and (done % cfg.train.save_last_every == 0 or done == end_step):
            save_checkpoint(os.path.join(args.output_dir, "last.pt"), model, optimizer, scheduler, done, cfg, full=True)
            print(f"[train] saved resume state at step {done}", flush=True)
        if args.stop_file and done % 50 == 0 and os.path.exists(args.stop_file):
            if main_proc:
                save_checkpoint(os.path.join(args.output_dir, "last.pt"), model, optimizer, scheduler, done, cfg, full=True)
                print(f"[train] stop file found, saved last.pt at step {done}", flush=True)
            stopped = True
            break

    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    if main_proc:
        print("[train] stopped" if stopped or end_step < total_steps else "[train] finished", flush=True)


if __name__ == "__main__":
    main()
