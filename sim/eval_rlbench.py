"""Closed-loop RLBench evaluation using the BridgeVLA simulation stack.

The default evaluation covers 25 episodes per task. Each JSON file records
the individual rewards and their mean on the 0–100 success scale.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Value

import numpy as np
import torch


def setup_paths() -> None:
    """Makes the simulator glue of the BridgeVLA repository ($BRIDGEVLA_ROOT) importable."""
    root = os.environ.get("BRIDGEVLA_ROOT")
    assert root and os.path.isdir(root), "set BRIDGEVLA_ROOT to a checkout of the BridgeVLA repository"
    for path in (os.path.join(root, "finetune"), os.path.join(root, "finetune", "RLBench")):
        if path not in sys.path:
            sys.path.insert(0, path)
    # this repository stays first on the path
    code_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if code_root in sys.path:
        sys.path.remove(code_root)
    sys.path.insert(0, code_root)
    os.environ.setdefault("BRIDGEVLA_DISABLE_TENSORBOARD", "1")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--eval-datafolder", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--episode-length", type=int, default=25)
    parser.add_argument("--device", default="0", help="GPU index, or \"cpu\"")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32",
                        help="arithmetic of the model on a GPU (bf16: bf16 backbone under bf16 autocast)")
    parser.add_argument("opts", nargs="*", help="section.key=value overrides of the stored configuration")
    args = parser.parse_args()
    setup_paths()

    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.backend.utils import task_file_to_task_class
    from yarr.utils.rollout_generator import RolloutGenerator

    from bridgevla.libs.peract.helpers import utils as peract_utils
    from utils.custom_rlbench_env import CustomMultiTaskRLBenchEnv2 as CustomMultiTaskRLBenchEnv
    from utils.rlbench_planning import EndEffectorPoseViaPlanning2 as EndEffectorPoseViaPlanning

    from sim.agent import StateVLAAgent, load_model
    from sim.light_demos import install as light_demos

    light_demos(("rlbench.utils",))
    device = f"cuda:{args.device}" if str(args.device).isdigit() else str(args.device)
    on_gpu = device.startswith("cuda")
    low = on_gpu and args.precision == "bf16"
    precision = "bf16" if low else "fp32"
    if on_gpu and not low:  # float32 means float32: no TF32 in matmuls or cuDNN convolutions either
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model, cfg = load_model(args.checkpoint, device, args.opts, half=low)
    cameras = list(cfg.data.cameras)
    agent = StateVLAAgent(model, cameras, device, amp=low)

    size = int(cfg.data.image_size)
    obs_config = peract_utils.create_obs_config(cameras, [size, size], method_name="")
    action_mode = MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete())
    task_classes = [task_file_to_task_class(task) for task in args.tasks]
    env = CustomMultiTaskRLBenchEnv(
        task_classes=task_classes,
        observation_config=obs_config,
        action_mode=action_mode,
        dataset_root=args.eval_datafolder,
        episode_length=args.episode_length,
        headless=True,
        swap_task_every=args.episodes,
        include_lang_goal_in_obs=True,
        time_in_state=True,
        record_every_n=-1,
    )
    env.eval = True
    env.launch()

    os.makedirs(args.out_dir, exist_ok=True)
    generator = RolloutGenerator(device)
    step_signal = Value("i", -1)
    try:
        for task in args.tasks:
            rewards, lengths, goals = [], [], []
            start = time.time()
            for episode in range(args.start_episode, args.start_episode + args.episodes):
                rollout = []
                for transition in generator.generator(
                    step_signal=step_signal, env=env, agent=agent, episode_length=args.episode_length, timesteps=1,
                    eval=True, eval_demo_seed=episode, record_enabled=False,
                ):
                    rollout.append(transition)
                reward = float(rollout[-1].reward) if rollout else 0.0
                rewards.append(reward)
                lengths.append(len(rollout))
                goals.append(str(env._lang_goal))
                print(f"[eval] {task} ep {episode} reward {reward:.0f} len {len(rollout)} | {env._lang_goal}", flush=True)
            result = {
                "task": task,
                "checkpoint": args.checkpoint,
                "start_episode": args.start_episode, "episode_length": args.episode_length,
                "success_rate": float(np.mean(rewards)),
                "rewards": rewards,
                "lengths": lengths,
                "goals": goals,
                "seconds": time.time() - start,
                "precision": precision,
            }
            with open(os.path.join(args.out_dir, f"{task}.json"), "w") as handle:
                json.dump(result, handle, indent=1)
            print(f"[eval] finished {task}: {result['success_rate']:.1f}", flush=True)
    finally:
        env.shutdown()


if __name__ == "__main__":
    main()
