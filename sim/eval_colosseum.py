"""Closed-loop COLOSSEUM evaluation of a StateVLA checkpoint.

Task names follow the benchmark convention ``<root_task>_<variation_index>``;
the variation index selects one of the perturbation factors of the task.

If the scene of a test episode cannot be set up after the previous episode (the simulator raises a placement or
waypoint error inside ``reset_to_demo``), the simulator is restarted and the same test episode is loaded again (at most
RESET_RETRIES times). Restarted episode ids are listed in the result file (``simulator_restarts``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Value

import numpy as np

RESET_RETRIES = 2


def setup_paths() -> None:
    """Makes the simulator glue of the BridgeVLA repository ($BRIDGEVLA_ROOT) importable."""
    root = os.environ.get("BRIDGEVLA_ROOT")
    assert root and os.path.isdir(root), "set BRIDGEVLA_ROOT to a checkout of the BridgeVLA repository"
    paths = (
        os.path.join(root, "finetune"),
        os.path.join(root, "finetune", "Colosseum"),
        os.path.join(root, "finetune", "Colosseum", "robot-colosseum"),
    )
    for path in paths:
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
    parser.add_argument("--tasks", nargs="+", required=True, help="<root_task>_<variation index>")
    parser.add_argument("--eval-dataroot", required=True, help="folder with <root_task>/<root_task>_<idx>")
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

    from colosseum import TASKS_PY_FOLDER
    from colosseum.rlbench.utils import name_to_class
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.backend.exceptions import TaskEnvironmentError
    from yarr.utils.rollout_generator import RolloutGenerator

    from bridgevla.libs.peract.helpers import utils as peract_utils
    from utils.custom_rlbench_env import CustomMultiTaskRLBenchEnv2 as CustomMultiTaskRLBenchEnv
    from utils.rlbench_planning import EndEffectorPoseViaPlanning2 as EndEffectorPoseViaPlanning

    from sim.agent import StateVLAAgent, load_model
    from sim.tasks import COLOSSEUM_UNDEFINED
    from sim.light_demos import install as light_demos

    light_demos(("rlbench.utils", "utils.colosseum_utils"))  # the Colosseum task environment reads the latter
    device = f"cuda:{args.device}" if str(args.device).isdigit() else str(args.device)
    on_gpu = device.startswith("cuda")
    low = on_gpu and args.precision == "bf16"
    precision = "bf16" if low else "fp32"
    if on_gpu and not low:  # float32 means float32: no TF32 in matmuls or cuDNN convolutions either
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model, cfg = load_model(args.checkpoint, device, args.opts, half=low)
    cameras = list(cfg.data.cameras)
    agent = StateVLAAgent(model, cameras, device, amp=low)
    size = int(cfg.data.image_size)
    obs_config = peract_utils.create_obs_config(cameras, [size, size], method_name="")
    os.makedirs(args.out_dir, exist_ok=True)
    generator = RolloutGenerator(device)
    step_signal = Value("i", -1)

    def make_env(base: str, data_root: str, variation: int):
        env = CustomMultiTaskRLBenchEnv(
            task_classes=[name_to_class(base, TASKS_PY_FOLDER)],
            observation_config=obs_config,
            action_mode=MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()),
            dataset_root=data_root,
            episode_length=args.episode_length,
            headless=True,
            swap_task_every=args.episodes,
            include_lang_goal_in_obs=True,
            time_in_state=True,
            record_every_n=-1,
            base_cfg_name=[base],
            task_class_variation_idx=[variation],
        )
        env.eval = True
        env.launch()
        return env

    for task in args.tasks:
        base = "_".join(task.split("_")[:-1])
        variation = int(task.split("_")[-1])
        out_path = os.path.join(args.out_dir, f"{task}.json")
        data_root = os.path.join(args.eval_dataroot, base)
        if variation in COLOSSEUM_UNDEFINED.get(base, set()):
            with open(out_path, "w") as handle:
                json.dump({"task": task, "skipped": True}, handle)
            print(f"[eval] skip {task}: no evaluation episodes (factor not applicable)", flush=True)
            continue
        if not os.path.isdir(os.path.join(data_root, task)):
            raise FileNotFoundError(os.path.join(data_root, task))
        env = make_env(base, data_root, variation)
        rewards, lengths, restarts = [], [], []
        start = time.time()
        try:
            for episode in range(args.start_episode, args.start_episode + args.episodes):
                for attempt in range(RESET_RETRIES + 1):
                    rollout = []
                    try:
                        for transition in generator.generator(
                            step_signal=step_signal, env=env, agent=agent, episode_length=args.episode_length,
                            timesteps=1, eval=True, eval_demo_seed=episode, record_enabled=False,
                        ):
                            rollout.append(transition)
                        break
                    except TaskEnvironmentError as error:
                        if rollout or attempt == RESET_RETRIES:  # only a failed scene set-up is retried
                            raise
                        print(f"[eval] {task} ep {episode}: reset failed ({error.__cause__ or error}); "
                              f"restarting the simulator (attempt {attempt + 2})", flush=True)
                        restarts.append(episode)
                        env.shutdown()
                        env = None
                        env = make_env(base, data_root, variation)
                reward = float(rollout[-1].reward) if rollout else 0.0
                rewards.append(reward)
                lengths.append(len(rollout))
                print(f"[eval] {task} ep {episode} reward {reward:.0f} len {len(rollout)} | {env._lang_goal}", flush=True)
        finally:
            if env is not None:
                env.shutdown()
        result = {"task": task, "root_task": base, "variation": variation, "checkpoint": args.checkpoint,
                  "start_episode": args.start_episode, "episode_length": args.episode_length,
                  "success_rate": float(np.mean(rewards)), "rewards": rewards, "lengths": lengths,
                  "simulator_restarts": restarts, "seconds": time.time() - start,
                  "precision": precision}
        with open(out_path, "w") as handle:
            json.dump(result, handle, indent=1)
        print(f"[eval] finished {task}: {result['success_rate']:.1f}", flush=True)


if __name__ == "__main__":
    main()
