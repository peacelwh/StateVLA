"""Read closed-loop simulation runs without pooling mismatched episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def arguments(tasks: list[str], *, colosseum: bool = False) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path, help="one output directory per repetition")
    parser.add_argument("--tasks", help="comma-separated task names (default: full benchmark)")
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--checkpoint", help="check the checkpoint path recorded by the evaluator")
    parser.add_argument("--precision", choices=("fp32", "bf16"))
    if colosseum:
        parser.add_argument("--variations", type=int, nargs="+", choices=range(15), default=list(range(1, 15)))
    args = parser.parse_args()
    args.tasks = [t.strip() for t in args.tasks.split(",")] if args.tasks else tasks
    if not set(args.tasks) <= set(tasks) or len(set(args.tasks)) != len(args.tasks):
        parser.error("unknown or duplicate task")
    if args.episodes <= 0:
        parser.error("expected a positive episode count")
    if len({d.resolve() for d in args.run_dirs}) != len(args.run_dirs):
        parser.error("duplicate run directory")
    if colosseum and len(set(args.variations)) != len(args.variations):
        parser.error("duplicate variation")
    return args


def read_runs(args: argparse.Namespace, names: list[str]) -> np.ndarray:
    """Return a runs × tasks matrix. Each row must cover the same requested split."""
    runs = []
    expected = None
    for folder in args.run_dirs:
        row = []
        for name in names:
            path = folder / f"{name}.json"
            if not path.is_file():
                raise SystemExit(f"Missing result: {path}")
            result = json.loads(path.read_text())
            if result.get("skipped") or result.get("task") != name:
                raise SystemExit(f"Missing or mismatched task in {path}")
            if hasattr(args, "variations"):
                task, variation = name.rsplit("_", 1)
                if result.get("root_task") != task or int(result.get("variation", -1)) != int(variation):
                    raise SystemExit(f"Incorrect COLOSSEUM condition in {path}")
            settings = (result.get("checkpoint"), result.get("precision"),
                        result.get("start_episode", 0), result.get("episode_length", 25))
            if expected is None:
                expected = settings
            if (settings != expected or (args.checkpoint and settings[0] != args.checkpoint)
                    or (args.checkpoint and settings[2:] != (0, 25))
                    or (args.precision and settings[1] != args.precision)):
                raise SystemExit(f"Incompatible evaluation settings in {path}. Use a separate output directory.")
            rewards = result.get("rewards", [])
            if len(rewards) != args.episodes or not all(value in (0, 100) for value in rewards):
                raise SystemExit(f"Expected {args.episodes} episode rewards on the 0/100 scale in {path}")
            rate = np.mean(rewards)
            if not np.isclose(rate, result.get("success_rate", -1)):
                raise SystemExit(f"Success rate disagrees with episode rewards in {path}")
            row.append(rate)
        runs.append(row)
    return np.asarray(runs)


def score(values: np.ndarray) -> str:
    """Report a standard deviation only when the evaluation was repeated."""
    text = f"{np.mean(values):.1f}"
    if len(values) > 1:
        text += f" ± {np.std(values):.1f}"
    return text
