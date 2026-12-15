"""RLBench success rates in Table 1 task order."""
from __future__ import annotations

import sys
from pathlib import Path

if not __package__:  # Also support python tools/summarize_eval.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.tasks import RLBENCH_TASKS
from tools.metrics import arguments, read_runs, score


def main() -> None:
    args = arguments(RLBENCH_TASKS)
    rates = read_runs(args, args.tasks)
    print(f"RLBench | {args.episodes} episodes/task | {len(rates)} run(s) | SR (%)")
    for task, values in zip(args.tasks, rates.T):
        print(f"{task:36s} {score(values):>12s}")
    print(f"Average ({len(args.tasks)} tasks): {score(rates.mean(axis=1))}")


if __name__ == "__main__":
    main()
