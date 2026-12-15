"""GemBench Table 2: average task variations within each level, then average L1–L4 per seed."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.metrics import score

LEVELS = [("train", "L1"), ("test_l2", "L2"), ("test_l3", "L3"), ("test_l4", "L4")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with seed*/<split>/<taskvar>/result.json")
    parser.add_argument("--assets", type=Path, required=True, help="folder with taskvars_<split>.json")
    parser.add_argument("--per-task", action="store_true")
    parser.add_argument("--episodes", type=int, default=20, help="episodes per task variation")
    parser.add_argument("--partial", action="store_true", help="show progress without reporting an incomplete average")
    args = parser.parse_args()
    seeds = sorted(d for d in args.root.glob("seed*") if d.is_dir())
    if not seeds or args.episodes <= 0:
        parser.error("expected seed directories and a positive episode count")
    levels = []
    complete = True
    for split, label in LEVELS:
        taskvars = json.loads((args.assets / f"taskvars_{split}.json").read_text())
        if not taskvars or len(set(taskvars)) != len(taskvars):
            parser.error(f"empty or duplicate task variations for {split}")
        rows = []
        for seed in seeds:
            rates = []
            for task in taskvars:
                path = seed / split / task / "result.json"
                lines = path.read_text().splitlines() if path.is_file() else []
                records = [json.loads(line) for line in lines if line.strip()]
                ids = [r.get("episode_id", i) for i, r in enumerate(records)]
                if len(set(ids)) != len(ids):
                    parser.error(f"duplicate episode in {path}")
                outcomes = [float(r["success"]) for r in records]
                if len(outcomes) > args.episodes or not all(x in (0, 1) for x in outcomes):
                    parser.error(f"unexpected episode count or success flag in {path}")
                if len(outcomes) == args.episodes:
                    rates.append(100 * np.mean(outcomes))
            if len(rates) != len(taskvars):
                complete = False
                print(f"{seed.name} {label}: {len(rates)}/{len(taskvars)} task variations complete")
            else:
                rows.append(rates)
        if len(rows) == len(seeds):
            values = np.asarray(rows)
            if args.per_task:
                for task, column in zip(taskvars, values.T):
                    print(f"    {label} {task:45s} {score(column)}")
            levels.append(values.mean(axis=1))
            print(f"{label}: {score(levels[-1])} ({len(seeds)} seeds)")
    if complete:
        print(f"Average (4 levels): {score(np.mean(levels, axis=0))}")
    elif not args.partial:
        raise SystemExit("Incomplete GemBench split. Finish all levels for the same seeds before averaging.")


if __name__ == "__main__":
    main()
