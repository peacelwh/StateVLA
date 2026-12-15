"""COLOSSEUM Table 3: average applicable tasks first, then weight each condition equally."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if not __package__:  # Also support python tools/summarize_colosseum.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.tasks import COLOSSEUM_TASKS, COLOSSEUM_UNDEFINED
from tools.metrics import arguments, read_runs, score

CONDITIONS = ["Original", "All Perturbations", "MO-COLOR", "RO-COLOR", "MO-TEXTURE", "RO-TEXTURE", "MO-SIZE",
              "RO-SIZE", "Light Color", "Table Color", "Table Texture", "Distractor", "Background Texture",
              "RLBench", "Camera Pose"]


def main() -> None:
    args = arguments(COLOSSEUM_TASKS, colosseum=True)
    pairs = [(v, t) for v in args.variations for t in args.tasks if v not in COLOSSEUM_UNDEFINED.get(t, ())]
    if not pairs:
        raise SystemExit("No applicable task/condition pairs.")
    rates = read_runs(args, [f"{t}_{v}" for v, t in pairs])
    columns = dict(zip(pairs, rates.T))
    print(f"COLOSSEUM | {args.episodes} episodes/pair | {len(rates)} run(s) | SR (%)")
    print("Condition".ljust(20), *(t[:10].rjust(10) for t in args.tasks), "  Mean")
    means = []
    for v in args.variations:
        cells = [columns.get((v, t)) for t in args.tasks]
        applicable = [c for c in cells if c is not None]
        if not applicable:
            continue
        per_run = np.mean(applicable, axis=0)
        row = ["-" if c is None else f"{np.mean(c):.1f}" for c in cells]
        print(CONDITIONS[v].ljust(20), *(x.rjust(10) for x in row), " ", score(per_run))
        if v != 0:
            means.append(per_run)
    if means:
        print(f"Average ({len(means)} perturbation conditions): {score(np.mean(means, axis=0))}")


if __name__ == "__main__":
    main()
