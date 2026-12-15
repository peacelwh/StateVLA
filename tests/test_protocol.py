"""CPU checks for the paper configuration and aggregation of synthetic episode outcomes."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from sim.tasks import COLOSSEUM_TASKS, COLOSSEUM_UNDEFINED, RLBENCH_TASKS
from statevla.config import NOOP_RADIUS, load_config
from tools import summarize_colosseum, summarize_eval, summarize_gembench


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def summary(self, module, *options):
        output = io.StringIO()
        with patch.object(sys, "argv", ["summary", str(self.root), *options]), redirect_stdout(output):
            module.main()
        return output.getvalue()

    def record(self, task, successes, variation=None, precision="fp32"):
        name = task if variation is None else f"{task}_{variation}"
        result = dict(task=name, checkpoint="test.pt", precision=precision, success_rate=4 * successes,
                      rewards=[100] * successes + [0] * (25 - successes))
        if variation is not None:
            result.update(root_task=task, variation=variation)
        (self.root / f"{name}.json").write_text(json.dumps(result))

    def test_training_defaults(self):
        for name in ("rlbench", "gembench", "colosseum"):
            cfg = load_config(f"configs/{name}.yaml")
            self.assertEqual(cfg.train.steps, 8050 if name == "gembench" else 20000)
            self.assertEqual(cfg.train.batch_size * cfg.train.accumulate * 8, 160)
            self.assertEqual(cfg.train.warmup_steps, 500)
            self.assertAlmostEqual(cfg.train.learning_rate, 8e-5)
            self.assertAlmostEqual(cfg.train.learning_rate * cfg.train.head_lr_scale, 2e-4)
            self.assertTrue(cfg.model.freeze_vision and cfg.model.freeze_language_embeddings)
            self.assertFalse(cfg.model.freeze_backbone)
            self.assertEqual(cfg.model.stage_input, name != "gembench")
            self.assertEqual(cfg.model.candidate_grid, 16)
            self.assertEqual(cfg.model.rot_bins, 72)
            self.assertEqual(cfg.model.peak_radius, 0.02)
            self.assertEqual((cfg.loss.camera, cfg.loss.rigid, cfg.loss.masked_geometry), (1, 1, 1))
        self.assertEqual(NOOP_RADIUS, 0.12)

    def test_rlbench_requires_full_split(self):
        for task in RLBENCH_TASKS[:-1]:
            self.record(task, 0)
        with self.assertRaisesRegex(SystemExit, "Missing result"):
            self.summary(summarize_eval)
        self.record(RLBENCH_TASKS[-1], 25)
        self.assertIn("Average (18 tasks): 5.6", self.summary(summarize_eval))
        self.record(RLBENCH_TASKS[0], 25, precision="bf16")
        with self.assertRaisesRegex(SystemExit, "Incompatible"):
            self.summary(summarize_eval)

    def test_mismatched_rewards(self):
        self.record("close_jar", 10)
        path = self.root / "close_jar.json"
        row = json.loads(path.read_text())
        row["success_rate"] += 4
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(SystemExit, "disagrees"):
            self.summary(summarize_eval, "--tasks", "close_jar")

    def test_colosseum_weights_conditions_equally(self):
        count = 0
        for task in COLOSSEUM_TASKS:
            for variation in range(15):
                if variation not in COLOSSEUM_UNDEFINED.get(task, ()):
                    self.record(task, 25 if variation in (0, 5) else 0, variation)
                    count += int(variation != 0)
        self.assertEqual(count, 235)
        for opts in ([], ["--variations", *map(str, range(15))]):
            output = self.summary(summarize_colosseum, *opts)
            self.assertIn("Average (14 perturbation conditions): 7.1", output)
        (self.root / "hockey_14.json").unlink()
        with self.assertRaisesRegex(SystemExit, "Missing result"):
            self.summary(summarize_colosseum)

    def test_gembench_requires_matching_seeds(self):
        for i, (split, _) in enumerate(summarize_gembench.LEVELS):
            (self.root / f"taskvars_{split}.json").write_text('["task"]')
            folder = self.root / "seed0" / split / "task"
            folder.mkdir(parents=True)
            row = json.dumps({"success": int(i == 0)})
            (folder / "result.json").write_text((row + "\n") * 20)
        args = ("--assets", str(self.root))
        self.assertIn("Average (4 levels): 25.0", self.summary(summarize_gembench, *args))
        other = self.root / "seed1"
        other.mkdir()
        (self.root / "seed0" / "train").rename(other / "train")
        with self.assertRaisesRegex(SystemExit, "Incomplete"):
            self.summary(summarize_gembench, *args)
        self.assertNotIn("Average", self.summary(summarize_gembench, *args, "--partial"))


if __name__ == "__main__":
    unittest.main()
