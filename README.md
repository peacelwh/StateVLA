<h1 align="center">StateVLA: Persistent 3D State Learning for Geometry-Grounded Vision-Language-Action Models</h1>

<p align="center">
  <b>Wenhao Li<sup>1,2</sup>, Changfeng Sun<sup>3</sup>, Yuhao Wei<sup>2,4</sup>, Liang Han<sup>3,*</sup>, Yilong Yin<sup>1,5</sup>, Liqiang Nie<sup>3</sup></b>
</p>

<p align="center">
  <sup>1</sup>School of Software, Shandong University &nbsp;&nbsp;
  <sup>2</sup>Shenzhen Loop Area Institute<br>
  <sup>3</sup>School of Computer Science and Technology, Harbin Institute of Technology (Shenzhen)<br>
  <sup>4</sup>Xidian University &nbsp;&nbsp;
  <sup>5</sup>Shandong Key Laboratory of Static Traffic Large Model &nbsp;&nbsp;
  <sup>*</sup>Corresponding author
</p>

<p align="center">
  <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-b31b1b">
  <a href="https://huggingface.co/datasets/Bluexxx/StateVLA-COLOSSEUM-data"><img alt="Dataset: StateVLA-COLOSSEUM-data" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-StateVLA--COLOSSEUM--data-yellow"></a>
  <a href="https://huggingface.co/Bluexxx/StateVLA-COLOSSEUM"><img alt="Model: StateVLA-COLOSSEUM" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-StateVLA--COLOSSEUM-yellow"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-green"></a>
</p>

Official implementation of **StateVLA** (AAAI 2027).

StateVLA lifts vision-language features from calibrated RGB-D views onto a fused point cloud.
It represents the scene with camera-invariant task tokens and an SE(3)-equivariant geometric field.
A coarse-to-fine decoder selects a waypoint in the workspace and predicts the end-effector pose from nearby geometry.

## Paper results

Success rates (SR) are percentages. Mean ranks refer to the methods compared in each paper table.

| Benchmark | Evaluation set | Mean SR (%) ↑ | Mean rank ↓ |
| --- | --- | ---: | ---: |
| RLBench (Table 1) | 18 tasks | **89.3** | 1.78 |
| GemBench (Table 2) | 4 levels | **52.1** | — |
| COLOSSEUM (Table 3) | 14 perturbation conditions | **71.0** | 1.07 |

<details>
<summary>RLBench · Table 1</summary>

| Task | Simulator ID | SR (%) |
| --- | --- | ---: |
| Close Jar | `close_jar` | 100.0 |
| Drag Stick | `reach_and_drag` | 100.0 |
| Insert Peg | `insert_onto_square_peg` | 72.0 |
| Meat off Grill | `meat_off_grill` | 100.0 |
| Open Drawer | `open_drawer` | 100.0 |
| Place Cups | `place_cups` | 48.0 |
| Place Wine | `place_wine_at_rack_location` | 92.0 |
| Push Buttons | `push_buttons` | 100.0 |
| Put in Cupboard | `put_groceries_in_cupboard` | 84.0 |
| Put in Drawer | `put_item_in_drawer` | 100.0 |
| Put in Safe | `put_money_in_safe` | 100.0 |
| Screw Bulb | `light_bulb_in` | 96.0 |
| Slide Block | `slide_block_to_color_target` | 92.0 |
| Sort Shape | `place_shape_in_shape_sorter` | 64.0 |
| Stack Blocks | `stack_blocks` | 88.0 |
| Stack Cups | `stack_cups` | 80.0 |
| Sweep to Dustpan | `sweep_to_dustpan_of_size` | 92.0 |
| Turn Tap | `turn_tap` | 100.0 |
| **Mean** | | **89.3** |

</details>

<details>
<summary>GemBench · Table 2</summary>

| L1 | L2 | L3 | L4 | Mean SR (%) |
| ---: | ---: | ---: | ---: | ---: |
| 92.5 | 67.0 | 45.5 | 3.4 | **52.1** |

</details>

<details>
<summary>COLOSSEUM · Table 3</summary>

| Condition | Applicable tasks | SR (%) |
| --- | ---: | ---: |
| All Perturbations | 20 | 42.6 |
| MO-COLOR | 20 | 75.4 |
| RO-COLOR | 13 | 70.2 |
| MO-TEXTURE | 10 | 72.4 |
| RO-TEXTURE | 7 | 63.4 |
| MO-SIZE | 17 | 73.2 |
| RO-SIZE | 8 | 67.5 |
| Light Color | 20 | 75.0 |
| Table Color | 20 | 76.0 |
| Table Texture | 20 | 75.6 |
| Distractor | 20 | 72.2 |
| Background Texture | 20 | 78.0 |
| RLBench | 20 | 77.6 |
| Camera Pose | 20 | 75.0 |
| **Mean across 14 conditions** | | **71.0** |

Each condition averages the success rates of tasks for which the benchmark defines that perturbation.
The overall score weights the 14 condition means equally, before rounding. The condition named
**RLBench** belongs to COLOSSEUM. The separate 18-task RLBench benchmark appears in Table 1.

</details>

### Core design ablation (Table 4)

| Variant | RLBench | COLO-Cam | GemBench |
| --- | ---: | ---: | ---: |
| Rendering-only | 86.2 | 71.8 | 50.0 |
| + Persistent 3D State (Entangled) | 87.0 | 72.6 | 50.6 |
| + State Factorization | 87.6 | 74.2 | 51.0 |
| + SE(3)-Equivariant Field | 88.8 | 74.6 | 51.9 |
| **Full StateVLA** | **89.3** | **75.0** | **52.1** |

Each row adds one component. The last row adds coarse-to-fine decoding.
COLO-Cam is the Camera Pose condition in Table 3.

## Installation

The simulation scripts target Linux with CUDA, Bash 4 or later, and `xvfb-run`. The training environment
uses Python 3.10, PyTorch 2.5.1 with CUDA 12.1, and Transformers 4.51.3.

```bash
git clone https://github.com/peacelwh/StateVLA.git
cd StateVLA
conda create -n statevla python=3.10 -y
conda activate statevla
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For RLBench and COLOSSEUM, follow the [BridgeVLA](https://github.com/BridgeVLA/BridgeVLA) simulator
setup for CoppeliaSim 4.1, PyRep, RLBench, YARR and robot-colosseum. Set `BRIDGEVLA_ROOT` to the
checkout containing `finetune/`. GemBench uses the [official benchmark client](https://github.com/vlc-robot/robot-3dlotus).

### Backbone weights

Obtain access to [PaliGemma-3B](https://huggingface.co/google/paligemma-3b-pt-224) and sign in with
`hf auth login`. Run the following commands from the StateVLA repository root.

```bash
export BRIDGEVLA_ROOT=/path/to/BridgeVLA
hf download google/paligemma-3b-pt-224 --local-dir checkpoints/paligemma-3b-pt-224
hf download LPY/BridgeVLA --repo-type dataset --include "checkpoints/pretrain/*.safetensors" \
    "checkpoints/pretrain/model.safetensors.index.json" --local-dir checkpoints/_bridgevla
ln -s _bridgevla/checkpoints/pretrain checkpoints/bridgevla_pretrain
```

StateVLA checkpoints omit frozen tensors. Keep both weight directories for evaluation.

## Data preparation

| Benchmark | Training data | Evaluation data |
| --- | --- | --- |
| RLBench | [18 tasks, 100 demonstrations per task](https://huggingface.co/datasets/LPY/BridgeVLA_RLBench_TRAIN_BUFFER) | [Test episodes](https://huggingface.co/datasets/LPY/BridgeVLA_RLBench_EVAL_DATA) |
| COLOSSEUM | [20-task replay buffer](https://huggingface.co/datasets/LPY/BridgeVLA_COLOSSEUM_TRAIN_BUFFER) | [Perturbation episodes](https://huggingface.co/datasets/LPY/BridgeVLA_COLOSSEUM_EVAL_DATA) |
| GemBench | [Training keysteps](https://github.com/vlc-robot/robot-3dlotus) | Official L1–L4 task variation lists |

**RLBench and COLOSSEUM.** Extract each training buffer into a separate directory with
`<task>/<index>.replay` files. Use only trusted replay files, as they contain Python pickles.
The following example prepares RLBench. For COLOSSEUM, set `BUFFER` to the COLOSSEUM buffer and
`TRAIN=data/colosseum_train`, then run both commands again.

```bash
BUFFER=/path/to/rlbench_buffer
TRAIN=data/rlbench_train
python -m tools.convert_replay --src "$BUFFER" --dst "$TRAIN"
python -m tools.replay_meta --replay "$BUFFER" --out "$TRAIN"
```

The [COLOSSEUM dataset card](https://huggingface.co/datasets/Bluexxx/StateVLA-COLOSSEUM-data)
describes the calibrated samples and the three training index files.

**GemBench.** Use only the official training split for conversion. The benchmark contains
16 training tasks and 44 held-out tasks.

```bash
python -m tools.convert_gembench --src /path/to/train/keysteps_bbox/seed0 \
    --instructions /path/to/taskvars_instructions_new.json --dst data/gembench_train
```

## Training

StateVLA initializes PaliGemma-3B from BridgeVLA and uses the heatmap head as an additional support feature.
SigLIP and the token embeddings stay frozen. AdamW updates the backbone at a peak learning rate of
`8e-5` and the state modules at `2e-4`, with 500 warm-up steps followed by cosine decay.
The global batch size is 160.

| Configuration | Optimizer steps | Keyframe step input |
| --- | ---: | --- |
| [RLBench](configs/rlbench.yaml) | 20,000 | Yes |
| [COLOSSEUM](configs/colosseum.yaml) | 20,000 | Yes |
| [GemBench](configs/gembench.yaml) | 8,050 | No |

The examples use eight GPUs with 20 samples per GPU. For four GPUs, use four processes and
append `train.accumulate=2` to keep the same global batch. The paper uses eight A800 or four H100 GPUs.

```bash
bash scripts/train.sh rlbench data/rlbench_train runs/rlbench "0,1,2,3,4,5,6,7"
bash scripts/train.sh colosseum data/colosseum_train runs/colosseum "0,1,2,3,4,5,6,7"
torchrun --nproc_per_node=8 -m sim.train --config configs/gembench.yaml \
    --data-root data/gembench_train --output-dir runs/gembench --tasks gembench
```

The trainer resumes from `last.pt` in the output directory. Use a fresh directory for each new training run.
The [model card](https://huggingface.co/Bluexxx/StateVLA-COLOSSEUM) documents the COLOSSEUM configuration
and per-task results.

## Evaluation

The decoder scores a 16 × 16 × 16 workspace grid and refines the pose using local geometry.
If a prediction repeats the current gripper pose and state, the decoder searches for the highest-scoring
valid waypoint at least 12 cm from the gripper.

### RLBench and COLOSSEUM

Extract the test episodes to separate roots. For COLOSSEUM, each applicable pair has a
`<task>/<task>_<variation>/` directory. The launchers use FP32 inference and 25 episodes per
task or applicable task–condition pair. RLBench averages the 18 task success rates.
COLOSSEUM uses conditions 1–14 and excludes the unperturbed setting.

```bash
export RLBENCH_EVAL_DATA=/path/to/rlbench_eval
bash scripts/eval_rlbench.sh runs/rlbench/model_20000.pt runs/eval/rlbench "0 1 2 3 4 5 6 7" 25

export COLOSSEUM_EVAL_DATA=/path/to/colosseum_eval
bash scripts/eval_colosseum.sh runs/colosseum/model_20000.pt runs/eval/colosseum "0 1 2 3 4 5 6 7" 25
```

The launchers save episode rewards in JSON and write `summary.txt`. Reuse the output directory to
resume an interrupted evaluation. Use a new directory for a different checkpoint, configuration or
repetition. To aggregate completed runs, pass one or more output directories to the corresponding command.

```bash
python -m tools.summarize_eval runs/eval/rlbench
python -m tools.summarize_colosseum runs/eval/colosseum
```

### GemBench

Start the policy server and point the benchmark client to `http://127.0.0.1:13003/predict`.
The client sends a MessagePack observation and receives the position, quaternion and gripper command.

```bash
python -m sim.gembench_server --checkpoint runs/gembench/model_8050.pt --device cuda:0
```

Store one JSON line per episode in `seed*/<split>/<taskvar>/result.json` under the evaluation root.
Specify the directory containing the four `taskvars_<split>.json` lists. The summarizer expects
20 episodes per task variation, averages variations within each level, then averages L1–L4 for each seed.

```bash
python -m tools.summarize_gembench runs/eval/gembench --assets /path/to/gembench/assets
```

### Implementation and checks

| Paper component | Implementation |
| --- | --- |
| Persistent 3D state construction (Eqs. 4–6) | [Fusion](statevla/geometry/fusion.py), [geometric encoder](statevla/models/geometric_encoder.py) |
| Transformation-structured state encoding (Eqs. 7–9) | [State encoder](statevla/models/state_encoder.py), [geometric field](statevla/models/geometric_encoder.py) |
| Coarse-to-fine 3D action prediction (Eqs. 10–12) | [Action decoder](statevla/models/action_decoder.py) |
| Transformation-structured state learning (Eq. 13) | [Training forward pass](statevla/models/statevla.py), [losses](statevla/losses.py), [masked geometry](statevla/models/masked_geometry.py) |

Run `python -m unittest discover -s tests` to check the configurations and benchmark summaries on CPU.

## Citation

```bibtex
@inproceedings{li2027statevla,
  title     = {StateVLA: Persistent 3D State Learning for Geometry-Grounded Vision-Language-Action Models},
  author    = {Li, Wenhao and Sun, Changfeng and Wei, Yuhao and Han, Liang and Yin, Yilong and Nie, Liqiang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

This repository builds on [BridgeVLA](https://github.com/BridgeVLA/BridgeVLA),
[RVT-2](https://github.com/NVlabs/RVT), [PerAct](https://github.com/peract/peract),
[RLBench](https://github.com/stepjam/RLBench), [The Colosseum](https://github.com/robot-colosseum/robot-colosseum),
[GemBench](https://github.com/vlc-robot/robot-3dlotus) and
[PaliGemma](https://huggingface.co/google/paligemma-3b-pt-224). We thank the authors for releasing their code,
models and data.

## License

This project is released under the [Apache License 2.0](LICENSE).
