# SuTaR

**Surrogate-Guided Tactile Residual Learning for Vision-Language-Action Models**

[Paper](https://arxiv.org/abs/2612.40558) · [Quick start](#quick-start) · [Model weights](#model-weights) · [Reproduce the experiments](#reproduce-the-experiments) · [Demos](https://fccyin.github.io/sutar-project/#demos) · [UniVTAC benchmark](https://github.com/univtac/UniVTAC)

SuTaR adapts SmolVLA and GR00T N1.7-3B to use fingertip tactile images in contact-rich tasks. This repository contains the policy server, the UniVTAC evaluation client, and the training code.

## Model weights

Each model family has a separate checkpoint for each of the six UniVTAC simulation tasks: Lift Bottle, Pull-out Key, Lift Can, Put Bottle in Shelf, Insert Hole, and Insert Tube. The release covers simulation checkpoints.

| Checkpoint family | Backend | Policy environment | Hugging Face |
| --- | --- | --- | --- |
| SuTaR-S (SmolVLA) | `smolvla` | Python 3.12 | [Hugging Face](https://huggingface.co/FCCYIN/SuTaR-SmolVLA) · [`d779b85`](https://huggingface.co/FCCYIN/SuTaR-SmolVLA/tree/d779b8545c6869023119ed70136b28bdc6bf1b18) |
| SuTaR-G (GR00T N1.7-3B) | `gr00t` | Python 3.10 | [Hugging Face](https://huggingface.co/FCCYIN/SuTaR-GR00T) · [`a808cbe`](https://huggingface.co/FCCYIN/SuTaR-GR00T/tree/a808cbeb1bf3532d547da29872417f7655a0eadd) |

## Quick start

Try one **Lift Bottle** trial with SuTaR-S. Use two terminals on the same CUDA machine: a SmolVLA environment for the policy server and a [UniVTAC environment with Isaac Sim 4.5](https://github.com/univtac/UniVTAC#installation) for the simulator. Run the commands from the SuTaR repository root.

**1. Install the policy dependencies.** In the Python 3.12 environment:

```bash
python -m pip install -r requirements/smolvla.txt
```

**2. Download a checkpoint and start the policy server.** The download command retrieves only the Lift Bottle package at the release revision. If you already have a standalone checkpoint, pass its directory to `--checkpoint`.

```bash
python scripts/download.py --backend smolvla --task lift_bottle \
  --repo-id FCCYIN/SuTaR-SmolVLA --revision d779b8545c6869023119ed70136b28bdc6bf1b18

python scripts/serve.py --backend smolvla --task lift_bottle \
  --checkpoint models/sutar-smolvla-lift-bottle
```

**3. Run the simulator.** In the second terminal, activate the UniVTAC environment and replace `/path/to/UniVTAC` with your installed checkout:

```bash
python scripts/evaluate.py --backend smolvla --task lift_bottle \
  --univtac /path/to/UniVTAC -- --headless --total_num 1
```

The server and client default to `127.0.0.1:5555`. To use GR00T, follow the [GR00T installation steps](docs/reproduce.md#install), use the SuTaR-G repository and revision in the table, and pass `--backend gr00t` to all three scripts. The Lift Bottle checkpoint will be in `models/sutar-gr00t-lift-bottle`.

## Reproduce the experiments

Follow the [reproduction guide](docs/reproduce.md) to prepare the demonstrations and pinned base models. With the SmolVLA Lift Bottle dataset ready, train one policy:

```bash
python scripts/train.py --backend smolvla --task lift_bottle \
  --dataset datasets/v3/lift_bottle --gpus 0
```

Serve `runs/sutar-smolvla-lift-bottle/checkpoints/checkpoint-020000/` in place of the downloaded checkpoint. To reproduce the per-task evaluation, use `--total_num 100` in the simulator command. UniVTAC writes the results to `eval_result/` in its checkout. The [model resources](docs/models.md) page lists the pinned training dependencies.

## Reference results

The base policies receive no tactile input. Tactile residual adaptation (TRA) uses the same tactile architecture as SuTaR and trains it with the original action objective alone.

| Evaluation | Base policy | TRA | SuTaR |
| --- | ---: | ---: | ---: |
| UniVTAC simulation · SmolVLA | 27.2% | 40.0% | **69.0%** |
| UniVTAC simulation · GR00T | 47.3% | 60.2% | **72.0%** |
| Real robots · GR00T | 26.7% | 49.3% | **62.7%** |

On UniVTAC’s Insert Hole task, the rod has to follow a bore that slopes in one of two directions. SuTaR raises success over TRA from 50% to 94% with SmolVLA and from 72% to 98% with GR00T.

The table reports mean success across six simulation tasks (100 trials per method and task) or three real-robot tasks (25 each): bottle uprighting, peg insertion, and bimanual cable connection.

## Method

SuTaR gives tactile adapters explicit residual targets during post-training. A surrogate predicts how candidate residuals change the policy’s flow velocity. The policy checks the selected candidate in a second forward pass under the same observations, noise, and flow time. Residuals that pass the error-reduction threshold become adapter targets. The deployed policy runs with the adapters and without the surrogate or search.

See the [license](LICENSE) and [upstream attributions](ATTRIBUTIONS.md).

## Citation

```bibtex
@misc{yin2026sutarsurrogateguidedtactileresidual,
  title         = {{SuTaR}: Surrogate-Guided Tactile Residual Learning for Vision-Language-Action Models},
  author        = {Bo Yin and Jingyun Chang and Yifan Chen and Kaiyou Song},
  year          = {2026},
  eprint        = {2612.40558},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.40558}
}
```
