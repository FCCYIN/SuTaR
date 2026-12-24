# Reproducing the UniVTAC experiments

Run the commands below from the repository root. Use separate environments for the two policy backbones and for the UniVTAC simulator.

## Install

Use Python 3.12 for SmolVLA and Python 3.10 for GR00T. Install FFmpeg with its shared libraries for TorchCodec. Dataset preparation also requires libx264 and curl.

In the SmolVLA environment:

```bash
pip install -r requirements/smolvla.txt
```

In the GR00T environment:

```bash
pip install -r requirements/gr00t.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Prepare

Prepare local base, VLM and T3 weights (use `--backend gr00t` for GR00T):

```bash
python scripts/download_models.py --backend smolvla
```

Resources are stored in `models/`; see [Model resources](models.md) for details.
Build the data in the SmolVLA environment:

```bash
python scripts/download_data.py
python scripts/convert_data.py
python scripts/prepare_data.py --source datasets/v21/lift_bottle --output datasets/v3/lift_bottle \
  --task lift_bottle
```

`convert_data.py` writes the LeRobot v2.1 datasets used by GR00T. `prepare_data.py` creates the
LeRobot v3 copy used by SmolVLA. Use `--tasks` to select tasks in the first two commands.

## Train

```bash
python scripts/train.py --backend smolvla --task lift_bottle \
  --dataset datasets/v3/lift_bottle --gpus 0
```

For GR00T, use `--backend gr00t` and the v2.1 dataset (`datasets/v21/<task>`).
Training uses prepared local resources; `--models-root` selects another resource directory.
Training saves checkpoints every 5,000 steps and at the final step:

```text
runs/<run-name>/
├── train_config.json
├── training_state/
└── checkpoints/checkpoint-<step>/
```

Each numbered checkpoint is a standalone inference package containing weights,
configuration, processors, and normalization statistics. Use `--output` to
change the run directory.

## Inference and evaluation

Run the policy service and the UniVTAC client on the same machine. Both use
`127.0.0.1:5555` by default. In the backend environment, start the service
with the checkpoint produced by training:

```bash
python scripts/serve.py --backend smolvla --task lift_bottle \
  --checkpoint runs/sutar-smolvla-lift-bottle/checkpoints/checkpoint-020000
```

In a second terminal, use the UniVTAC simulation environment to start the client:

```bash
python scripts/evaluate.py --backend smolvla --task lift_bottle -- --headless
```

The UniVTAC repository is taken from `--univtac`, `$UNIVTAC_ROOT`, or `third_party/UniVTAC`
(clone or link it there), in that order.

Use `--backend gr00t` in both commands for GR00T.
Arguments after `--` go to UniVTAC; results use its `eval_result/` directory.
