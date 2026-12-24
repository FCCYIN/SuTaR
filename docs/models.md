# Model Resources

Download training resources once, using the corresponding backend environment:

```bash
python scripts/download_models.py --backend smolvla
python scripts/download_models.py --backend gr00t
```

The pinned repositories and revisions are defined in
[`method/common/resources.py`](../method/common/resources.py). Downloads produce:

```text
models/
├── smolvla/
├── SmolVLM2-500M-Video-Instruct/
├── gr00t/
├── Cosmos-Reason2-2B/
└── t3/                         # mini.pth, trunk.pth
```

| Resource | Source |
| --- | --- |
| SmolVLA base | [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base) |
| SmolVLM | [HuggingFaceTB/SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) |
| GR00T base | [nvidia/GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) |
| Cosmos | [nvidia/Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B) |
| T3 medium | [alanz-mit/FoundationTactile](https://huggingface.co/datasets/alanz-mit/FoundationTactile) |

Use download `--output` and training `--models-root` for another directory.
Training also accepts individual local overrides: `--model`, `--vlm-model`,
`--tactile-model`. Both backends use `--vlm-model` for their respective VLM.
Training does not download missing resources.

Task checkpoints downloaded with `scripts/download.py` are stored alongside these
resources in `models/sutar-<backend>-<task>/`. Training writes its results to
`runs/<run-name>/`, including standalone packages in `checkpoints/checkpoint-<step>/`.
Inference loads the selected task checkpoint with its bundled processors and
normalization statistics.
See the [reproduction guide](reproduce.md#train) for training and deployment.
