# Lab 3: Architectures and their costs

This lab implements the specified MLP, CNN and attention classifier on Fashion-MNIST, derives their arithmetic costs, and compares measured accuracy and inference latency. [report.md](report.md) presents the **Goal, Method, Results, and Three conclusions**, following the previous labs' format.

## Run

From the repository root:

```bash
./lab03/run.sh
```

The script creates `lab03/.venv`, installs the pinned dependencies in `lab03/requirements.txt`, and runs the experiment using **Python 3.11**. Set `PYTHON=/path/to/python3.11` if it is not the default interpreter. The first run needs internet access to install dependencies and download Fashion-MNIST. Training runs all three models for five epochs and is followed by cost analysis and report generation.

With the environment already installed:

```bash
lab03/.venv/bin/python lab03/run.py
lab03/.venv/bin/python lab03/run.py --config lab03/config.yaml
lab03/.venv/bin/python lab03/run.py --analysis-only
```

The last command rebuilds cost evidence, tables, plots and the report from saved training results without retraining. From inside `lab03/`, use `./run.sh` or `python run.py`. A full rerun overwrites the corresponding saved experiment files; copy the directory first to preserve the supplied measurements.

[config.yaml](config.yaml) stores the protocol and execution settings. Seed, device, CPU threads and data/result paths drive the run; relative data/result paths are resolved against `lab03/`. The required dataset sizes, transforms, architectures, optimizer, five-epoch budget, batch size, learning rate and timing-run counts are validated. The default experiment uses CPU float32, four intra-op threads, one inter-op thread and seed 42. A compatible CUDA or MPS environment may be selected in the configuration; timings from another device should be recorded as a separate experiment.

## Experiment

`torchvision.datasets.FashionMNIST` loads the official dataset. `ToTensor()` is followed by `Normalize((0.2860,), (0.3530,))`. A seeded split of the official 60,000 training images gives **55,000 train and 5,000 validation** images. The separate official **10,000-image test set** is reserved for final evaluation. All models use Adam with learning rate **0.001**, batch size **128**, and exactly **five complete epochs**.

The architectures are implemented literally:

| Model | Layers | Parameters |
| --- | --- | ---: |
| MLP | Flatten → Linear(784,256) → ReLU → Linear(256,128) → ReLU → Linear(128,10) | 235,146 |
| CNN | Conv(1,16,3,pad=1) → ReLU → MaxPool(2) → Conv(16,32,3,pad=1) → ReLU → MaxPool(2) → Flatten → Linear(1568,10) | 20,490 |
| Attention | 16 patches of 7×7 → Linear(49,64) → two Transformer encoder layers (width 64, four heads, FF width 128) → mean pool → Linear(64,10) | 70,794 |

The encoder uses `batch_first=True`, ReLU and dropout 0.1. No positional embedding, class token or extra final LayerNorm is added because none is specified. The attention model is consequently invariant to permutations of the 16 patches, while retaining pixel order inside each patch.

**Specification conflict:** the handout also requests a 100k–150k parameter target, which conflicts with the exact layer dimensions above. The implementation preserves those dimensions and reports the true counts. The experiment is therefore a comparison of the prescribed configurations, rather than a parameter-matched comparison of architecture families.

## Manual costs and latency

The report derives representative Linear, Conv2d and attention costs and the complete dense-operation totals. Here, one multiply-accumulate is counted as two FLOPs. The dense totals exclude bias additions, nonlinearities, pooling, normalization, softmax, residual additions and memory movement. The derivations are written explicitly in the report; the handout does not specify that they must be handwritten on paper. [manual_calculations.md](manual_calculations.md) also explains these three calculations step by step in Russian.

`torchinfo.summary` verifies parameter counts. Both unmodified legacy THOP output and an MHA-augmented audit are saved. The pinned THOP version's missing attention operations and its normalization-counting convention are explained, rather than treating raw MAC-like units as an exhaustive FLOP count.

Inference uses warmed-up models in `eval()` and `inference_mode()` with preloaded inputs. Batch 1 reports the median of **100 timed calls** after 25 warmups; batch 128 reports the median of **20 timed calls** after 10 warmups. Accelerator execution is synchronized when applicable. Times are **milliseconds per batch**; amortized milliseconds per image are listed separately. Dataset loading, preprocessing and input transfer are excluded.

## Saved evidence

| Path | Evidence |
| --- | --- |
| `results/summary.csv` | Accuracy, parameters, dense FLOPs and latency for the three final models |
| `results/metrics.json` | Epoch histories, test counts and individual latency samples |
| `results/environment.json` | Versions, device, threads, dtype, seed and measurement protocol |
| `results/config_resolved.yaml` | Effective configuration, recorded environment and source hashes |
| `results/split_indices.npz` | Exact disjoint train/validation indices |
| `results/*_costs.json` | Per-layer formulas and manual/THOP cost comparisons |
| `results/*_torchinfo.txt` | Full parameter summaries |
| `results/best_model.json` | Checkpoint selected using validation accuracy only |
| `results/models/*_final.pt` | Fifth-epoch model and optimizer states |
| `results/models/*_best.pt` | Best-validation model and optimizer states |
| `results/models/*_inference.pt` | Fifth-epoch inference weights without optimizer state |
| `results/figures/` | Accuracy/parameter and accuracy/latency plots, learning curves and FLOP audit |
| `report.md`, `report.pdf` | Written derivations, protocol, results and interpretation |
| `Lab03.ipynb` | Companion notebook displaying saved evidence without automatic training |

Open `Lab03.ipynb` in Jupyter or VS Code to inspect the supplied results. The notebook requires the experiment dependencies and an IPython notebook interface; installing that interface is optional: `lab03/.venv/bin/python -m pip install notebook`. It reads saved tables, summaries, checkpoints and figures; optional rerun commands are commented out.

## Reuse the best model in Lab 6

The architecture comparison reports test accuracy after epoch 5. The checkpoint for the next lab is chosen separately by **validation accuracy only**, so it may come from an earlier epoch. From the repository root:

```python
import json
from pathlib import Path
import sys
import torch

lab_root = Path("lab03").resolve()
sys.path.insert(0, str(lab_root))
from src.models import build_model

selected = json.loads((lab_root / "results/best_model.json").read_text())
checkpoint = torch.load(lab_root / selected["checkpoint"],
                        map_location="cpu", weights_only=True)
model = build_model(selected["name"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

For continued training, create the matching Adam optimizer and load `checkpoint["optimizer_state_dict"]`. Lab 6 adds its own YAML-driven training, MLflow, profiling and complete interrupted-training checkpoint handling.

## Interpreting the results

The MLP accesses many dense weights; the CNN shares local filters across image positions; attention mixes tokens through projections and attention products. Arithmetic counts alone do not measure memory traffic, kernel overhead or reuse. Use the actual accuracy/latency plots and the recorded device settings to choose a configuration. One seed, five epochs and unmatched parameter counts do not establish which architecture family is universally best.

Sources: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), [PyTorch 2.3 TransformerEncoderLayer](https://docs.pytorch.org/docs/2.3/generated/torch.nn.TransformerEncoderLayer.html), [torchinfo](https://github.com/TylerYep/torchinfo), [legacy THOP](https://github.com/Lyken17/pytorch-OpCounter).
