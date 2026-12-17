"""Rebuild all cost evidence, trade-off plots, tables and report from saved runs."""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"lab03-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir())/"lab03-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from costs import analyze_model
from models import build_model

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results"
LABELS = {"mlp": "MLP", "cnn": "CNN", "attention": "Attention"}
COLORS = {"mlp": "#3565A3", "cnn": "#17856E", "attention": "#B46728"}


def make_plots(metrics, costs, environment):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    figures = RESULTS / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for name, result in metrics.items():
        x, y = result["parameters"]/1000, result["test"]["accuracy"]*100
        ax.scatter(x, y, s=100, color=COLORS[name], zorder=3)
        ax.annotate(LABELS[name], (x, y), xytext=(8, 8), textcoords="offset points")
    ax.set(xlabel="Parameters (thousands)", ylabel="Test accuracy (%)",
           title="Accuracy versus model parameters | epoch 5")
    ax.margins(x=.2, y=.25)
    ax.set_xlim(left=0)
    ax.grid(alpha=.2)
    fig.savefig(figures / "accuracy_vs_parameters.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, batch in zip(axes, ("1", "128")):
        for name, result in metrics.items():
            x, y = result["latency"][batch]["median_ms"], result["test"]["accuracy"]*100
            ax.scatter(x, y, s=85, color=COLORS[name], zorder=3)
            ax.annotate(LABELS[name], (x, y), xytext=(6, 6), textcoords="offset points")
        ax.set(xlabel="Median inference latency (ms / batch)", ylabel="Test accuracy (%)",
               title=f"Batch {batch}")
        ax.margins(x=.3, y=.3)
        ax.set_xlim(left=0)
        ax.grid(alpha=.2)
    fig.suptitle(f"Accuracy versus inference latency | {environment['device'].upper()}, float32")
    fig.savefig(figures / "accuracy_vs_latency.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for name, result in metrics.items():
        history = result["history"]
        x = [r["epoch"] for r in history]
        for ax, suffix in zip(axes, ("accuracy", "loss")):
            ax.plot(x, [r[f"train_{suffix}"] for r in history], color=COLORS[name],
                    linestyle="--", alpha=.6)
            ax.plot(x, [r[f"validation_{suffix}"] for r in history], color=COLORS[name],
                    marker="o", markersize=4, label=LABELS[name])
            ax.set(xlabel="Epoch", ylabel=suffix.capitalize(), xticks=x)
            ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("Learning curves | solid: validation, dashed: train")
    fig.savefig(figures / "learning_curves.png", dpi=180)
    plt.close(fig)
    names = list(metrics)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for offset, key, label, color in [(-.25, "manual_dense_flops", "Manual dense FLOPs", "#3565A3"),
            (0, "raw_thop_flops_2x", "Stock THOP x2", "#B46728"),
            (.25, "dense_thop_flops", "Audited THOP dense FLOPs", "#17856E")]:
        ax.bar(x+offset, [costs[n][key]/1e6 for n in names], width=.25,
               label=label, color=color)
    ax.set(xticks=x, xticklabels=[LABELS[n] for n in names], ylabel="Million operations / image",
           title="Arithmetic audit | 1 MAC = 2 FLOPs")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(figures / "flops_comparison.png", dpi=180)
    plt.close(fig)


def write_report(metrics, costs, environment):
    rows = []
    for name, r in metrics.items():
        rows.append({"model": LABELS[name], "parameters": r["parameters"],
            "manual_dense_flops": costs[name]["manual_dense_flops"],
            "test_accuracy_pct": round(100*r["test"]["accuracy"], 4),
            "validation_accuracy_pct": round(100*r["history"][-1]["validation_accuracy"], 4),
            "batch1_median_ms": r["latency"]["1"]["median_ms"],
            "batch128_median_ms": r["latency"]["128"]["median_ms"],
            "batch128_ms_per_image": r["latency"]["128"]["median_per_image_ms"],
            "checkpoint_bytes": r["inference_checkpoint_bytes"]})
    with (RESULTS/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = "\n".join(f"| {r['model']} | {r['parameters']:,} | {r['manual_dense_flops']:,} | {r['test_accuracy_pct']:.2f} | {r['batch1_median_ms']:.5f} | {r['batch128_median_ms']:.5f} |" for r in rows)
    cost_table = "\n".join(f"| {LABELS[n]} | {c['raw_thop_parameters']:,} | {c['raw_thop_macs']:,} | {c['raw_thop_flops_2x']:,} | {c['extended_thop_flops_2x']:,} | {c['dense_thop_flops']:,} |" for n,c in costs.items())
    best = json.loads((RESULTS/"best_model.json").read_text())
    fastest = min(metrics, key=lambda n:metrics[n]["latency"]["1"]["median_ms"])
    highest_test = max(metrics, key=lambda n:metrics[n]["test"]["accuracy"])
    conv = metrics['cnn']
    mlp = metrics['mlp']
    attn = metrics['attention']
    report = f"""# Lab 3: Architectures and their costs

## 1. Goal

Implement and train the prescribed MLP, CNN and attention architectures on Fashion-MNIST.
Calculate representative layer costs independently, audit parameter/FLOP counts with
profiling tools, and compare accuracy, storage and measured inference latency.

## 2. Method

### Experimental protocol

This report contains actual results from one seeded local run of the supplied
architectures. No pre-trained weights or synthetic measurements were used.

- Dataset: `torchvision.datasets.FashionMNIST`. The official 60,000 training images
  were split into **55,000 training and 5,000 validation** images. The separate
  official **10,000-image test set** was kept out of optimisation and selection.
- Transform: `Compose([ToTensor(), Normalize((0.2860,), (0.3530,))])`.
- Shared split and shuffle seed: **{environment['seed']}**. The saved split indices are in
  `results/split_indices.npz`; split SHA-256: `{environment['split_sha256']}`.
- Each model: **5 full epochs**, **Adam**, learning rate **0.001**, batch size **128**,
  default Adam betas `(0.9, 0.999)`, no scheduler, no augmentation, no weight decay.
- Execution: **{environment['device'].upper()}**, **{environment['machine']}**, float32,
  **{environment['threads']} intra-op threads**, one inter-op thread, `num_workers=0`.
  Python {environment['python']}, PyTorch {environment['torch']},
  torchvision {environment['torchvision']}. Exact package versions are pinned.
- Validation is evaluated after every epoch. The table below reports the test
  accuracy of **epoch 5**, irrespective of which checkpoint has best validation.
  `*_best.pt` checkpoints are selected using validation only, for later labs.
- No hyperparameter search or multiple-seed confidence interval was performed.
  Small accuracy differences should not be overinterpreted.

### Architectures and parameter counts

The handout simultaneously requests a 100k-150k parameter target and gives exact
layer dimensions. Those dimensions do **not** meet that target. The experiment
preserves the specified layers rather than silently changing the architectures.
Thus these are comparisons of the prescribed networks, not equal-size networks.

#### MLP

`Flatten -> Linear(784,256) -> ReLU -> Linear(256,128) -> ReLU -> Linear(128,10)`.

Parameters including biases:

`(784*256+256) + (256*128+128) + (128*10+10) = 235,146`.

#### CNN

`Conv2d(1,16,3,padding=1) -> ReLU -> MaxPool2d(2) ->
Conv2d(16,32,3,padding=1) -> ReLU -> MaxPool2d(2) ->
Flatten -> Linear(32*7*7,10)`.

Parameters: `(3*3*1*16+16) + (3*3*16*32+32) + (1568*10+10) = 20,490`.
The second convolution receives a **14x14** map; both pools produce the final 7x7 map.

#### Attention

Each image becomes **16 non-overlapping 7x7 patches**. Each flattened 49-element
patch is projected to 64 features. Two `TransformerEncoderLayer`s use `d_model=64`,
`nhead=4`, `dim_feedforward=128`, ReLU, default dropout 0.1, and `batch_first=True`.
The token outputs are mean-pooled and classified by `Linear(64,10)`.
There is no extra final LayerNorm, class token or positional embedding in the
handout, so none was added. Consequently this model is invariant to patch
permutation, although each patch retains its internal pixel ordering. This
limitation can reduce its ability to recognise global clothing layouts.

Parameters: patch projection `49*64+64 = 3,200`; each encoder contains MHA
`3*64*64+3*64+64*64+64 = 16,640`, feedforward
`64*128+128+128*64+64 = 16,576`, and two affine LayerNorms
`2*(64+64) = 256`. Total `3,200 + 2*33,472 + 650 = 70,794`.
Cloned encoder layers were independently initialised with a fixed seed.

`torchinfo.summary` and `sum(p.numel() for p in model.parameters())` agree with
all three hand totals. Full summaries are saved as `results/*_torchinfo.txt`.

## 3. Results

### Manual FLOPs and profiler comparison

Convention: **one MAC = two FLOPs**, counting multiplication and addition
separately. Counts are for **one image**, not batch 128. The manual totals below
cover dense projections and convolutions. Bias additions, ReLU, softmax,
LayerNorm, pooling, residual additions and data movement are excluded; they still
affect actual latency. These are analytical operation counts, not hardware counters.

### Linear example and complete MLP

First layer: `2 * 784 * 256 = 401,408 FLOPs`.
Complete MLP: `401,408 + 65,536 + 2,560 = 469,504 FLOPs`.

### Convolution example and complete CNN

First convolution: `2 * 3 * 3 * 1 * 16 * 28 * 28 = 225,792 FLOPs`.
Second: `2 * 3 * 3 * 16 * 32 * 14 * 14 = 1,806,336 FLOPs`.
Classifier: `2 * 1568 * 10 = 31,360 FLOPs`.
Total: **2,063,488 FLOPs**.

### Attention example and complete attention model

Let sequence length `L=16`, width `d=64` and feedforward width `f=128`.

| Component of one encoder | Formula | FLOPs |
|---|---|---:|
| QKV projections | `2*L*d*3*d` | 393,216 |
| Attention scores QK^T | `2*L*L*d` | 32,768 |
| Weighted values AV | `2*L*L*d` | 32,768 |
| Output projection | `2*L*d*d` | 131,072 |
| Feedforward expansion | `2*L*d*f` | 262,144 |
| Feedforward contraction | `2*L*f*d` | 262,144 |
| **One encoder total** | | **1,114,112** |

Patch projection: `2*16*49*64 = 100,352`; classifier: `2*64*10 = 1,280`.
Total: `100,352 + 2*1,114,112 + 1,280 = 2,329,856 FLOPs`.
All heads together have width 64, so the attention products must not be multiplied
by four again.

### THOP results and why they differ

The pinned legacy package is `thop==0.1.1.post2209072238`, not a newer
`ultralytics-thop` release. Stock THOP in this environment does not count
`nn.MultiheadAttention` functional projections/products and undercounts its
parameters. This is measured in this version, not a claim about all profilers.
Our custom MHA hook includes QKV, QK^T, AV and the output projection. A separate
dense-only run zeroes LayerNorm counts so its convention matches the hand totals.
THOP's stock LayerNorm rule includes scalar operations as well as MAC-like units,
so twice its raw count should not be called an exhaustive literal FLOP count.

| Model | Stock THOP params | Stock THOP raw units | Stock x2 | MHA-extended x2 | Dense-only x2 |
|---|---:|---:|---:|---:|---:|
{cost_table}

The attention extended-minus-dense difference is **32,768** doubled operation
units from four LayerNorm hooks. Dense-only THOP agrees exactly with all manual
totals. Profiler fastpaths were disabled only for counting, then restored for
ordinary inference. Hooks are applied to disposable model copies.

![Manual versus THOP operations](results/figures/flops_comparison.png)

### Accuracy and inference latency

For timing, each trained epoch-5 model was put in `eval()` and
`torch.inference_mode()`. Inputs were real, already normalised images preloaded
on the execution device. Timing excludes data loading, checkpoint loading and
input transfer. There is no `torch.compile`. Normal inference fastpaths are enabled.
After **25 warmups**, batch 1 uses the **median of 100 timed forwards**; after
**10 warmups**, batch 128 uses the **median of 20 timed forwards**. Each timing uses
`perf_counter_ns`, with accelerator synchronisation where applicable. These are
single-process local CPU measurements, not guaranteed deployment latencies.
All individual samples and p10/p90 summaries are retained in `metrics.json`.

| Model | Parameters | Dense FLOPs/image | Test accuracy (%) | Median batch 1 (ms) | Median batch 128 (ms) |
|---|---:|---:|---:|---:|---:|
{summary}

Batch-128 values are **milliseconds per entire batch**. Divide by 128 for the
amortised cost per image; this is not the waiting latency of a single request.
The table and extra fields are also provided as `results/summary.csv`.

![Accuracy versus parameters](results/figures/accuracy_vs_parameters.png)

![Accuracy versus latency](results/figures/accuracy_vs_latency.png)

![Training and validation curves](results/figures/learning_curves.png)

### Trade-offs and access patterns

- **MLP:** dense fully connected layers access many weights, with no explicit
  spatial weight sharing. It has the fewest arithmetic operations here, but the
  largest parameter count. Batch 128 allows matrix kernels to reuse weights
  across examples. Small single-image matrices can be dominated by overhead and
  memory/cache access rather than peak arithmetic throughput.
- **CNN:** local receptive fields and shared filters reuse parameters across
  spatial positions. This inductive bias matches clothing images. Despite
  approximately {costs['cnn']['manual_dense_flops']/costs['mlp']['manual_dense_flops']:.2f} times
  MLP's core FLOPs, the CNN uses about {mlp['parameters']/conv['parameters']:.1f} times
  fewer parameters and reaches {conv['test']['accuracy']*100:.2f}% test accuracy
  versus MLP's {mlp['test']['accuracy']*100:.2f}%. Intermediate feature maps still
  incur activation traffic, pooling and kernel overhead.
- **Attention:** all 16 patches exchange information through QK^T and AV.
  These access patterns require token mixing, several projections, softmax,
  residual paths and normalisation. At this short sequence length the projection
  and feedforward work is substantial; the quadratic L-squared term is not the
  only cost. Additional small operations and memory movement explain why equal
  FLOPs do not imply equal latency. Without positional features, global patch
  arrangement is lost. After five epochs this exact model achieves
  {attn['test']['accuracy']*100:.2f}%; this is not a general verdict on Transformers.

On this machine **{LABELS[fastest]}** has the lowest batch-1 median latency, while
**{LABELS[highest_test]}** has the highest epoch-5 test accuracy. The practical
choice depends on the accuracy/latency budget; the parameter plot also exposes
the CNN's strong storage efficiency. These three unmatched architectures cannot
establish which architecture family wins at an equal parameter budget.

For the next labs, the validation-based choice is **{LABELS[best['name']]}**, with
best validation accuracy **{best['validation_accuracy']*100:.2f}%** at epoch
**{best['epoch']}**. Load `{best['checkpoint']}` using the matching `src/models.py`
class. This selection uses no test-set ranking. A larger study should repeat
seeds, match parameter budgets and verify latency on the actual target device.

## 4. Three conclusions

1. The prescribed networks contain 235,146 / 20,490 / 70,794 parameters, so they
   cannot all satisfy the stated 100k-150k target without changing the specified
   layers. Manual dense FLOPs agree exactly with audited THOP; stock legacy THOP
   misses attention operations, which must be accounted for explicitly.
2. The CNN reaches {conv['test']['accuracy']*100:.2f}% test accuracy with the fewest
   parameters. {LABELS[fastest]} has the lowest batch-1 median latency on this host.
   These measured trade-offs favour different models under different budgets.
3. Dense weight access, convolutional spatial reuse and attention token mixing
   affect runtime beyond core FLOPs. These five-epoch, single-seed measurements
   compare the stated configurations and do not establish an equal-size or
   target-device ranking of architecture families.

## Reproduction and deliverables

```bash
# From the repository root, using Python 3.11:
./lab03/run.sh
# With dependencies already installed:
python lab03/run.py --config lab03/config.yaml
# Rebuild tables/plots/report without retraining:
python lab03/run.py --analysis-only
```

The first training command downloads the official upstream Fashion-MNIST
resources and checks their torchvision MD5s. To reuse an existing dataset, edit `paths.data` in `config.yaml`. The entry point
validates the required five-epoch training and timing protocol. All settings and
the measured environment are preserved in `results/config_resolved.yaml`.

Files: `src/models.py`, `src/data.py`, `src/train.py`, `src/costs.py`, `src/analyze.py`,
`requirements.txt`, `Lab03.ipynb`, `results/*.json`, split indices, CSV tables,
torchinfo summaries, figures and all three models' final/best checkpoints.
A local Git commit records the complete lab; the repository update is supplied as a patch.

## References

- Supplied Lab 3 handout, "Architectures and their costs", page 5.
- [Official Fashion-MNIST source and dataset description](https://github.com/zalandoresearch/fashion-mnist).
- [torchvision FashionMNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html).
- [PyTorch TransformerEncoderLayer](https://docs.pytorch.org/docs/2.3/generated/torch.nn.TransformerEncoderLayer.html).
- [torchinfo](https://github.com/TylerYep/torchinfo).
- [Legacy THOP source](https://github.com/Lyken17/pytorch-OpCounter).
- [PyTorch benchmarking documentation](https://docs.pytorch.org/docs/stable/benchmark_utils.html).
"""
    (HERE/"report.md").write_text(report)
    return rows


def main():
    global RESULTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    RESULTS = (HERE / config["paths"]["results"]).resolve()
    torch.set_num_threads(config["execution"]["threads"])
    metrics = json.loads((RESULTS/"metrics.json").read_text())
    assert set(metrics) == {"mlp", "cnn", "attention"}, "Train all three models first"
    assert all(len(r["history"]) == 5 for r in metrics.values()), "Report requires five epochs"
    for name, result in metrics.items():
        result["inference_checkpoint_bytes"] = (RESULTS/"models"/f"{name}_inference.pt").stat().st_size
    (RESULTS/"metrics.json").write_text(json.dumps(metrics, indent=2))
    costs = {name: analyze_model(build_model(name), name, RESULTS) for name in metrics}
    environment = json.loads((RESULTS/"environment.json").read_text())
    make_plots(metrics, costs, environment)
    rows = write_report(metrics, costs, environment)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
