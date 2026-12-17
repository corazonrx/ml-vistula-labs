# Lab 3: Architectures and their costs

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
- Shared split and shuffle seed: **42**. The saved split indices are in
  `results/split_indices.npz`; split SHA-256: `7cd1a1e010482b25004c00bf2e3caae398061dfa812ba311e56e8b6b9b4cdc7a`.
- Each model: **5 full epochs**, **Adam**, learning rate **0.001**, batch size **128**,
  default Adam betas `(0.9, 0.999)`, no scheduler, no augmentation, no weight decay.
- Execution: **CPU**, **arm64**, float32,
  **4 intra-op threads**, one inter-op thread, `num_workers=0`.
  Python 3.11.15, PyTorch 2.3.1,
  torchvision 0.18.1. Exact package versions are pinned.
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
| MLP | 235,146 | 234,752 | 469,504 | 469,504 | 469,504 |
| CNN | 20,490 | 1,031,744 | 2,063,488 | 2,063,488 | 2,063,488 |
| Attention | 37,514 | 591,488 | 1,182,976 | 2,362,624 | 2,329,856 |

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
| MLP | 235,146 | 469,504 | 87.72 | 0.01654 | 0.06338 |
| CNN | 20,490 | 2,063,488 | 89.20 | 0.05179 | 3.25850 |
| Attention | 70,794 | 2,329,856 | 83.70 | 0.17256 | 3.39471 |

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
  approximately 4.40 times
  MLP's core FLOPs, the CNN uses about 11.5 times
  fewer parameters and reaches 89.20% test accuracy
  versus MLP's 87.72%. Intermediate feature maps still
  incur activation traffic, pooling and kernel overhead.
- **Attention:** all 16 patches exchange information through QK^T and AV.
  These access patterns require token mixing, several projections, softmax,
  residual paths and normalisation. At this short sequence length the projection
  and feedforward work is substantial; the quadratic L-squared term is not the
  only cost. Additional small operations and memory movement explain why equal
  FLOPs do not imply equal latency. Without positional features, global patch
  arrangement is lost. After five epochs this exact model achieves
  83.70%; this is not a general verdict on Transformers.

On this machine **MLP** has the lowest batch-1 median latency, while
**CNN** has the highest epoch-5 test accuracy. The practical
choice depends on the accuracy/latency budget; the parameter plot also exposes
the CNN's strong storage efficiency. These three unmatched architectures cannot
establish which architecture family wins at an equal parameter budget.

For the next labs, the validation-based choice is **CNN**, with
best validation accuracy **89.72%** at epoch
**5**. Load `results/models/cnn_best.pt` using the matching `src/models.py`
class. This selection uses no test-set ranking. A larger study should repeat
seeds, match parameter budgets and verify latency on the actual target device.

## 4. Three conclusions

1. The prescribed networks contain 235,146 / 20,490 / 70,794 parameters, so they
   cannot all satisfy the stated 100k-150k target without changing the specified
   layers. Manual dense FLOPs agree exactly with audited THOP; stock legacy THOP
   misses attention operations, which must be accounted for explicitly.
2. The CNN reaches 89.20% test accuracy with the fewest
   parameters. MLP has the lowest batch-1 median latency on this host.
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
