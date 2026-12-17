"""Parameter and arithmetic-cost evidence for the literal Lab 3 architectures.

One multiply-accumulate (MAC) is reported as two FLOPs. The hand calculation
counts dense matrix/convolution arithmetic only: biases, nonlinearities,
normalization, pooling, softmax, residual adds and data movement are excluded.
THOP's native output mixes MAC estimates with some scalar-operation estimates;
its unmodified and augmented results are therefore retained separately.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch import nn
from thop import profile
from torchinfo import summary


EXPECTED_PARAMETERS = {"mlp": 235146, "cnn": 20490, "attention": 70794}


def _zero_ops(module: nn.Module, inputs: tuple, output: object) -> None:
    """Exclude scalar normalization work from the dense-arithmetic audit."""
    return None


def _count_mha(module: nn.MultiheadAttention, inputs: tuple, output: object) -> None:
    """Count projections, attention-score products and value products as MACs.

    Lab 3 uses self attention with kdim=vdim=embed_dim, no extra bias tokens,
    batch_first=True and equal query/key/value sequence length. Counting by
    dimensions (rather than the implementation's fused kernels) also covers
    the functional output projection that stock THOP does not see.
    """
    query, key, value = inputs[:3]
    if module.batch_first:
        batch, q_len, q_dim = query.shape
        _, k_len, k_dim = key.shape
        _, v_len, v_dim = value.shape
    else:
        q_len, batch, q_dim = query.shape
        k_len, _, k_dim = key.shape
        v_len, _, v_dim = value.shape
    if k_len != v_len or module.add_zero_attn or module.bias_k is not None:
        raise ValueError("The Lab 3 MHA counter requires ordinary self attention.")
    width = module.embed_dim
    projection_macs = batch * (
        q_len * q_dim * width
        + k_len * k_dim * width
        + v_len * v_dim * width
        + q_len * width * width
    )
    # All heads combined: heads * head_dim == embed_dim.
    attention_macs = batch * (2 * q_len * k_len * width)
    module.total_ops += torch.tensor(
        [projection_macs + attention_macs], dtype=torch.float64,
        device=module.total_ops.device,
    )


def _manual_costs(name: str) -> tuple[list[dict], list[dict]]:
    """Return complete dense-operation and representative hand calculations."""
    if name == "mlp":
        terms = [
            ("Linear 784 -> 256", "2 * 784 * 256", 2 * 784 * 256),
            ("Linear 256 -> 128", "2 * 256 * 128", 2 * 256 * 128),
            ("Linear 128 -> 10", "2 * 128 * 10", 2 * 128 * 10),
        ]
        representative = [terms[0]]
    elif name == "cnn":
        terms = [
            ("Conv2d 1 -> 16, output 28x28", "2 * 3 * 3 * 1 * 16 * 28 * 28", 2 * 3 * 3 * 1 * 16 * 28 * 28),
            ("Conv2d 16 -> 32, output 14x14", "2 * 3 * 3 * 16 * 32 * 14 * 14", 2 * 3 * 3 * 16 * 32 * 14 * 14),
            ("Linear 1568 -> 10", "2 * 1568 * 10", 2 * 1568 * 10),
        ]
        representative = [terms[0]]
    elif name == "attention":
        one_encoder = [
            ("QKV projections", "2 * 16 * 64 * 3 * 64", 2 * 16 * 64 * 3 * 64),
            ("Attention scores QK^T", "2 * 16 * 16 * 64", 2 * 16 * 16 * 64),
            ("Attention weighted values AV", "2 * 16 * 16 * 64", 2 * 16 * 16 * 64),
            ("Attention output projection", "2 * 16 * 64 * 64", 2 * 16 * 64 * 64),
            ("Feedforward 64 -> 128", "2 * 16 * 64 * 128", 2 * 16 * 64 * 128),
            ("Feedforward 128 -> 64", "2 * 16 * 128 * 64", 2 * 16 * 128 * 64),
        ]
        terms = [("Patch projection 49 -> 64", "2 * 16 * 49 * 64", 2 * 16 * 49 * 64)]
        for encoder in (1, 2):
            terms.extend((f"Encoder {encoder}: {label}", formula, flops) for label, formula, flops in one_encoder)
        terms.append(("Classification head 64 -> 10", "2 * 64 * 10", 2 * 64 * 10))
        representative = one_encoder
    else:
        raise ValueError(f"Unknown architecture: {name}")
    as_dicts = lambda rows: [dict(layer=label, formula=formula, flops=flops, macs=flops // 2) for label, formula, flops in rows]
    return as_dicts(terms), as_dicts(representative)


def _thop(model: nn.Module, dummy: torch.Tensor, custom_ops: dict | None = None) -> tuple[int, int]:
    # THOP adds hooks/buffers, including some unhandled-module buffers it leaves
    # behind. A disposable deepcopy isolates all side effects from training.
    disposable = copy.deepcopy(model).cpu().eval()
    macs, params = profile(disposable, inputs=(dummy,), custom_ops=custom_ops, verbose=False)
    return int(macs), int(params)


def analyze_model(model: nn.Module, name: str, output_dir: str | Path) -> dict:
    """Save torchinfo + JSON evidence and return a serializable cost record."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_model = copy.deepcopy(model).cpu().eval()
    dummy = torch.zeros(1, 1, 28, 28)
    old_fastpath = torch.backends.mha.get_fastpath_enabled()
    # Fused Transformer inference can bypass Python child-module hooks.
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        stat = summary(
            work_model, input_data=dummy, depth=6,
            col_names=("input_size", "output_size", "num_params"), verbose=0,
            cache_forward_pass=False,
        )
        (output_dir / f"{name}_torchinfo.txt").write_text(str(stat) + "\n", encoding="utf-8")
        parameters = sum(p.numel() for p in model.parameters())
        expected = EXPECTED_PARAMETERS[name]
        if parameters != expected or stat.total_params != parameters:
            raise AssertionError(
                f"{name}: literal/manual={expected}, torch={parameters}, torchinfo={stat.total_params}"
            )
        terms, representative = _manual_costs(name)
        dense_flops = sum(term["flops"] for term in terms)
        raw_macs, raw_params = _thop(work_model, dummy)
        extended_macs, extended_params = _thop(work_model, dummy, {nn.MultiheadAttention: _count_mha})
        dense_macs, dense_params = _thop(
            work_model, dummy, {nn.MultiheadAttention: _count_mha, nn.LayerNorm: _zero_ops}
        )
        if 2 * dense_macs != dense_flops:
            raise AssertionError(f"{name}: hand dense FLOPs={dense_flops}, dense THOP={2 * dense_macs}")
        notes = [
            "All arithmetic costs are per one 1x28x28 image; batch=1.",
            "Dense convention: one multiply-accumulate (MAC) = 2 FLOPs.",
            "Manual/dense THOP exclude bias additions, ReLU/GELU, softmax, LayerNorm, pooling, residual additions, mean pooling and memory movement.",
            "Stock THOP reports its own raw operation units: linear/conv MACs plus some normalization scalar operations. Twice that raw number is a comparison convention, not a literal count of every floating-point operation.",
            "The MHA custom hook counts Q/K/V and output projections, QK^T and AV; it excludes softmax, scaling, masking and dropout.",
            "MHA fastpath was disabled for cost analysis to make module hooks observable; restored on return. Latency should use normal inference fastpaths.",
        ]
        if name == "attention":
            notes.extend([
                "Stock THOP has no nn.MultiheadAttention rule; functional attention projections/products are absent from its count and some parameter totals are undercounted.",
                "Extended THOP retains four LayerNorm default counts; dense THOP zeroes LayerNorm to match the manual dense-only formula exactly.",
                "No positional encoding was added, following the stated architecture literally. Mean pooling therefore makes the network invariant to permutations of the 16 image patches.",
            ])
        record = {
            "model": name,
            "parameters": parameters,
            "expected_parameters": expected,
            "torchinfo_parameters": int(stat.total_params),
            "manual_dense_macs": dense_flops // 2,
            "manual_dense_flops": dense_flops,
            "raw_thop_macs": raw_macs,
            "raw_thop_flops_2x": 2 * raw_macs,
            "raw_thop_parameters": raw_params,
            "extended_thop_macs": extended_macs,
            "extended_thop_flops_2x": 2 * extended_macs,
            "extended_thop_parameters": extended_params,
            "dense_thop_macs": dense_macs,
            "dense_thop_flops": 2 * dense_macs,
            "dense_thop_parameters": dense_params,
            "manual_terms": terms,
            "representative_layers": representative,
            "notes": notes,
        }
        (output_dir / f"{name}_costs.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return record
    finally:
        torch.backends.mha.set_fastpath_enabled(old_fastpath)
