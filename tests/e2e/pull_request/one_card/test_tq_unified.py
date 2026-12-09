# SPDX-License-Identifier: Apache-2.0
"""Explicit NPU replay of a trusted natural-input capture; not a serving benchmark.

Run this file directly with --capture PATH on a free device. Capture keys:
q, kv, indices, table, ends, lengths, scale (already rotated TQ4 representation).
"""

import argparse
import json

import torch
import torch_npu


def check(actual, golden):
    # Retains the frozen experiment's thresholds.
    a, b = actual.cpu().double(), golden.cpu().double()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    tolerance = 2 ** (-9 if actual.dtype == torch.float16 else -6)
    diff = (a - b).abs()
    ratio = (diff <= tolerance * (1 + b.abs())).double().mean().item()
    maximum = diff.max().item()
    assert ratio >= 0.99 and maximum <= (0.1 if actual.dtype == torch.float16 else 1.0)
    return {"matched_ratio": ratio, "max_abs": maximum, "atol_rtol": tolerance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True)
    args = parser.parse_args()
    from cann_ops_transformer.ops import tq_unified_dynamic

    torch.set_num_threads(2)
    torch.npu.set_device(0)

    cpu = torch.load(args.capture, map_location="cpu", weights_only=True)
    x = {key: cpu[key].npu() for key in ("q", "kv", "indices", "table", "ends", "lengths")}
    scale = float(cpu["scale"])

    def unified():
        return tq_unified_dynamic(
            x["q"], x["kv"], x["indices"], x["table"], x["ends"], x["lengths"], scale
        )

    reference = torch_npu.npu_kv_quant_sparse_flash_attention(
        x["q"],
        x["kv"],
        x["kv"],
        x["indices"],
        key_dequant_scale=None,
        value_dequant_scale=None,
        block_table=x["table"],
        actual_seq_lengths_query=x["ends"],
        actual_seq_lengths_kv=x["lengths"],
        scale_value=scale,
        key_quant_mode=3,
        value_quant_mode=3,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
    )
    if isinstance(reference, tuple):
        reference = reference[0]
    eager = unified()
    results = {"original": check(eager, reference)}
    # Warm up before capture, then compare replay to the very same eager input.
    unified()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = unified()
    graph.replay()
    torch.npu.synchronize()
    results["graph"] = check(captured, eager)
    assert torch.equal(captured, eager)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
