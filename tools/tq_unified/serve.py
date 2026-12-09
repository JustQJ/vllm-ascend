# SPDX-License-Identifier: Apache-2.0
"""Launch one tq_unified/baseline service; --dry-run prints configuration only."""

import argparse
import json
import os
import shlex
from pathlib import Path


def build_command(model, mode, mtp, model_path, devices, host, port):
    tp = 8 if model == "glm52" else 16
    visible = devices.split(",")
    if len(visible) != tp or len(set(visible)) != tp or not all(x.isdigit() for x in visible):
        raise ValueError(f"{model} requires {tp} distinct numeric device IDs")
    if mtp not in (1, 3, 5, 7) or mode not in ("baseline", "tq_unified"):
        raise ValueError("Unsupported benchmark MTP or arm")
    capture = [(mtp + 1) * b for b in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)]
    speculative = {"method": "mtp", "num_speculative_tokens": mtp}
    if model == "glm52":
        # Explicitly preserves the frozen overlay's forced-eager GLM draft behavior.
        speculative["enforce_eager"] = True
    command = [
        "vllm",
        "serve",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        model + "-tq_unified-64k",
        "--tensor-parallel-size",
        str(tp),
        "--pipeline-parallel-size",
        "1",
        "--max-model-len",
        "65552",
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        "512",
        "--kv-cache-dtype",
        "turboquant_4bit_nc",
        "--additional-config",
        json.dumps({"enable_tq_unified_attention": mode == "tq_unified"}),
        "--dtype",
        "bfloat16",
        "--trust-remote-code",
        "--gpu-memory-utilization",
        "0.9",
        "--speculative-config",
        json.dumps(speculative),
        "--compilation-config",
        json.dumps({"cudagraph_capture_sizes": capture, "cudagraph_mode": "FULL_DECODE_ONLY"}),
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--no-enable-log-requests",
        "--generation-config",
        "vllm",
        "--seed",
        "20261021",
        "--uvicorn-log-level",
        "warning",
        "--safetensors-load-strategy",
        "eager",
    ]
    environment = {
        "ASCEND_RT_VISIBLE_DEVICES": devices,
        "VLLM_ASCEND_TQ_FUSED_DECODE_GROUP_SIZE": "0",
        "VLLM_ASCEND_TQ_PREFILL_GROUP_SIZE": "0",
        "TOKENIZERS_PARALLELISM": "false",
    }
    return command, environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("glm52", "dsv32"))
    parser.add_argument("mode", choices=("baseline", "tq_unified"))
    parser.add_argument("mtp", type=int, choices=(1, 3, 5, 7))
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--devices", required=True, help="Explicit free device IDs, comma-separated")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18086)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    command, environment = build_command(
        args.model, args.mode, args.mtp, args.model_path, args.devices, args.host, args.port
    )
    print(json.dumps({"environment": environment, "command": command}, indent=2), flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if not args.model_path.is_dir():
        parser.error(f"Model directory not found: {args.model_path}")
    os.environ.update(environment)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
