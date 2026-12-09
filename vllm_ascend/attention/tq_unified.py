# SPDX-License-Identifier: Apache-2.0
"""Shape-only eligibility for unified TQ4 attention; values stay on device."""

import torch

MAX_TOKENS = 16384
MAX_TOPK = 2048
QUERY_DIM = 576
PAGE_TOKENS = 128
TQ4_SLOT_BYTES = 386


def supports_unified_attention(query, kv, indices, table, ends, lengths) -> bool:
    if query.ndim != 3 or query.shape[0] == 0 or query.shape[1] not in (8, 16):
        return False
    if query.shape[2] != QUERY_DIM or query.dtype not in (torch.float16, torch.bfloat16):
        return False
    if (
        kv.ndim != 4
        or kv.shape[0] == 0
        or tuple(kv.shape[1:]) != (PAGE_TOKENS, 1, TQ4_SLOT_BYTES)
        or kv.dtype != torch.int8
    ):
        return False
    if indices.ndim != 3 or tuple(indices.shape[:2]) != (query.shape[0], 1):
        return False
    if not 0 < indices.shape[-1] <= MAX_TOPK or indices.dtype != torch.int32:
        return False
    if ends.ndim != 1 or ends.shape[0] == 0 or ends.dtype != torch.int32:
        return False
    if lengths.shape != ends.shape or lengths.dtype != torch.int32:
        return False
    if table.ndim != 2 or table.shape[0] != ends.shape[0] or table.shape[1] == 0 or table.dtype != torch.int32:
        return False
    return query.shape[0] <= MAX_TOKENS and all(
        tensor.is_contiguous() and tensor.device == query.device
        for tensor in (query, kv, indices, table, ends, lengths)
    )
