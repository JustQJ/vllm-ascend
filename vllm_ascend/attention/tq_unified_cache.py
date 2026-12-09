# SPDX-License-Identifier: Apache-2.0
"""Reuse device plans within a forward-context index-buffer generation."""

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available

FORWARD_CACHE_KEY = "tq_unified_prepared_unions"


def _unified_ops():
    """Resolve the packaged tq_unified ops (cann_ops_transformer torch extension).

    Import the operators only when the unified path is selected.
    """
    from cann_ops_transformer.ops import tq_unified_attention, tq_unified_dynamic, tq_unified_prepare

    return tq_unified_dynamic, tq_unified_prepare, tq_unified_attention


def unified_with_index_cache(impl, query, kv, indices, table, ends, lengths, scale):
    tq_unified_dynamic, tq_unified_prepare, tq_unified_attention = _unified_ops()
    buffer = getattr(impl, "topk_indices_buffer", None)
    if getattr(impl, "use_index_cache", False) is not True or buffer is None or not is_forward_context_available():
        return tq_unified_dynamic(query, kv, indices, table, ends, lengths, scale)
    # The context is fresh for every invocation, including every MTP forward.
    # A producer invalidates all variants; graph replay records its Prepare.
    context = get_forward_context()
    cache = context.additional_kwargs.setdefault(FORWARD_CACHE_KEY, {})
    buffer_key = (buffer.device, buffer.data_ptr())
    if getattr(impl, "skip_topk", False) is not True or buffer_key not in cache:
        cache[buffer_key] = {}
    generation = cache[buffer_key]
    key = (
        tuple(buffer.shape),
        tuple(buffer.stride()),
        indices.data_ptr(),
        tuple(indices.shape),
        tuple(indices.stride()),
        table.data_ptr(),
        ends.data_ptr(),
        lengths.data_ptr(),
        tuple(query.shape),
        tuple(table.shape),
        tuple(ends.shape),
        query.dtype,
        query.device,
    )
    if key not in generation:
        generation[key] = tq_unified_prepare(query, kv, indices, table, ends, lengths)
    return tq_unified_attention(query, kv, table, lengths, generation[key], scale)
