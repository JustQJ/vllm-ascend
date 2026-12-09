# SPDX-License-Identifier: Apache-2.0
import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[3]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / "vllm_ascend" / path)
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


class UnifiedFrameworkTest(unittest.TestCase):
    def setUp(self):
        self.route = module("unified_eligibility", "attention/tq_unified.py")
        self.x = [
            torch.empty(16, 8, 576, dtype=torch.bfloat16),
            torch.empty(64, 128, 1, 386, dtype=torch.int8),
            torch.empty(16, 1, 2048, dtype=torch.int32),
            torch.empty(4, 64, dtype=torch.int32),
            torch.empty(4, dtype=torch.int32),
            torch.empty(4, dtype=torch.int32),
        ]

    def test_all_mtp_lengths(self):
        for n in range(1, 17):
            x = list(self.x)
            x[0] = x[0][:n]
            x[2] = x[2][:n]
            self.assertTrue(self.route.supports_unified_attention(*x))

    def test_shape_only_ragged_padding(self):
        # No .item(), value reads, or state-based prefill/decode distinction.
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("device read")):
            self.assertTrue(self.route.supports_unified_attention(*self.x))

    def test_unsupported(self):
        for idx, t in [
            (0, torch.empty(16, 4, 576)),
            (0, torch.empty(16385, 8, 576, device="meta")),
            (1, torch.empty(64, 128, 1, 386)),
            (2, torch.empty(16, 1, 2049, dtype=torch.int32)),
            (3, torch.empty(3, 64, dtype=torch.int32)),
            (4, torch.empty(4, dtype=torch.int64)),
            (5, torch.empty(3, dtype=torch.int32)),
        ]:
            x = list(self.x)
            x[idx] = t
            self.assertFalse(self.route.supports_unified_attention(*x))

    def test_generation_cache(self):
        # Isolate the forward-context dependency: this test must not load a
        # platform plugin or initialize NPU runtime just to exercise CPU cache logic.
        context_module = ModuleType("vllm.forward_context")
        context_module.get_forward_context = Mock()
        context_module.is_forward_context_available = Mock()
        with patch.dict(sys.modules, {"vllm.forward_context": context_module}):
            cache = module("unified_cache", "attention/tq_unified_cache.py")
        calls = []

        def prepare(*args):
            calls.append("prepare")
            return [object()]

        def attention(*args):
            calls.append("attention")
            return object()

        def full(*args):
            calls.append("full")
            return object()

        context = SimpleNamespace(additional_kwargs={})
        impl = SimpleNamespace(topk_indices_buffer=self.x[2], use_index_cache=True, skip_topk=False)
        with (
            patch.object(cache, "is_forward_context_available", return_value=True),
            patch.object(cache, "get_forward_context", side_effect=lambda: context),
            patch.object(cache, "_unified_ops", return_value=(full, prepare, attention)),
        ):
            cache.unified_with_index_cache(impl, *self.x, 0.1)
            impl.skip_topk = True
            cache.unified_with_index_cache(impl, *self.x, 0.1)
            self.assertEqual(calls, ["prepare", "attention", "attention"])
            impl.skip_topk = False
            cache.unified_with_index_cache(impl, *self.x, 0.1)
            self.assertEqual(calls.count("prepare"), 2)
            context = SimpleNamespace(additional_kwargs={})
            impl.skip_topk = True
            cache.unified_with_index_cache(impl, *self.x, 0.1)
            self.assertEqual(calls.count("prepare"), 3)
            changed = list(self.x)
            changed[4] = changed[4].clone()
            cache.unified_with_index_cache(impl, *changed, 0.1)
            self.assertEqual(calls.count("prepare"), 4)
            impl.use_index_cache = False
            cache.unified_with_index_cache(impl, *self.x, 0.1)
            self.assertEqual(calls[-1], "full")

    def test_sfa_dispatch_requires_unified_when_enabled(self):
        # Execute the actual SFA method with CPU dependencies, avoiding imports
        # of the full model/NPU stack. Verify routing and inverse-transform use.
        path = ROOT / "vllm_ascend/attention/sfa_v1.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        method = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_execute_sparse_flash_attention_process"
        )
        code = compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec")
        unified = Mock(return_value=object())
        namespace = {
            "supports_unified_attention": self.route.supports_unified_attention,
            "unified_with_index_cache": unified,
            "logger": Mock(),
        }
        exec(code, namespace)
        call = namespace["_execute_sparse_flash_attention_process"]
        baseline = object()
        impl = SimpleNamespace(
            enable_sparse_sfa_turboquant=True,
            enable_tq_unified_attention=True,
            _tq_rotate_query=Mock(return_value=self.x[0]),
            turboquant=SimpleNamespace(inverse=Mock(side_effect=lambda value: value)),
            scale=0.1,
            _turboquant_sfa=Mock(return_value=(baseline, None, None)),
        )
        args = [self.x[0], None, (self.x[1],), self.x[2], SimpleNamespace(block_table=self.x[3]), self.x[4], self.x[5]]
        self.assertIs(call(impl, *args), unified.return_value)
        impl.turboquant.inverse.assert_called_with(unified.return_value)
        impl._turboquant_sfa.assert_not_called()
        impl.enable_tq_unified_attention = False
        self.assertIs(call(impl, *args), baseline)
        impl.enable_tq_unified_attention = True
        args[3] = self.x[2].to(torch.int64)
        with self.assertRaisesRegex(ValueError, "enable_tq_unified_attention"):
            call(impl, *args)
        self.assertEqual(unified.call_count, 1)
        self.assertEqual(impl._turboquant_sfa.call_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
