# SPDX-License-Identifier: Apache-2.0
"""CPU-only launch matrix checks; never starts a process or imports torch."""

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("tq_unified_serve", ROOT / "tools/tq_unified/serve.py")
SERVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SERVE)


class TqUnifiedLaunchTest(unittest.TestCase):
    def test_matrix(self):
        for model, tp in (("glm52", 8), ("dsv32", 16)):
            for mode in ("baseline", "tq_unified"):
                for mtp in (1, 3, 5, 7):
                    cmd, env = SERVE.build_command(
                        model, mode, mtp, "/models/full", ",".join(map(str, range(tp))), "127.0.0.1", 18086
                    )
                    get = lambda key, command=cmd: command[command.index(key) + 1]
                    self.assertEqual(get("--max-model-len"), "65552")
                    self.assertEqual(get("--max-num-batched-tokens"), "512")
                    self.assertEqual(get("--tensor-parallel-size"), str(tp))
                    self.assertIn("--no-async-scheduling", cmd)
                    self.assertIn("--no-enable-prefix-caching", cmd)
                    self.assertEqual(
                        json.loads(get("--additional-config")), {"enable_tq_unified_attention": mode == "tq_unified"}
                    )
                    self.assertNotIn("VLLM_ASCEND_TQ_UNIFIED_ATTENTION", env)
                    self.assertEqual(env["VLLM_ASCEND_TQ_FUSED_DECODE_GROUP_SIZE"], "0")
                    self.assertEqual(env["VLLM_ASCEND_TQ_PREFILL_GROUP_SIZE"], "0")
                    graph = json.loads(get("--compilation-config"))
                    self.assertEqual(graph["cudagraph_mode"], "FULL_DECODE_ONLY")
                    self.assertEqual(graph["cudagraph_capture_sizes"][-1], 32 * (mtp + 1))
                    draft = json.loads(get("--speculative-config"))
                    self.assertEqual(draft["num_speculative_tokens"], mtp)
                    self.assertEqual(draft.get("enforce_eager", False), model == "glm52")

    def test_invalid_devices(self):
        for devices in ("0", "0,1,2,3,4,5,6,6", "0,1,2,3,4,5,6,a"):
            with self.assertRaises(ValueError):
                SERVE.build_command("glm52", "tq_unified", 3, "/models/full", devices, "127.0.0.1", 18086)


if __name__ == "__main__":
    unittest.main()
