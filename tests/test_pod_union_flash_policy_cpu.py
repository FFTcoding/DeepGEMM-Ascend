"""CPU checks for the optional EP64 Flash routing policy."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch


TEST_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    'pod_union_policy', TEST_DIR.parent / 'deep_gemm/mega/pod_union_policy.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class FlashCombinePolicyTests(unittest.TestCase):
    def test_threshold_override_preserves_large_bs_policy(self):
        flash = dict(ep=64, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                     experts=384, topk=6, shared=1, low_latency=True)
        select = policy.select_pod_union_flash_policy
        with patch.dict(os.environ, {'DEEP_GEMM_POD_UNION_URMA_MIN_TOKENS': '256'}):
            self.assertEqual([select(bs, **flash).backend for bs in (1, 8, 16, 32, 64, 128, 256, 512, 1024)],
                             ['mte', 'mte', 'mte', 'mte', 'mte', 'mte', 'v0', 'v5', 'v5'])
            self.assertEqual(select(32, **flash, force_mte=True).backend, 'mte')
            self.assertEqual(select(32, **(flash | {'ep': 32})).backend, 'mte')

    def test_default_is_limited_to_the_supported_shape(self):
        flash = dict(ep=64, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                     experts=384, topk=6, shared=1, low_latency=None)
        select = policy.select_pod_union_flash_policy
        self.assertEqual(select(1024, **flash).backend, 'v5')
        self.assertEqual(select(1024, **flash, force_mte=True).backend, 'mte')
        for changes in ({'ep': 32}, {'local_ranks': 4}, {'hidden': 7168}, {'shared': 0}, {'low_latency': False}):
            with self.subTest(changes=changes):
                self.assertEqual(select(1024, **(flash | changes)).backend, 'mte')
        for bs in (0, 192, 768, 4096):
            with self.subTest(bs=bs):
                self.assertEqual(select(bs, **flash).backend, 'mte')


if __name__ == '__main__':
    unittest.main()
