"""Run the actual Python wrappers with a recording native provider, without CANN."""
import importlib.util
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]


class UrmaApiTest(unittest.TestCase):
    def setUp(self):
        torch = MagicMock()
        native = MagicMock()
        native.get_symm_buffer_size_for_mega_moe.return_value = (128, lambda _: [None] * 13)
        native.SymmBuffer.return_value.buffer.nbytes = 128
        spec = importlib.util.spec_from_file_location(
            'mock_dg.mega.inference', ROOT / 'deep_gemm/mega/inference.py')
        self.api = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'mock_dg': MagicMock(_C=native), 'torch': torch,
                                      'torch.distributed': torch.distributed}):
            spec.loader.exec_module(self.api)
        self.native = native
        self.group = MagicMock()
        self.group.size.return_value = 8
        self.group.rank.return_value = 0

    def buffer(self, **kwargs):
        return self.api.SymmBuffer(self.group, 576, 384, 8, 7168, 3072, 1, **kwargs)

    def launch(self, buf, **kwargs):
        # Old positional signature through rms_weight, including GLM soft_clamp.
        self.api.fp8_fp4_mega_moe(None, None, None, buf, None, None, None, (1, 1, 32),
                                   'swiglu', 7., True, True, None, **kwargs)
        args, kw = self.native.fp8_fp4_mega_moe.call_args
        src = (ROOT / 'csrc/apis/mega_moe.hpp').read_text().split('m.def("fp8_fp4_mega_moe"')[1]
        names = re.findall(r'py::arg\("(\w+)"\)', src)
        self.assertEqual(len(names), len(args) + len(kw))
        result = dict(zip(names, args), **kw)
        self.assertIs(result['soft_clamp'], True)
        self.assertEqual(result['activation_clamp_opt'], 7.)
        self.assertEqual(result['hidden'], 7168)
        return result

    def test_default_mte(self):
        params = self.launch(self.buffer())
        self.assertFalse(params['combine_urma'])
        self.assertEqual(params['pod_union_sync'], 0)
        self.native.SymmBuffer.return_value.prepare_combine_urma.assert_not_called()

    def test_normal_only(self):
        root = self.buffer(normal_only=True)
        self.assertIs(self.native.get_symm_buffer_size_for_mega_moe.call_args.args[-1], True)
        view = self.buffer(base=root)
        self.assertIs(self.launch(view)['low_latency'], False)
        with self.assertRaises(ValueError):
            self.buffer(base=root, normal_only=False)
        with self.assertRaises(ValueError):
            view.prepare_combine_urma()
        with self.assertRaises(ValueError):
            self.launch(view, low_latency=True)
        with self.assertRaises(ValueError):
            self.launch(root, combine_urma=True)
        with self.assertRaises(ValueError):
            self.buffer(normal_only=True, union_port_ids=[i // 8 for i in range(32)], union_sync='v5')
        self.native.SymmBuffer.return_value.prepare_combine_urma.assert_not_called()

    def test_ep8_ctp(self):
        buf = self.buffer()
        buf.prepare_combine_urma()
        buf.handle.prepare_combine_urma.assert_called_once_with([])
        params = self.launch(buf, low_latency=True, combine_urma=True)
        self.assertTrue(params['combine_urma'])
        self.assertEqual(params['pod_union_sync'], 0)

    def test_v5_inheritance(self):
        for ep in (32, 64):
            self.group.size.return_value = ep
            ports = [i // 8 for i in range(ep)]
            buf = self.buffer(union_sync='v5', union_port_ids=ports)
            buf.prepare_combine_urma(ports)
            view = self.buffer(base=buf)
            self.assertIs(buf.handle, view.handle)
            params = self.launch(view, low_latency=True, combine_urma=True)
            self.assertTrue(params['combine_urma'])
            self.assertEqual(params['pod_union_sync'], 5)
            with self.assertRaises(ValueError):
                self.buffer(base=buf, union_sync='v3')

    def test_reject_invalid_ports(self):
        for ep in (8, 32, 64):
            self.group.size.return_value = ep
            with self.assertRaises(ValueError):
                self.buffer(union_sync='v5', union_port_ids=[0] * ep)


if __name__ == '__main__':
    unittest.main()
