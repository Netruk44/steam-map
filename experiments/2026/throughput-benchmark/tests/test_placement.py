"""Device metadata compatibility without CUDA or model downloads."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import backends


class FakeModel:
    def __init__(self, devices=('cuda:0',)):
        self.devices = devices

    def eval(self):
        return self

    def named_parameters(self):
        return iter((f'weight_{i}', SimpleNamespace(device=device)) for i, device in enumerate(self.devices))

    def named_buffers(self):
        return iter([('buffer', SimpleNamespace(device='cuda:0'))])


class PlacementTests(unittest.TestCase):
    def test_optional_map_present_or_none_and_actual_devices_recorded(self):
        model = FakeModel(('cuda:0', 'cuda'))
        model.hf_device_map = {'': 'cuda:0'}
        metadata = backends.placement_metadata(model, 'cuda')
        self.assertEqual(metadata['hf_device_map'], {'': 'cuda:0'})
        self.assertEqual(metadata['parameter_tensor_counts_by_device'], {'cuda:0': 2})
        self.assertEqual(metadata['buffer_tensor_counts_by_device'], {'cuda:0': 1})
        model.hf_device_map = None
        self.assertIsNone(backends.placement_metadata(model, 'cuda:0')['hf_device_map'])

    def test_cpu_or_meta_parameters_rejected_even_if_declared_map_says_cuda(self):
        for device in ['cpu', 'meta', 'cuda:1']:
            with self.subTest(device=device):
                model = FakeModel(('cuda:0', device))
                model.hf_device_map = {'': 'cuda:0'}
                with self.assertRaisesRegex(RuntimeError, 'must all be on cuda:0'):
                    backends.placement_metadata(model, 'cuda:0')

    def test_cuda_constructor_accepts_model_without_hf_device_map(self):
        for quantization in ['nf4', 'none']:
            with self.subTest(quantization=quantization):
                model = FakeModel()
                self.assertFalse(hasattr(model, 'hf_device_map'))
                loader = Mock(return_value=model)
                torch = SimpleNamespace(manual_seed=Mock(), bfloat16='bfloat16',
                    version=SimpleNamespace(cuda='test-cuda'), cuda=SimpleNamespace(
                        is_available=lambda: True, synchronize=Mock(),
                        get_device_name=lambda i: 'Test GPU',
                        get_device_properties=lambda i: SimpleNamespace(total_memory=32 * 2**30)))
                transformers = SimpleNamespace(
                    AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw:
                        SimpleNamespace(backend_tokenizer=SimpleNamespace(normalizer=None))),
                    AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(model_type='qwen3_5')),
                    BitsAndBytesConfig=lambda **kwargs: kwargs,
                    Qwen3_5ForConditionalGeneration=SimpleNamespace(from_pretrained=loader))
                with patch.dict(sys.modules, {'torch': torch, 'transformers': transformers}), \
                     patch('kernel_status.qwen_kernel_status', return_value={'all_optimized': False, 'operations': {}}):
                    engine = backends.cuda_engine(Path('/unused/model'), quantization)
                self.assertEqual(loader.call_args.kwargs['device_map'], {'': 'cuda:0'})
                self.assertIsNone(engine.benchmark_identity['hf_device_map'])
                self.assertEqual(engine.benchmark_identity['parameter_tensor_counts_by_device'], {'cuda:0': 1})


if __name__ == '__main__':
    unittest.main()
