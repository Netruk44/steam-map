import functools
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import backends
import kernel_status


def wrapped_kernel(optimized):
    def reference():
        return 'reference'
    def fast():
        return 'fast'
    fast.__module__ = 'fla.ops.gated_delta_rule'
    implementation = fast if optimized else reference
    is_new_implementation = optimized
    @functools.wraps(reference)
    def wrapped(*args, **kwargs):
        if is_new_implementation:
            return implementation(*args, **kwargs)
        return implementation(*args, **kwargs)
    return wrapped


class KernelTests(unittest.TestCase):
    def test_fla_replacement_constraints_preserve_torch_triton_and_convolution(self):
        frozen = 'torch==2.8.0+cu128\ntriton==3.4.0\nflash-linear-attention==0.6.0\nfla_core==0.6.0\ncausal-conv1d==1.7.0\n'
        self.assertEqual(kernel_status.base_environment_constraints(frozen),
                         'torch==2.8.0+cu128\ntriton==3.4.0\ncausal-conv1d==1.7.0\n')

    def test_import_error_and_traceback_are_preserved(self):
        convolution = SimpleNamespace(causal_conv1d_fn=lambda: None, causal_conv1d_update=lambda: None)
        error = ImportError("cannot import name 'extra' from 'triton.experimental.gluon.language'")
        with patch.object(kernel_status.importlib, 'import_module', side_effect=[convolution, error]):
            imports = kernel_status.kernel_import_diagnostics()
        self.assertEqual(imports['causal_conv1d']['status'], 'complete')
        self.assertEqual(imports['fla.ops.gated_delta_rule']['status'], 'failed')
        self.assertIn('triton.experimental.gluon.language', imports['fla.ops.gated_delta_rule']['traceback'])
        report = {'operations': {'chunk_gated_delta_rule': {'status': 'reference'}}, 'import_diagnostics': imports}
        with self.assertRaisesRegex(RuntimeError, "cannot import name 'extra'"):
            kernel_status.require_optimized(report)

    def test_wrapped_dispatch_not_inferred_from_function_name_or_installed_package(self):
        fast, slow = wrapped_kernel(True), wrapped_kernel(False)
        self.assertEqual(fast.__module__, slow.__module__)
        self.assertEqual(kernel_status.selected_implementation(fast, 'fla')['status'], 'optimized')
        self.assertEqual(kernel_status.selected_implementation(slow, 'fla')['status'], 'reference')
        module = SimpleNamespace(**{attribute: slow for attribute, _ in kernel_status.OPERATIONS.values()})
        with patch.object(kernel_status.importlib.metadata, 'version', return_value='installed'):
            report = kernel_status.qwen_kernel_status(module)
        self.assertFalse(report['all_optimized'])
        with self.assertRaisesRegex(RuntimeError, 'chunk_gated_delta_rule=reference'):
            kernel_status.require_optimized(report)

    def test_nested_wrappers_and_all_four_fast_paths_accepted(self):
        fast = wrapped_kernel(True)
        @functools.wraps(fast)
        def outer(*args, **kwargs):
            return fast(*args, **kwargs)
        module = SimpleNamespace(**{attribute: outer for attribute, _ in kernel_status.OPERATIONS.values()})
        report = kernel_status.qwen_kernel_status(module)
        self.assertTrue(report['all_optimized'])
        kernel_status.require_optimized(report)
        self.assertEqual(len(report['operations']), 4)

    def test_unknown_dispatch_rejected_in_required_mode(self):
        module = SimpleNamespace()
        report = kernel_status.qwen_kernel_status(module)
        self.assertFalse(report['all_optimized'])
        with self.assertRaisesRegex(RuntimeError, '=unknown'):
            kernel_status.require_optimized(report)

    def test_missing_kernels_rejected_before_loading_model_weights(self):
        loader = Mock()
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        transformers = SimpleNamespace(Qwen3_5ForConditionalGeneration=SimpleNamespace(from_pretrained=loader))
        report = {'operations': {'chunk_gated_delta_rule': {'status': 'reference'}}}
        with patch.dict(sys.modules, {'torch': torch, 'transformers': transformers}), \
             patch('kernel_status.qwen_kernel_status', return_value=report):
            with self.assertRaisesRegex(RuntimeError, 'Optimized Qwen kernels required'):
                backends.cuda_engine(Path('/unused'), 'nf4', require_optimized_kernels=True)
        loader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
