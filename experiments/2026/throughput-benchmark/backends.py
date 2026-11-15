"""Explicit device placement; no automatic CPU offload or silent backend changes."""
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))


def placement_metadata(model, expected_device):
    """Inspect actual tensors; Accelerate's optional hf_device_map is metadata only."""
    def canonical(device):
        value = str(device)
        return value + ':0' if value in ('cuda', 'mps') else value

    expected = canonical(expected_device)
    parameters = Counter()
    misplaced = []
    for name, tensor in model.named_parameters():
        device = canonical(tensor.device)
        parameters[device] += 1
        if device != expected and len(misplaced) < 8:
            misplaced.append(f'{name}: {device}')
    if not parameters:
        raise RuntimeError('Cannot verify placement: model has no parameters')
    if misplaced:
        raise RuntimeError(f'Model parameters must all be on {expected}; found ' + ', '.join(misplaced))
    buffers = Counter(canonical(tensor.device) for _, tensor in model.named_buffers())
    declared = getattr(model, 'hf_device_map', None)
    return {'requested_device': expected,
            'parameter_tensor_counts_by_device': dict(parameters),
            'buffer_tensor_counts_by_device': dict(buffers),
            'hf_device_map': {str(k): str(v) for k, v in declared.items()} if isinstance(declared, Mapping) else None,
            'placement_validation': 'All named parameters verified on requested device; buffer devices recorded separately'}


def segmentation_engine(backend, model_path, memory_gib, quantization, require_optimized_kernels=False):
    from llm_segment_reviews import Engine
    if backend == 'mlx':
        engine = Engine({'directory': str(model_path)}, memory_gib)
        engine.benchmark_identity = {'backend': 'MLX', 'quantization': 'MLX affine 4-bit, group size 64',
                                     'device': engine.mx.device_info(), 'prefill_step': 256}
        return engine
    return cuda_engine(model_path, quantization, require_optimized_kernels)


class CUDAMemory:
    def __init__(self, torch):
        self.torch = torch

    def reset_peak_memory(self):
        self.torch.cuda.reset_peak_memory_stats()

    def get_peak_memory(self):
        return self.torch.cuda.max_memory_allocated()


def torch_generate(model, torch, device, prompt_ids, state, allowed_tokens, advance, max_tokens, synchronize):
    """Cached serial decoding; the CPU unit test exercises the same control flow."""
    steps = []
    cache = None
    current = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    try:
        with torch.inference_mode():
            for _ in range(max_tokens):
                if state.complete:
                    break
                output = model(input_ids=current, past_key_values=cache, use_cache=True,
                               return_dict=True, logits_to_keep=1)
                cache = output.past_key_values
                allowed = list(allowed_tokens())
                if not allowed:
                    raise ValueError('Constraint has no valid continuation')
                if len(allowed) == 1:
                    token = allowed[0]
                else:
                    values = output.logits[0, -1, allowed]
                    if not torch.isfinite(values).all().item():
                        raise ValueError('Non-finite allowed logits')
                    token = allowed[values.argmax().item()]
                advance(token)
                steps.append({'token': token, 'allowed_token_count': len(allowed)})
                del output
                current = torch.tensor([[token]], device=device, dtype=torch.long)
        if not state.complete:
            raise ValueError('Output budget exhausted; truncated segmentation is a failure')
        synchronize()
        return steps
    finally:
        del cache, current
        synchronize()


def cuda_engine(model_path, quantization, require_optimized_kernels=False):
    import torch
    import transformers
    from llm_segment_reviews import Engine
    from kernel_status import qwen_kernel_status, require_optimized

    class CUDAEngine(Engine):
        def __init__(self):
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable; refusing CPU fallback')
            kernels = qwen_kernel_status()
            if require_optimized_kernels:
                require_optimized(kernels)
            torch.manual_seed(0)
            self.mx = CUDAMemory(torch)
            self.lexical = None
            # Shared frozen tokenizer/template makes prompt bytes and token IDs
            # identical to the Mac baseline, independent of HF repository metadata.
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                ROOT / 'data/segment-tokenizer', local_files_only=True, trust_remote_code=False)
            self.tokenizer.backend_tokenizer.normalizer = None
            config = transformers.AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
            if config.model_type != 'qwen3_5':
                raise ValueError('This fixture benchmarks Qwen3.8-27B (qwen3_5 architecture) only')
            kwargs = {'local_files_only': True, 'trust_remote_code': False,
                      'device_map': {'': 'cuda:0'}, 'dtype': torch.bfloat16,
                      'attn_implementation': 'sdpa'}
            if quantization == 'nf4':
                kwargs['quantization_config'] = transformers.BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type='nf4',
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
            self.model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(model_path, **kwargs).eval()
            torch.cuda.synchronize()
            self.benchmark_identity = {
                'backend': 'Transformers CUDA serial constrained decoding',
                'quantization': quantization, 'compute_dtype': 'bfloat16',
                'attention': 'sdpa; linear-attention dispatch recorded separately',
                'linear_attention_kernels': kernels,
                'device': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda,
                'total_device_bytes': torch.cuda.get_device_properties(0).total_memory,
                'prefill_step': 'full prompt', 'cpu_offload': False,
                **placement_metadata(self.model, 'cuda:0')}

        def generate(self, prompt_ids, state, allowed_tokens, advance, max_tokens):
            return torch_generate(self.model, torch, 'cuda:0', prompt_ids, state, allowed_tokens,
                                  advance, max_tokens, torch.cuda.synchronize)

    return CUDAEngine()


def embedding_engine(model_path, device, dtype, mps_pad_multiple):
    import torch
    from transformers import AutoModel, AutoTokenizer
    from qwen3_model import Qwen3Model

    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; refusing CPU fallback')

    class Encoder(Qwen3Model):
        def __init__(self):
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True,
                                                           padding_side='left', trust_remote_code=False)
            self._tokenizer_lock = threading.Lock()
            self.max_length = 8192
            self.mps_pad_multiple = mps_pad_multiple
            self.memory_log_every = 0
            self._embedding_calls = 0
            self.model = AutoModel.from_pretrained(model_path, local_files_only=True,
                torch_dtype=getattr(torch, dtype), device_map={'': device}, trust_remote_code=False).eval()

        def synchronize(self):
            if device == 'cuda':
                torch.cuda.synchronize()
            else:
                torch.mps.synchronize()

        def reset_peak(self):
            if device == 'cuda':
                torch.cuda.reset_peak_memory_stats()

        def memory(self):
            if device == 'cuda':
                return {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                        'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
            return self.memory_stats()

    engine = Encoder()
    engine.synchronize()
    engine.benchmark_identity = {
        'backend': 'Transformers PyTorch', 'device': device, 'dtype': str(next(engine.model.parameters()).dtype),
        'cuda': torch.version.cuda if device == 'cuda' else None,
        'device_name': torch.cuda.get_device_name(0) if device == 'cuda' else 'Apple MPS',
        'mps_padding_multiple': mps_pad_multiple if device == 'mps' else None,
        'pooling': 'last real token; L2 normalized', 'max_length': 8192,
        'use_cache': False, 'cpu_offload': False,
        'allocator_cleanup': 'Frozen production wrapper: release MPS cache after each batch; CUDA retains allocator cache'}
    return engine
