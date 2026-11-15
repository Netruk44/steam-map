"""Report the implementation selected by Transformers' optional-kernel wrappers."""
import importlib
import importlib.metadata
import inspect
import traceback

OPERATIONS = {
    'causal_conv1d_fn': ('causal_conv1d_fn', 'causal_conv1d'),
    'causal_conv1d_update': ('causal_conv1d_update', 'causal_conv1d'),
    'chunk_gated_delta_rule': ('torch_chunk_gated_delta_rule', 'fla'),
    'fused_recurrent_gated_delta_rule': ('torch_recurrent_gated_delta_rule', 'fla'),
}


def base_environment_constraints(frozen):
    """Allow a matched FLA replacement while preserving the rest of the stack."""
    lines = []
    for line in frozen.splitlines():
        name = line.strip().split('==', 1)[0].split('[', 1)[0].lower().replace('_', '-')
        if name not in {'fla-core', 'flash-linear-attention'}:
            lines.append(line)
    return '\n'.join(lines) + '\n'


def kernel_import_diagnostics():
    """Reproduce direct imports so Transformers' swallowed exceptions are visible."""
    report = {}
    imports = {'causal_conv1d': ('causal_conv1d_fn', 'causal_conv1d_update'),
               'fla.ops.gated_delta_rule': ('chunk_gated_delta_rule', 'fused_recurrent_gated_delta_rule')}
    for name, functions in imports.items():
        try:
            module = importlib.import_module(name)
            if not all(callable(getattr(module, function, None)) for function in functions):
                raise ImportError('Missing callable exports: ' + ', '.join(functions))
            report[name] = {'status': 'complete', 'file': getattr(module, '__file__', None)}
        except Exception as exc:
            report[name] = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                            'traceback': traceback.format_exc()}
    return report


def selected_implementation(function, package):
    """Pinned Transformers 5.21 dispatch is closed over its chosen implementation.

    Do not infer selection merely from package presence or __module__: wraps()
    deliberately retains the reference function's name/module in the fast path.
    Unknown wrapper formats are reported as unknown rather than assumed fast.
    """
    seen = set()
    while callable(function) and id(function) not in seen:
        seen.add(id(function))
        provider = getattr(function, '__module__', '')
        if provider == package or provider.startswith(package + '.'):
            return {'status': 'optimized', 'provider': provider}
        if inspect.isfunction(function):
            closure = inspect.getclosurevars(function).nonlocals
            if 'is_new_implementation' in closure and 'implementation' in closure:
                selected = closure['implementation']
                return {'status': 'optimized' if closure['is_new_implementation'] else 'reference',
                        'provider': getattr(selected, '__module__', None)}
        function = getattr(function, '__wrapped__', None)
    return {'status': 'unknown', 'provider': None}


def qwen_kernel_status(module=None):
    if module is None:
        module = importlib.import_module('transformers.models.qwen3_5.modeling_qwen3_5')
    operations = {name: selected_implementation(getattr(module, attribute, None), package)
                  for name, (attribute, package) in OPERATIONS.items()}
    versions = {}
    for name in ['causal-conv1d', 'flash-linear-attention', 'fla-core', 'triton']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'operations': operations, 'package_versions': versions,
            'import_diagnostics': kernel_import_diagnostics(),
            'all_optimized': all(row['status'] == 'optimized' for row in operations.values()),
            'note': 'Dispatch selection inspection, not a GPU execution test. Run a bounded model smoke test before the full benchmark.'}


def require_optimized(report):
    missing = [name + '=' + row['status'] for name, row in report['operations'].items()
               if row['status'] != 'optimized']
    if missing:
        failures = [name + ': ' + row['error'] for name, row in report.get('import_diagnostics', {}).items()
                    if row['status'] == 'failed']
        detail = ' Import errors: ' + '; '.join(failures) if failures else ''
        raise RuntimeError('Optimized Qwen kernels required, but ' + ', '.join(missing) +
                           '.' + detail + ' Inspect kernel import diagnostics, repair the dependency error, and start a fresh Python process. No model weights have been loaded by this check.')
