#!/usr/bin/env python3
"""Portable fixed-workload benchmarks. Model download is a separate command."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from common import ROOT, aggregate, band, environment, journal, load_rows, save, sha, timed_attempt, verify


def local_model(args, kind):
    path = args.model.resolve() if args.model else ROOT / 'models' / kind
    if not (path / 'config.json').is_file():
        raise ValueError(f'Model missing at {path}. Run the download command first or pass --model PATH.')
    return path


def model_identity(path):
    names = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja']
    return {'path': str(path), 'asset_sha256': {n: sha((path / n).read_bytes()) for n in names if (path / n).exists()},
            'weight_files': {p.name: p.stat().st_size for p in sorted(path.glob('*.safetensors'))},
            'download_record': json.loads((path / 'benchmark-download.json').read_bytes()) if (path / 'benchmark-download.json').exists() else None,
            'note': 'Local overrides identify config/tokenizer hashes and weight sizes; weights are not rehashed by the benchmark.'}


def download(args):
    # No vendor imports before download: the original MLX runner enables offline mode.
    from huggingface_hub import snapshot_download
    kind = 'embedding' if args.stage == 'embedding' else 'segmentation-' + args.backend
    model = json.loads((ROOT / 'models.json').read_bytes())[kind]
    target = args.model.resolve() if args.model else ROOT / 'models' / kind
    snapshot_download(model['repository'], revision=model['revision'], local_dir=target,
        allow_patterns=['*.safetensors', '*.json', '*.jinja', '*.txt'])
    if kind == 'segmentation-mlx':
        for name, entry in model['files'].items():
            if sha((target / name).read_bytes()) != entry['sha256']:
                raise ValueError('Downloaded MLX asset differs: ' + name)
    save(target / 'benchmark-download.json', model)
    print(target)


def start_run(args, kind):
    verify()
    args.output.mkdir(parents=True, exist_ok=False)
    record = {'kind': kind, 'status': 'running', 'environment': environment(),
              'manifest_sha256': sha((ROOT / 'manifest.json').read_bytes()),
              'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'func'},
              'timing': 'Downloads excluded. Load/startup and warmup reported separately. Loop wall includes inference, validation, printing and incremental JSONL writes. No result-cache reuse.'}
    save(args.output / 'summary.json', record)
    return record


def finish(record, args, rows, elapsed, extra=None):
    record.update(aggregate(rows, elapsed))
    record.update(extra or {})
    record['status'] = 'complete' if not record['failed_items'] else 'complete_with_failures'
    save(args.output / 'summary.json', record)
    print(json.dumps({k: record[k] for k in ['status', 'successful_items', 'failed_items', 'loop_wall_seconds', 'successful_items_per_second_wall']}, indent=2), flush=True)


def run_segmentation(args):
    record = start_run(args, 'segmentation')
    rows = []
    started = None
    try:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        from backends import segmentation_engine
        from llm_segment_reviews import segment
        from llm_demonstrations import load_demonstrations
        selected = [r for r in load_rows('reviews') if r['role'] == args.panel][:args.limit]
        if not selected:
            raise ValueError('Empty selected panel')
        record['selected_ids'] = [r['id'] for r in selected]
        settings = SimpleNamespace(max_context=131072, max_id_tokens=args.max_output_tokens,
                                   candidate_policy='punctuation-lines')
        templates = {n: (ROOT / 'templates' / f'llm-section-{n}.txt').read_text() for n in ['system', 'copy', 'ids']}
        demo = load_demonstrations(ROOT / 'examples/llm-sections-v1.json', 1,
                                   'punctuation-lines', templates, {'cases': selected})
        model_path = local_model(args, 'segmentation-' + args.backend)
        record['model'] = model_identity(model_path)
        start = time.perf_counter()
        engine = segmentation_engine(args.backend, model_path, args.memory_gib, args.quantization,
                                     getattr(args, 'require_optimized_kernels', False))
        # Lexical table is startup work, not an arbitrary first-review surcharge.
        engine.json_tokens()
        record['model_load_and_lexical_seconds'] = time.perf_counter() - start
        record['backend'] = engine.benchmark_identity
        # Verify the fixed prompt/tokenization before timing any inference.
        from llm_constraints import candidates, marked_source
        for row in selected:
            user = templates['ids'].replace('__MARKED_SOURCE__', marked_source(row['text'], candidates(row['text'], 'punctuation-lines')))
            text, ids = engine.prompt(templates['system'], user, demo, 'ids')
            if sha(text.encode()) != row['reference_prompt_sha256'] or sha(json.dumps(ids, separators=(',', ':')).encode()) != row['reference_prompt_ids_sha256']:
                raise ValueError('Prompt bytes/token IDs differ from frozen reference: ' + row['id'])
        record['prompt_parity'] = 'Exact rendered prompt and token-ID hashes matched all selected frozen references'
        save(args.output / 'summary.json', record)

        def one(row):
            result = segment(engine, row['text'], 'ids', settings, templates, demo)
            # segment() itself verifies exact original UTF-8 reconstruction.
            actual, reference = set(result['boundary_offsets']), set(row['reference_boundary_offsets'])
            return {'input_tokens': result['prompt_tokens'], 'generated_tokens': result['generated_tokens'],
                    'boundary_offsets': result['boundary_offsets'], 'sections': len(result['chunks']),
                    'source_tokens': row['source_tokens'], 'raw_response': result['raw_response'],
                    'peak_backend_bytes': result['peak_mlx_bytes'],
                    'reference_exact_boundaries': actual == reference,
                    'boundary_jaccard': len(actual & reference) / len(actual | reference) if actual | reference else 1.,
                    'source_bytes_preserved': True}

        start = time.perf_counter()
        for i in range(args.warmup):
            row = selected[i % len(selected)]
            r = timed_attempt(lambda: one(row), {'phase': 'warmup', 'id': row['id']})
            journal(args.output / 'items.jsonl', r)
            if r['status'] != 'complete':
                raise RuntimeError('Warmup failed: ' + r['error'])
        record['warmup_wall_seconds'] = time.perf_counter() - start
        started = time.perf_counter()
        for repeat in range(args.repeats):
            for index, row in enumerate(selected):
                r = timed_attempt(lambda: one(row), {'phase': 'measured', 'repeat': repeat, 'id': row['id'],
                                  'source_text_sha256': row['text_sha256'], 'source_token_band_upper': band(row['source_tokens'])})
                rows.append(r)
                journal(args.output / 'items.jsonl', r)
                print(f'{repeat + 1}/{args.repeats} {index + 1}/{len(selected)} {row["id"]}: {r["status"]} {r["seconds"]:.3f}s', flush=True)
                if r['status'] != 'complete' and not args.keep_going:
                    raise RuntimeError(r['error'])
        elapsed = time.perf_counter() - started
        bands = {}
        for key in sorted({r['source_token_band_upper'] for r in rows}):
            subset = [r for r in rows if r['source_token_band_upper'] == key]
            bands[key] = aggregate(subset, sum(r['seconds'] for r in subset))
        finish(record, args, rows, elapsed, {'source_token_bands': bands,
            'exact_reference_boundary_fraction': sum(r.get('reference_exact_boundaries', False) for r in rows) / len(rows)})
    except BaseException as exc:
        record.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=f'{type(exc).__name__}: {exc}')
        record['partial_metrics'] = aggregate(rows, time.perf_counter() - started if started else 0)
        save(args.output / 'summary.json', record)
        raise


def run_embedding(args):
    record = start_run(args, 'embedding')
    rows = []
    started = None
    try:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        import numpy as np
        from backends import embedding_engine
        selected = load_rows('pages')[:args.limit]
        record['selected_ids'] = [r['id'] for r in selected]
        model_path = local_model(args, 'embedding')
        record['model'] = model_identity(model_path)
        start = time.perf_counter()
        engine = embedding_engine(model_path, args.device, args.dtype, 128)
        record['model_load_seconds'] = time.perf_counter() - start
        record['backend'] = engine.benchmark_identity
        sizes = [engine.count_document_tokens(r['text']) for r in selected]
        if any(n > 8192 or n != r['input_tokens'] for n, r in zip(sizes, selected)):
            raise ValueError('Page token count differs or exceeds context; no truncation accepted')
        reference = np.load(ROOT / 'data/reference-page-vectors.npy', allow_pickle=False)[:len(selected)]
        batches = [list(range(i, min(i + args.batch_size, len(selected)))) for i in range(0, len(selected), args.batch_size)]

        def encode(indices):
            engine.synchronize()
            vectors = engine._embed_texts([selected[i]['text'] for i in indices], strict=True).float().numpy()
            engine.synchronize()
            if vectors.shape != (len(indices), reference.shape[1]) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
                raise ValueError('Invalid embedding dimensions, values or norm')
            return vectors

        start = time.perf_counter()
        for i in range(args.warmup):
            encode(batches[i % len(batches)])
        record['warmup_wall_seconds'] = time.perf_counter() - start
        engine.reset_peak()
        save(args.output / 'summary.json', record)
        outputs = {}
        started = time.perf_counter()
        for repeat in range(args.repeats):
            for index, indices in enumerate(batches):
                def one():
                    vectors = encode(indices)
                    outputs.update({selected[i]['id']: v.copy() for i, v in zip(indices, vectors)})
                    similarities = np.sum(vectors * reference[indices], axis=1)
                    return {'input_tokens': sum(sizes[i] for i in indices),
                            'reference_cosine_min': float(similarities.min()),
                            'reference_cosine_mean': float(similarities.mean())}
                r = timed_attempt(one, {'phase': 'measured', 'repeat': repeat, 'batch': index,
                    'ids': [selected[i]['id'] for i in indices], 'items': len(indices)})
                rows.append(r)
                journal(args.output / 'items.jsonl', r)
                print(f'{repeat + 1}/{args.repeats} batch {index + 1}/{len(batches)}: {r["status"]} {r["seconds"]:.3f}s', flush=True)
                if r['status'] != 'complete' and not args.keep_going:
                    raise RuntimeError(r['error'])
        elapsed = time.perf_counter() - started
        # Persist vectors after timing. Input order is explicit in this file.
        ids = [r['id'] for r in selected if r['id'] in outputs]
        if ids:
            np.savez(args.output / 'vectors.npz', ids=np.asarray(ids), vectors=np.stack([outputs[k] for k in ids]))
        finish(record, args, rows, elapsed, {'memory': engine.memory(),
            'minimum_reference_cosine': min((r['reference_cosine_min'] for r in rows if r['status'] == 'complete'), default=None),
            'batched_latency_note': 'Median/p95 seconds per item divides each batch duration by batch size; not independent request latency.'})
    except BaseException as exc:
        record.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=f'{type(exc).__name__}: {exc}')
        record['partial_metrics'] = aggregate(rows, time.perf_counter() - started if started else 0)
        save(args.output / 'summary.json', record)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('verify')
    doctor = sub.add_parser('doctor')
    doctor.add_argument('--require-optimized-kernels', action='store_true')
    d = sub.add_parser('download')
    d.add_argument('stage', choices=['segmentation', 'embedding'])
    d.add_argument('--backend', choices=['mlx', 'cuda'], default='mlx')
    d.add_argument('--model', type=Path)
    for name in ['segment', 'embed']:
        s = sub.add_parser(name)
        s.add_argument('--output', type=Path, required=True)
        s.add_argument('--model', type=Path)
        s.add_argument('--limit', type=int, default=512)
        s.add_argument('--warmup', type=int, default=3)
        s.add_argument('--repeats', type=int, default=1)
        s.add_argument('--keep-going', action='store_true', help='Record failures and continue; any failed items make the CLI exit nonzero')
        if name == 'segment':
            s.add_argument('--backend', choices=['mlx', 'cuda'], required=True)
            s.add_argument('--panel', choices=['primary', 'stress'], default='primary')
            s.add_argument('--quantization', choices=['nf4', 'none'], default='nf4')
            s.add_argument('--memory-gib', type=float, default=72)
            s.add_argument('--max-output-tokens', type=int, default=16384)
            s.add_argument('--require-optimized-kernels', action='store_true', help='Fail before loading weights unless all four CUDA linear-attention kernels select optimized implementations')
        else:
            s.add_argument('--device', choices=['mps', 'cuda'], required=True)
            s.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='float32')
            s.add_argument('--batch-size', type=int, default=1)
    args = p.parse_args()
    for key in ['limit', 'repeats', 'batch_size', 'max_output_tokens', 'memory_gib']:
        if hasattr(args, key) and getattr(args, key) <= 0:
            p.error(key + ' must be positive')
    if hasattr(args, 'warmup') and args.warmup < 0:
        p.error('warmup must be nonnegative')
    if args.command == 'segment' and args.require_optimized_kernels and args.backend != 'cuda':
        p.error('--require-optimized-kernels applies to the CUDA backend only')
    if args.command == 'download':
        download(args)
    elif args.command == 'verify':
        print('Verified', len(verify()['files']), 'package files')
    elif args.command == 'doctor':
        report = environment()
        report.pop('installed_packages')
        try:
            import torch
            report.update(cuda_available=torch.cuda.is_available(), cuda_version=torch.version.cuda,
                          cuda_arches=torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
                          mps_available=torch.backends.mps.is_available())
            if torch.cuda.is_available():
                report['gpu'] = torch.cuda.get_device_name(0)
                report['compute_capability'] = torch.cuda.get_device_capability(0)
                report['total_device_bytes'] = torch.cuda.get_device_properties(0).total_memory
                # Exercises the installed binary on the actual device.
                report['cuda_smoke'] = (torch.ones((16, 16), device='cuda') @ torch.ones((16, 16), device='cuda')).sum().item()
                if 'bitsandbytes' in report['packages']:
                    import bitsandbytes as bnb
                    from transformers import Qwen3_5ForConditionalGeneration
                    layer = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=torch.bfloat16,
                                             quant_type='nf4', compress_statistics=True).to('cuda')
                    with torch.inference_mode():
                        result = layer(torch.ones((1, 64), device='cuda', dtype=torch.bfloat16))
                    if not torch.isfinite(result).all().item():
                        raise RuntimeError('NF4 CUDA smoke produced non-finite values')
                    report['nf4_smoke'] = True
                    report['segmentation_model_class'] = Qwen3_5ForConditionalGeneration.__name__
                    from kernel_status import qwen_kernel_status, require_optimized
                    report['linear_attention_kernels'] = qwen_kernel_status()
        except ImportError:
            if 'torch' in report['packages']:
                raise  # Broken torch/model-class/NF4 imports must fail CUDA setup.
        print(json.dumps(report, indent=2), flush=True)
        if args.require_optimized_kernels:
            if 'linear_attention_kernels' not in report:
                raise RuntimeError('Run this check in the CUDA segmentation environment with a visible CUDA device.')
            require_optimized(report['linear_attention_kernels'])
    else:
        (run_segmentation if args.command == 'segment' else run_embedding)(args)
        if json.loads((args.output / 'summary.json').read_bytes())['failed_items']:
            sys.exit(1)


if __name__ == '__main__':
    main()
