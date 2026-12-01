#!/usr/bin/env python3
"""Run the maintained tests using the numbered stages' own environments."""

import argparse
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    '01': '01_gamedataset',
    '02': '02_gametags',
    '03': '03_review-inputs',
    '04': '04_review-segmentation',
    '05': '05_paging',
    '06': '06_embedding',
    '07': '07_aggregation',
    '08': '08_map-export',
    '12': '12_plotly-map',
}

SHARED_TEST_DIRS = (ROOT / 'tests', ROOT / 'tests' / 'pipeline')
# Cross-stage integration defaults to 08 for the numerical export dependencies.
STAGE_MODULES = {
    '03': ('test_compression_audit', 'test_compression_inputs', 'test_input_quality',
           'test_review_inputs', 'test_text_sanitization', 'test_token_density_inputs'),
    '04': ('test_batch_benchmark', 'test_batch_slots', 'test_catalogue_worker_panel',
           'test_continuous_scheduler', 'test_counter_ownership', 'test_fast_inference',
           'test_trace_intervals', 'test_worker_benchmark', 'test_worker_grid',
           'test_worker_grid_summary', 'test_worker_segmentation', 'test_worker_trace'),
    '05': ('test_embedding_templates', 'test_packing_workers', 'test_prune_vectors'),
    '06': ('test_embedding_batches', 'test_embedding_process'),
}
MODULE_OWNERS = {module: stage for stage, modules in STAGE_MODULES.items() for module in modules}
# Keep the integration fixtures together while running these cases in the stage they exercise.
INDIVIDUAL_OWNERS = {
    'test_direct_pipeline.DirectPipelineTests.test_direct_policy_order_sanitization_and_reversible_restore': '03',
    'test_available_pipeline.AvailablePipelineTests.test_resolver_processes_available_flags_before_first_pass_finishes': '04',
    'test_incremental.IncrementalTests.test_segment_command_can_sync_source_and_load_only_for_new_work': '04',
    'test_pipeline.PipelineTests.test_source_preservation_dedup_pooling_and_idempotent_resume': '07',
}


def shared_test_names(stage):
    """Yield modules and individually routed test names for this stage."""
    for directory in SHARED_TEST_DIRS:
        for path in sorted(directory.glob('test_*.py')):
            module = path.stem
            if MODULE_OWNERS.get(module, '08') == stage:
                yield module
    for name, owner in INDIVIDUAL_OWNERS.items():
        if owner == stage:
            yield name


def test_cases(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from test_cases(test)
        else:
            yield test


def run_python_suite(stage, verbosity):
    sys.path[:0] = [str(ROOT), *map(str, SHARED_TEST_DIRS)]
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    local = ROOT / STAGES[stage] / 'tests'
    if local.is_dir():
        suite.addTests(loader.discover(str(local)))
    for name in shared_test_names(stage):
        for test in test_cases(loader.loadTestsFromName(name)):
            if INDIVIDUAL_OWNERS.get(test.id(), stage) == stage:
                suite.addTest(test)
    if not suite.countTestCases():
        print(f'No tests found for stage {stage}', file=sys.stderr)
        return False
    return unittest.TextTestRunner(verbosity=verbosity).run(suite).wasSuccessful()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=STAGES, action='append',
                        help='Run a specific stage. Repeat to select multiple stages.')
    parser.add_argument('-v', '--verbose', action='store_true', help='Show every test result')
    parser.add_argument('--python-suite', choices=STAGES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.python_suite:
        return 0 if run_python_suite(args.python_suite, 2 if args.verbose else 1) else 1

    failed = []
    for stage in dict.fromkeys(args.stage or STAGES):
        directory = ROOT / STAGES[stage]
        print(f'\n{directory.name}', flush=True)
        if stage == '12':
            command = ['node', '--test', *map(str, sorted((directory / 'tests').glob('*.test.mjs')))]
        else:
            python = directory / '.venv' / 'bin' / 'python'
            if not python.is_file():
                print(f'Missing {python}. Run {directory.name}/setup.sh first.', file=sys.stderr)
                failed.append(stage)
                continue
            command = [str(python), str(Path(__file__).resolve()), '--python-suite', stage]
            if args.verbose:
                command.append('--verbose')
        try:
            if subprocess.run(command, cwd=ROOT).returncode:
                failed.append(stage)
        except FileNotFoundError as error:
            print(error, file=sys.stderr)
            failed.append(stage)
    if failed:
        print('Test suites failed for stages ' + ', '.join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
