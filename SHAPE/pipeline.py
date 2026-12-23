"""Run only the final learned-context SHAPE model, synchronously."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import torch

from SHAPE.reproduce import (MODEL_INPUTS, STAGE1_INPUTS, STAGE1_MECHANISM,
                             check_inputs, evaluate, generate, read_spec)
from SHAPE.stage3.contracts import (require_current_tokenizer_training, require_scalar,
                                    sha256_file, write_json)
from SHAPE.stage3.landing_head import STAGE1_MODE

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = ('nyc_to_ca', 'nyc_to_paris', 'ca_to_nyc', 'ca_to_paris')


def _grid_inputs(spec, output, fresh_grid, grid_checkpoint):
    if fresh_grid and grid_checkpoint is not None:
        raise ValueError('Choose either a fresh grid or an existing Stage 1 checkpoint')
    if fresh_grid:
        grid_checkpoint = output / 'training/grid.pth'
    elif grid_checkpoint is None and spec.get('mechanism') == STAGE1_MECHANISM:
        grid_checkpoint = spec['grid_checkpoint']
    if grid_checkpoint is None:
        return {}
    directory = output / 'data/grid_latents'
    return dict(grid_checkpoint=str(Path(grid_checkpoint).resolve()),
                source_grid_latents=str(directory / (spec['source_city'] + '_latent.npz')),
                target_grid_latents=str(directory / (spec['target_city'] + '_latent.npz')))


def training_plan(spec, output, device='cpu', fresh_grid=False, grid_checkpoint=None,
                  reuse_tokenizer=None):
    """Reuse supplied Stage 1 events by default, then fit all later components."""
    output = Path(output).resolve()
    source = spec['source_city']
    training, data = output / 'training', output / 'data'
    grid = _grid_inputs(spec, output, fresh_grid, grid_checkpoint)
    refit = reuse_tokenizer is None
    event_dir = data / 'events' if grid and refit else Path(spec['source_events'])
    codes = data / 'source_codes.npz' if refit else spec['source_codes']
    paths = {source: dict(latent_file=str(data / 'grid_latents' / f'{source}_latent.npz'),
                          out_dir=str(event_dir))}
    commands = []
    def add(*args):
        commands.append([sys.executable, '-u', '-m', 'SHAPE', *map(str, args)])
    if fresh_grid:
        add('train-grid', '--checkpoint', training / 'grid.pth', '--history', training / 'grid_history.json',
            '--device', device, '--epochs', 200, '--seed', 42)
    if grid:
        add('extract-grid', '--checkpoint', grid['grid_checkpoint'], '--output-dir', data / 'grid_latents',
            '--cities', source, spec['target_city'], '--device', device)
    if refit:
        if grid:
            add('prepare-events', '--city', source, '--config', output / 'city_paths.json', '--seed', 42)
        add('train-tokenizer', '--city', source, '--data-dir', event_dir, '--device', device,
            '--quantizer-type', 'fsq', '--num-quantizers', 3, '--codebook-size', 64,
            '--fsq-levels', '4,4,4', '--jump-aux-weight', 0, '--poi-aux-weight', 0,
            '--time-aux-weight', 0, '--encoder-perturb-mode', 'iid', '--encoder-perturb-sigma', .1,
            '--epochs', 50, '--batch-size', 196, '--max-attention-cells', 8388608, '--seed', 42,
            '--save-dir', training, '--model-name', 'tokenizer.pth',
            '--history-name', 'tokenizer_history.json', '--plot-path', training / 'tokenizer.png')
        add('encode-source', '--source-city', source, '--data-dir', event_dir,
            '--checkpoint', training / 'tokenizer.pth', '--grid-csv', spec['source_grid'],
            '--output', codes, '--device', device, '--batch-size', 1, '--seed', 42,
            '--expected-jump-aux-weight', 0, '--expected-poi-aux-weight', 0,
            '--expected-time-aux-weight', 0, '--require-no-time-aux', '--city-config', output / 'city_paths.json')
    pooled = [ROOT / 'dataset' / f'{city}_grid_merged_features.csv' for city in ('CA', 'NYC', 'PARIS')]
    mode = STAGE1_MODE if grid else 'l2_attributes'
    source_latents = ['--grid-latents', grid['source_grid_latents']] if grid else []
    add('train-landing', '--codes', codes, '--grid-csv', spec['source_grid'],
        '--output', training / 'landing.pth', '--mode', mode, *source_latents, '--device', device,
        '--epochs', 20, '--batch-size', 4096, '--seed', 42)
    for path in pooled:
        commands[-1] += ['--normalization-grid-csv', str(path)]
    add('train-landing-weights', '--codes', codes,
        '--landing-checkpoint', training / 'landing.pth', '--source-grid', spec['source_grid'],
        *source_latents, '--output', training / 'landing_weights', '--device', device, '--seed', 42)
    add('train-context', '--codes', codes,
        '--landing-checkpoint', training / 'landing.pth', '--source-grid', spec['source_grid'],
        '--learned-landing-checkpoint', training / 'landing_weights/learned_landing.pth',
        *source_latents, '--pooled-grids', *pooled, '--output', training / 'context', '--device', device)
    return commands, paths


def train(spec, output, device, fresh_grid=False, grid_checkpoint=None, reuse_tokenizer=None):
    output = Path(output).resolve()
    grid = _grid_inputs(spec, output, fresh_grid, grid_checkpoint)
    if reuse_tokenizer is not None:
        reuse_tokenizer = Path(reuse_tokenizer).resolve()
        with np.load(spec['source_codes'], allow_pickle=False) as archive:
            require_current_tokenizer_training(archive)
            require_scalar(archive, 'source_city', spec['source_city'])
            require_scalar(archive, 'tokenizer_sha256', sha256_file(reuse_tokenizer))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'data').mkdir()
    (output / 'training').mkdir()
    commands, paths = training_plan(spec, output, device, fresh_grid, grid_checkpoint, reuse_tokenizer)
    write_json(output / 'city_paths.json', paths)
    receipt = dict(status='running', commands=commands, completed_stages=0,
                   landing_mode=STAGE1_MODE if grid else 'l2_attributes',
                   reused_source_codes=reuse_tokenizer is not None,
                   target_trajectories_used_for_training=False, training_seed=42)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    try:
        for index, command in enumerate(commands, 1):
            print(shlex.join(command), flush=True)
            with (output / f'stage_{index:02d}.log').open('w') as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               env=env, check=True)
            receipt['completed_stages'] = index
        fitted = dict(spec, tokenizer_checkpoint=str(reuse_tokenizer or output / 'training/tokenizer.pth'),
                      landing_checkpoint=str(output / 'training/landing.pth'),
                      learned_landing_checkpoint=str(output / 'training/landing_weights/learned_landing.pth'),
                      learned_context_checkpoint=str(output / 'training/context/learned_context.pth'))
        bound_keys = set(MODEL_INPUTS)
        if reuse_tokenizer is None:
            fitted.update(source_codes=str(output / 'data/source_codes.npz'),
                          source_events=paths[spec['source_city']]['out_dir'])
            bound_keys.add('source_codes')
        if grid:
            fitted.update(**grid, mechanism=STAGE1_MECHANISM)
            fitted.pop('model_source_commit', None)
            bound_keys.update(STAGE1_INPUTS)
        # Preserve the release checksums of evaluation-only inputs without opening them.
        fitted['expected_sha256'] = dict(spec['expected_sha256'])
        fitted['expected_sha256'].update({key: sha256_file(fitted[key]) for key in sorted(bound_keys)})
        write_json(output / 'transfer.json', fitted)
        receipt['status'] = 'complete'
        return fitted
    except BaseException as error:
        receipt.update(status='failed', error=repr(error))
        raise
    finally:
        write_json(output / 'training_manifest.json', receipt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--direction', choices=(*DIRECTIONS, 'all'), default='all')
    inputs.add_argument('--spec', help='Use a transfer.json produced by training for generation or evaluation')
    parser.add_argument('--mode', choices=('verify', 'generate', 'reproduce', 'train'), default='verify',
                        help='verify assets; generate five seeds; reproduce generates and evaluates; train refits Stage 2 and all Stage 3 weights, then generates and evaluates')
    parser.add_argument('--output', default='results/shape')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--lanes', type=int, default=1)
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument('--fresh-grid', action='store_true',
                      help='Refit Stage 1, prepare source events and match target embeddings in Stage 3')
    grid.add_argument('--grid-checkpoint', type=Path,
                      help='Reuse a trained grid.pth for source events and Stage 3 target embedding matching')
    parser.add_argument('--reuse-tokenizer', type=Path,
                        help='Keep the supplied source codes and their matching tokenizer.pth fixed. '
                             'Use with --grid-checkpoint to refit only Stage 3 with target embeddings.')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.lanes < 1:
        parser.error('--lanes must be positive')
    if (args.fresh_grid or args.grid_checkpoint or args.reuse_tokenizer) and args.mode != 'train':
        parser.error('--fresh-grid, --grid-checkpoint and --reuse-tokenizer require --mode train')
    torch.set_num_threads(1)
    directions = DIRECTIONS if args.direction == 'all' else (args.direction,)
    spec_paths = [Path(args.spec)] if args.spec else [ROOT / 'configs' / f'{d}.json' for d in directions]
    for spec_path in spec_paths:
        spec = read_spec(spec_path, require_fitted=args.mode in ('generate', 'reproduce'))
        direction = spec['direction']
        destination = Path(args.output).resolve() / direction
        if args.dry_run:
            print(f'{direction}: {args.mode}; latest learned context; five generation seeds')
            if args.mode == 'train':
                commands, _ = training_plan(spec, destination / 'fit', args.device, args.fresh_grid,
                                            args.grid_checkpoint, args.reuse_tokenizer)
                for command in commands:
                    print(shlex.join(command))
            continue
        if args.mode == 'verify':
            from SHAPE.verify import verify
            verify(spec_path)
            continue
        check_inputs(spec, generation=args.mode in ('generate', 'train'), require_fitted=args.mode != 'train')
        destination.mkdir(parents=True, exist_ok=False)
        if args.mode == 'train':
            spec = train(spec, destination / 'fit', args.device, args.fresh_grid,
                         args.grid_checkpoint, args.reuse_tokenizer)
        predictions = generate(spec, destination / 'generation', args.device, args.lanes)
        if args.mode != 'generate':
            evaluate(spec, predictions, destination / 'evaluation')


if __name__ == '__main__':
    main()
