"""Train, generate and evaluate SHAPE with learned or fixed grid features."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

import torch

from SHAPE.reproduce import MODEL_INPUTS, check_inputs, evaluate, generate, read_spec
from SHAPE.stage2 import poi_events
from SHAPE.stage3.contracts import sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = ('nyc_to_ca', 'nyc_to_paris', 'ca_to_nyc', 'ca_to_paris')


def training_plan(spec, output, device='cpu', fresh_grid=False, *, no_stage1=False, reuse=False):
    """Reuse supplied Stage 1 events by default, then fit all later components."""
    if fresh_grid and no_stage1:
        raise ValueError('Cannot refit and bypass Stage 1 together')
    if reuse and not no_stage1:
        raise ValueError('Only the fixed POI variant can share a source fit')
    if spec.get('grid_ablation'):
        raise ValueError('Start training from a release configuration')
    output = Path(output).resolve()
    source = spec['source_city']
    training, data = output / 'training', output / 'data'
    event_dir = data / 'events' if fresh_grid or no_stage1 else Path(spec['source_events'])
    paths = {source: dict(latent_file=str(data / 'grid_latents' / f'{source}_latent.npz'),
                          out_dir=str(event_dir))}
    commands = []
    def add(*args):
        commands.append([sys.executable, '-u', '-m', 'SHAPE', *map(str, args)])
    if no_stage1:
        paths[source].update(grid_csv=spec['source_grid'], latent_file=str(event_dir / 'poi_grid.npz'))
        add('prepare-poi-events', '--city', source, '--grid-csv', spec['source_grid'],
            '--source-events', spec['source_events'], '--output-dir', event_dir)
        if reuse:
            return commands, paths
        if source == 'ca':
            add('prepare-events', '--city', source, '--config', output / 'city_paths.json',
                '--active-only', '--active-output', data / 'CA_active_grids.csv')
    if fresh_grid:
        add('train-grid', '--checkpoint', training / 'grid.pth', '--history', training / 'grid_history.json',
            '--device', device, '--epochs', 200, '--seed', 42)
        add('extract-grid', '--checkpoint', training / 'grid.pth', '--output-dir', data / 'grid_latents', '--device', device)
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
        '--output', data / 'source_codes.npz', '--device', device, '--batch-size', 1, '--seed', 42,
        '--expected-jump-aux-weight', 0, '--expected-poi-aux-weight', 0,
        '--expected-time-aux-weight', 0, '--require-no-time-aux', '--city-config', output / 'city_paths.json')
    pooled = [ROOT / 'dataset' / f'{city}_grid_merged_features.csv' for city in ('CA', 'NYC', 'PARIS')]
    add('train-landing', '--codes', data / 'source_codes.npz', '--grid-csv', spec['source_grid'],
        '--output', training / 'landing.pth', '--mode', 'l2_attributes', '--device', device,
        '--epochs', 20, '--batch-size', 4096, '--seed', 42)
    if no_stage1 and source == 'ca':
        commands[-1] += ['--ca-active-grids', str(data / 'CA_active_grids.csv')]
    for path in pooled:
        commands[-1] += ['--normalization-grid-csv', str(path)]
    add('train-landing-weights', '--codes', data / 'source_codes.npz',
        '--landing-checkpoint', training / 'landing.pth', '--source-grid', spec['source_grid'],
        '--output', training / 'landing_weights', '--device', device, '--seed', 42)
    add('train-context', '--codes', data / 'source_codes.npz',
        '--landing-checkpoint', training / 'landing.pth', '--source-grid', spec['source_grid'],
        '--learned-landing-checkpoint', training / 'landing_weights/learned_landing.pth',
        '--pooled-grids', *pooled, '--output', training / 'context', '--device', device)
    return commands, paths


def _shared_outputs(spec, event_dir, fit):
    """The two CA releases differ before replacement. Compare the actual training inputs."""
    if (fit.get('grid_ablation') != poi_events.VARIANT or fit['source_city'] != spec['source_city']
            or fit['expected_sha256']['source_grid'] != spec['expected_sha256']['source_grid']):
        raise ValueError('Cannot reuse a different source or grid representation')
    check_inputs(fit, generation=True)
    for name in ('event_driven_data.npz', 'poi_grid.npz', *poi_events.SIDECARS):
        if sha256_file(event_dir / name) != sha256_file(Path(fit['source_events']) / name):
            raise ValueError(f'Cannot share source fit with different {name}')
    return {key: fit[key] for key in ('source_codes', *MODEL_INPUTS)}


def train(spec, output, device, fresh_grid=False, *, no_stage1=False, shared_fit=None):
    output = Path(output).resolve()
    commands, paths = training_plan(spec, output, device, fresh_grid, no_stage1=no_stage1,
                                    reuse=shared_fit is not None)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'data').mkdir()
    if shared_fit is None:
        (output / 'training').mkdir()
    write_json(output / 'city_paths.json', paths)
    receipt = dict(status='running', commands=commands, completed_stages=0,
                   target_trajectories_used_for_training=False, training_seed=42)
    if no_stage1:
        receipt['grid_ablation'] = poi_events.VARIANT
    if shared_fit is not None:
        receipt['source_fit'] = shared_fit['direction']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    try:
        for index, command in enumerate(commands, 1):
            print(shlex.join(command), flush=True)
            with (output / f'stage_{index:02d}.log').open('w') as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               env=env, check=True)
            receipt['completed_stages'] = index
        events = output / 'data/events'
        if shared_fit is None:
            outputs = dict(source_codes=str(output / 'data/source_codes.npz'),
                           tokenizer_checkpoint=str(output / 'training/tokenizer.pth'),
                           landing_checkpoint=str(output / 'training/landing.pth'),
                           learned_landing_checkpoint=str(output / 'training/landing_weights/learned_landing.pth'),
                           learned_context_checkpoint=str(output / 'training/context/learned_context.pth'))
        else:
            outputs = _shared_outputs(spec, events, shared_fit)
        fitted = dict(spec)
        if fresh_grid or no_stage1:
            fitted['source_events'] = str(events)
        if fresh_grid:
            outputs['grid_checkpoint'] = str(output / 'training/grid.pth')
        if no_stage1:
            fitted['grid_ablation'] = poi_events.VARIANT
            outputs['grid_ablation_contract'] = str(events / 'data_contract.json')
        # Rebind only training outputs. Keep this direction's target hashes
        # without opening the target reference or evaluation plan during fitting.
        fitted.update(outputs)
        fitted['expected_sha256'] = dict(spec['expected_sha256'])
        fitted['expected_sha256'].update({key: sha256_file(path) for key, path in outputs.items()})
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
    parser.add_argument('--output', help='Output root (results/no-stage1 with --no-stage1, results/shape otherwise)')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--lanes', type=int, default=1)
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument('--fresh-grid', action='store_true', help='Also refit Stage 1 and prepare new source events')
    grid.add_argument('--no-stage1', action='store_true',
                      help='Use fixed POI similarities and fit once per source city')
    grid.add_argument('--grid-ablation', choices=(poi_events.VARIANT,), help='Alias for --no-stage1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.lanes < 1:
        parser.error('--lanes must be positive')
    if args.fresh_grid and args.mode != 'train':
        parser.error('--fresh-grid requires --mode train')
    no_stage1 = args.no_stage1 or args.grid_ablation == poi_events.VARIANT
    if no_stage1 and (args.mode != 'train' or args.spec):
        parser.error('--no-stage1 requires --mode train and a release direction')
    output = Path(args.output or ('results/no-stage1' if no_stage1 else 'results/shape')).resolve()
    torch.set_num_threads(1)
    directions = DIRECTIONS if args.direction == 'all' else (args.direction,)
    spec_paths = [Path(args.spec)] if args.spec else [ROOT / 'configs' / f'{d}.json' for d in directions]
    if no_stage1 and not args.dry_run:
        for direction in directions:
            if (output / direction).exists():
                parser.error(f'Run already exists: {output / direction}. Choose a new --output.')
    fits = {}
    for spec_path in spec_paths:
        spec = read_spec(spec_path, require_fitted=args.mode in ('generate', 'reproduce'))
        direction = spec['direction']
        destination = output / direction
        source = spec['source_city']
        if args.dry_run:
            variant = 'fixed POI similarities' if no_stage1 else 'learned context'
            print(f'{direction} | {args.mode} | {variant} | five generation seeds')
            if args.mode == 'train':
                commands, _ = training_plan(spec, destination / 'fit', args.device, args.fresh_grid,
                                            no_stage1=no_stage1, reuse=source in fits)
                for command in commands:
                    print(shlex.join(command))
                if no_stage1:
                    if source in fits:
                        print(f"Reuse {fits[source]['direction']} after checking prepared source files")
                    fits.setdefault(source, spec)
            continue
        if args.mode == 'verify':
            from SHAPE.verify import verify
            verify(spec_path)
            continue
        check_inputs(spec, generation=args.mode in ('generate', 'train'), require_fitted=args.mode != 'train')
        destination.mkdir(parents=True, exist_ok=False)
        if args.mode == 'train':
            spec = train(spec, destination / 'fit', args.device, args.fresh_grid,
                         no_stage1=no_stage1, shared_fit=fits.get(source))
            if no_stage1:
                fits.setdefault(source, spec)
        predictions = generate(spec, destination / 'generation', args.device, args.lanes)
        if args.mode != 'generate':
            evaluate(spec, predictions, destination / 'evaluation')
    if no_stage1 and args.direction == 'all' and not args.dry_run:
        from SHAPE.evaluation.poi_summary import write_summary
        print(write_summary(output))


if __name__ == '__main__':
    main()
