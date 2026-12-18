"""Reproduce the cc4faf5 learned-context result using its external c8ee046 assets.

Example (the artifact checkout is read-only):
    python -m SHAPE archive --artifact-root /path/to/SHAPE-c8ee046 \
        --direction nyc_to_paris --mode reproduce --device cuda:0 --output results/archive

No files in the current dataset or documentation are replaced. The original
configuration, five fitted weights and evaluation inputs remain hash-bound.
"""
import argparse
from pathlib import Path

import torch

from SHAPE.stage3.contracts import sha256_file

MODEL_COMMIT = 'cc4faf5346ec30138b727f9dca925beb5f3e2849'
ARTIFACT_COMMIT = 'c8ee046b35a458f3f02eb403a805a5305f2f9a5f'
CONFIG_SHA256 = {
    'nyc_to_paris': 'd0573cb8b55f87cadc4c4247f41b3611e578bc5cf09d0572402dd11497668f66',
    'nyc_to_ca': '964dc894e56543b3e77cbd9b2b779bd197144f7a0709420cf87db3cce2a29f71',
    'ca_to_nyc': 'ec7b8d094d1194fac53d45e559c9630e4561ea37d05c6cc1859328095955d69e',
    'ca_to_paris': '9006ccf495a157ab27dbfe03770c13843a95e4e17aca78397bb2c2347fd3dc7c',
}


def read_archive_spec(root, direction):
    from SHAPE.reproduce import read_spec
    path = Path(root).resolve() / 'configs' / f'{direction}.json'
    if direction not in CONFIG_SHA256 or sha256_file(path) != CONFIG_SHA256[direction]:
        raise ValueError('Expected the unchanged configuration from artifact commit ' + ARTIFACT_COMMIT)
    spec = read_spec(path)
    spec['_archive_config'] = str(path)
    return spec


def validate_archive_spec(spec):
    path = Path(spec['_archive_config'])
    expected = read_archive_spec(path.parent.parent, spec['direction'])
    if spec != expected:
        raise ValueError('Archived result configuration was modified')
    return {'model_commit': MODEL_COMMIT, 'artifact_commit': ARTIFACT_COMMIT,
            'configuration_sha256': CONFIG_SHA256[spec['direction']]}


def main(argv=None):
    from SHAPE.reproduce import check_inputs, generate, evaluate
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-root', required=True,
                        help='Existing checkout/extraction of c8ee046, including its checkpoints')
    parser.add_argument('--direction', choices=CONFIG_SHA256, default='nyc_to_paris')
    parser.add_argument('--mode', choices=('verify', 'generate', 'evaluate', 'reproduce'), default='verify')
    parser.add_argument('--output', default='results/archived_shape')
    parser.add_argument('--predictions', help='Saved predictions.npz for evaluate mode')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--lanes', type=int, default=1)
    args = parser.parse_args(argv)
    if args.lanes < 1:
        parser.error('--lanes must be positive')
    if args.mode == 'evaluate' and not args.predictions:
        parser.error('evaluate requires --predictions')
    torch.set_num_threads(1)
    spec = read_archive_spec(args.artifact_root, args.direction)
    check_inputs(spec, generation=args.mode == 'generate')
    if args.mode == 'verify':
        print(f'{args.direction}: verified {ARTIFACT_COMMIT} assets for model {MODEL_COMMIT}')
        return
    output = Path(args.output)
    prediction = args.predictions
    if args.mode in ('generate', 'reproduce'):
        prediction = generate(spec, output / 'generation', args.device, args.lanes, archived=True)
    if args.mode in ('evaluate', 'reproduce'):
        return evaluate(spec, prediction, output / 'evaluation')


if __name__ == '__main__':
    main()
