# Running SHAPE

Install from the repository root with `python -m pip install -e '.[test]'`.
The checked-in configurations resolve paths relative to their own location.
Keep `dataset/` alongside `SHAPE/` when cloning this release.
Start with `--mode train`; the checked-in configurations bind data inputs.

`python run_full_pipeline.py --help` describes four modes:

- `verify`: check data bindings and the evaluation populations; when given a
  trained model specification, also check its model bindings.
- `generate`: use `--spec PATH_TO_FIT/transfer.json` to generate five seeds with
  a trained model, with no target reference or evaluation-plan reads.
- `reproduce`: use the same `--spec` to generate, then evaluate using equal
  complete-user counts.
- `train`: reuse prepared Stage 1 events, retrain Stage 2 and all three Stage 3
  components, then generate and evaluate. Add `--fresh-grid` to refit Stage 1
  or `--no-stage1` to use fixed POI similarities.

Select one of `nyc_to_ca`, `nyc_to_paris`, `ca_to_nyc`, `ca_to_paris`, or `all`.
`--dry-run` shows the command plan without creating a run. `--lanes` controls
generation concurrency on the chosen device; it does not change model settings.
Training runs synchronously and stops on the first failed command.

Stage 3 loads the configuration's `home_quota` file from `dataset/home_quotas/`:
the GHS-POP R2023A 2010 residential population quotas for that direction. The
runner checks its SHA256, source metadata and target grid alignment, and records
the file path, hash and provenance in `generation/runtime.json` and
`generation/manifest.json`. Missing quotas or target-trajectory inputs are
rejected; generation cannot reconstruct quotas from target check-ins.

Older saved `fit/transfer.json` files may bind the previous quota metadata hash.
To reuse existing model weights, update only their `home_quota` path and
`expected_sha256.home_quota` to the corresponding checked-in configuration.
The quota grid IDs and numeric weights are unchanged by this provenance
correction; learned model bindings do not depend on quota-file metadata.

For example, train once, then use the resulting specification for separate
generation and evaluation:

```bash
python run_full_pipeline.py --mode train --direction nyc_to_paris \
  --output results/refit --device cuda:0
python -m SHAPE run generate --spec results/refit/nyc_to_paris/fit/transfer.json \
  --output results/paris-generation --device cuda:0
python -m SHAPE run evaluate --spec results/refit/nyc_to_paris/fit/transfer.json \
  --predictions results/paris-generation/predictions.npz \
  --output results/paris-evaluation
```

The individual stage commands are listed by `python -m SHAPE --help`.
`train-landing-weights` fits the source landing coefficients; `train-context`
fits the additional Home context, initial memory-count and quantile parameters.
Both are fitted and bound automatically in `fit/transfer.json`. The public
runner has no fallback to the older fixed-coefficient model.

Retraining may produce different parameters across platforms. Checkpoints are
selected on source validation data, never on target test metrics. The released
user-selection plans are valid only for the released source/target cohorts;
evaluation rejects altered populations rather than silently misaligning users.

## Fixed POI similarities without Stage 1

```bash
python run_full_pipeline.py --mode train --no-stage1 --direction all --device cuda:0
```

Use `--device cpu` for CPU execution. Add `--dry-run` to inspect the stages.
The default output is `results/no-stage1`. Choose a fresh `--output` for another
experiment. You can run one direction by name. A single direction writes its
own evaluation files and trains its own model.

### What changes

1. `SHAPE/poi_similarity.py` pools distinct, nonempty POI profiles from the
   CA, NYC and Paris static grids. The first reference is closest to the pool
   mean. Each subsequent reference maximizes its minimum Jensen–Shannon
   divergence (JSD) to the selected set. Lexicographic order breaks ties.
   Each of the 64 coordinates is `exp(-JSD(profile, reference) / 0.10)`
   using natural logarithms. Nonempty vectors are L2 normalized. Empty and
   missing cells get zero vectors, with the original missing-cell flag retained.
2. `SHAPE/stage2/poi_events.py` copies the released source cohort, preserving
   event order, raw int64 grid IDs and user splits. It overwrites columns
   `19:83` before training and sets column `125` to 1 to remove the contribution
   of the old grid clusters to the reconstruction loss. No learned grid
   checkpoint or grid extraction step is needed. The reference bank and
   input hashes are in `fit/data/events/poi_grid.npz` and `data_contract.json`.
3. The tokenizer and Stage 3 components train on the source city with seed 42.
   The landing head maps the reconstructed vector to a 20-D query. Candidates
   retain 13 POI proportions, density and six transit attributes. For CA as
   source, the run builds `fit/data/CA_active_grids.csv` from CA source records
   for landing-head training. As a target, CA uses all emitted cells. Generation
   uses static target maps and public population quotas. Only evaluation reads
   target check-ins.

### How to read the outputs

With `--direction all`, NYC → Paris reuses the NYC → CA fit and CA → Paris
reuses the CA → NYC fit. Both CA archives are transformed separately because
their original grid vectors differ. Reuse requires matching source maps, POI
tables, transformed events, user metadata, splits and grid IDs. A mismatch
stops the run. Each direction has its own `fit/transfer.json`, home quota and
evaluation plan. Keep both source fits when reusing these specifications.

For each of seeds 42–46, the evaluator averages 200 matched-user draws.
`per_seed.csv` contains 20 rows. `summary.md` reports the mean and sample
standard deviation across the five generation seeds for each metric. This
measures generation variability with a fixed source fit. Retraining on
different hardware can change the scores.

To check the four completed evaluations and rebuild just these two tables, run

```bash
python -m SHAPE.evaluation.poi_summary --output results/no-stage1
```
