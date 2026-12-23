"""Replace the spatial channel without resampling the released source cohort."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from SHAPE.gridspec import StaticGrid, sha256_file
from SHAPE.poi_similarity import DIM, build_poi_table
from SHAPE.stage2.sparse_event_data import (
    EVENT_DIM, EVENT_SCHEMA, GRID_EMBEDDING_SLICE, MISSING_LATENT_COLUMN,
)
from SHAPE.stage3.contracts import write_json

VARIANT = "poi-jsd"
SIDECARS = ("user_meta.json", "grid_ids_int64.npz", "train_user_ids.npy",
            "val_user_ids.npy", "test_user_ids.npy")


def replace_grid(sequence, ids, table):
    """H is both the encoder input and the reconstruction target in Stage 2."""
    if sequence.shape != (len(ids), EVENT_DIM) or ids.dtype != np.int64 or ids.ndim != 1:
        raise ValueError("Mismatched event array or int64 grid IDs")
    values, found = table.lookup(ids)
    if not np.array_equal(~found, sequence[:, MISSING_LATENT_COLUMN]):
        raise ValueError("Grid coverage differs from the prepared source events")
    sequence[:, GRID_EMBEDDING_SLICE] = values
    # Even with use_surprisal=False, compute_loss uses the *old* grid clusters
    # via (1-rho_spa)^gamma. Remove their contribution to the loss.
    sequence[:, 125] = 1.0


def prepare(city, grid_csv, source_events, output_dir):
    src, dest = Path(source_events), Path(output_dir)
    contract = json.loads((src / "data_contract.json").read_text())
    if (contract.get("schema") != EVENT_SCHEMA or contract.get("city") != city
            or contract.get("grid_csv_sha256") != sha256_file(grid_csv)
            or "grid_ablation" in contract):
        raise ValueError("Expected original prepared events for the requested source grid")
    grid = StaticGrid.load(grid_csv, city=city, verify_release=True)
    dest.mkdir(parents=True, exist_ok=False)
    info = dict(variant=VARIANT, spatial_surprisal=1.0,
                original_event_sha256=sha256_file(src / "event_driven_data.npz"),
                sidecar_sha256={name: sha256_file(src / name) for name in SIDECARS})
    latent_file = dest / "poi_grid.npz"
    table, details = build_poi_table(grid, latent_file)
    info.update(details)
    if table.embeddings.shape != (len(grid), DIM) or not np.isfinite(table.embeddings).all():
        raise ValueError("Grid embeddings must be finite 64-D vectors")
    contract.update(latent_path=str(latent_file.resolve()),
                    latent_sha256=sha256_file(latent_file), latent_rows=len(grid))

    # Preserve the exact released sequence indices, user splits and int64 IDs.
    # Regenerating from raw check-ins would lose the CA cohort filter.
    sequences = {}
    with np.load(src / "event_driven_data.npz", allow_pickle=False) as events, \
            np.load(src / "grid_ids_int64.npz", allow_pickle=False) as ids:
        if set(events.files) != set(ids.files):
            raise ValueError("Event and grid ID archives disagree")
        for key in events.files:
            sequence = events[key]
            replace_grid(sequence, ids[key], table)
            sequences[key] = sequence
    np.savez_compressed(dest / "event_driven_data.npz", **sequences)
    for name in SIDECARS:
        shutil.copyfile(src / name, dest / name)
    info.update(users=len(sequences), events=sum(len(seq) for seq in sequences.values()),
                event_sha256=sha256_file(dest / "event_driven_data.npz"))
    contract["grid_ablation"] = info
    write_json(dest / "data_contract.json", contract)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=("ca", "nyc"), required=True)
    parser.add_argument("--grid-csv", required=True)
    parser.add_argument("--source-events", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(**vars(args)), indent=2))
