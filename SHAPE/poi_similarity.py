"""Fixed POI-only alternative to the learned Stage 1 grid encoder."""
from pathlib import Path

import numpy as np
from scipy.special import entr

from SHAPE.gridspec import SparseLatentTable, StaticGrid, sha256_file
from SHAPE.stage1.alignment_metrics import poi_js_matrix

# Freeze the baseline independently of any learned encoder configuration.
DIM = 64
TEMPERATURE = 0.10
DATASET = Path(__file__).resolve().parents[1] / "dataset"
CITY_CSV_PATHS = {
    city: DATASET / f"{city.upper()}_grid_merged_features.csv"
    for city in ("ca", "nyc", "paris")
}


def poi_profiles(features):
    """Normalize the same 13 categories as the contrastive targets."""
    features = np.asarray(features)
    if features.ndim != 2:
        raise ValueError("Expected a matrix of grid features")
    p = np.asarray(features[:, :13], dtype=np.float64)
    if p.shape[1] != 13 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Expected 13 finite, nonnegative POI proportions")
    mass = p.sum(axis=1, keepdims=True)
    return np.divide(p, mass, out=np.zeros_like(p), where=mass > 1e-8)


def select_references(profiles):
    """Cover distinct nonempty profiles by deterministic farthest-first JSD."""
    # np.unique gives a fixed lexicographic tie break, independent of CSV order.
    pool = np.unique(profiles[profiles.any(axis=1)], axis=0)
    if len(pool) < DIM:
        raise ValueError(f"Need at least {DIM} distinct nonempty POI profiles")
    entropy = entr(pool).sum(axis=1)

    def jsd_to(q):
        # H((p+q)/2) - (H(p)+H(q))/2. Never construct an N x N matrix.
        return entr((pool + q) * 0.5).sum(axis=1) - 0.5 * (entropy + entr(q).sum())

    index = np.argmin(jsd_to(pool.mean(axis=0)))
    nearest = np.full(len(pool), np.inf)
    chosen = []
    for _ in range(DIM):
        chosen.append(index)
        np.minimum(nearest, jsd_to(pool[index]), out=nearest)
        nearest[index] = -np.inf
        index = np.argmax(nearest)
    return pool[chosen]


def encode_profiles(profiles, references):
    """Map nonempty profiles to L2-normalized exp(-JSD / temperature)."""
    if references.shape != (DIM, 13):
        raise ValueError(f"Expected {DIM} POI reference distributions")
    result = np.zeros((len(profiles), DIM), dtype=np.float32)
    valid = profiles.any(axis=1)
    # The second argument is chunked by poi_js_matrix. Empty cells stay zero.
    distances = poi_js_matrix(references, profiles[valid]).T
    similarity = np.exp(-distances / TEMPERATURE)
    result[valid] = similarity / np.linalg.norm(similarity, axis=1, keepdims=True)
    return result


def build_poi_table(source, output):
    """Share one reference bank across the three release maps and all directions."""
    profiles = {}
    hashes = {}
    for city, path in CITY_CSV_PATHS.items():
        grid = source if city == source.spec.city.lower() else StaticGrid.load(
            path, city=city, verify_release=True
        )
        profiles[city] = poi_profiles(grid.features)
        hashes[city] = sha256_file(grid.csv_path)
    references = select_references(np.concatenate(list(profiles.values())))
    p = profiles[source.spec.city.lower()]
    embeddings = encode_profiles(p, references)
    np.savez_compressed(output, grid_ids=source.grid_ids, embeddings=embeddings,
                        city=source.spec.city.lower(), references=references,
                        temperature=TEMPERATURE)
    return SparseLatentTable(source.grid_ids, embeddings), dict(
        static_grid_sha256=hashes, temperature=TEMPERATURE, reference_count=DIM,
        reference_selection="unique_nonempty_jsd_farthest_first_v1",
        empty_poi_grids=int((~p.any(axis=1)).sum()),
    )
