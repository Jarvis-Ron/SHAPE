"""Rebuild the four-direction POI baseline table from matched-user draws."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from SHAPE.evaluation.matched_users import FOUR, summarize
from SHAPE.pipeline import DIRECTIONS, ROOT
from SHAPE.poi_similarity import DIM, TEMPERATURE
from SHAPE.reproduce import MODEL_INPUTS, read_spec
from SHAPE.stage2.poi_events import VARIANT
from SHAPE.stage3.contracts import sha256_file


def _read_run(run, spec):
    result = json.loads((run / "evaluation/result.json").read_text())
    hashes = result["input_sha256"]
    contract = run / "fit/data/events/data_contract.json"
    data = json.loads(contract.read_text())
    info = data["grid_ablation"]
    if (result.get("grid_ablation") != VARIANT or result["direction"] != spec["direction"]
            or result["protocol"] != spec["protocol"] or result["generation_seeds"] != spec["seeds"]
            or result["training_seed"] != 42 or result["draws"] != 200
            or sha256_file(contract) != hashes["grid_ablation_contract"]
            or data["city"] != spec["source_city"] or data["grid_csv_sha256"] != hashes["source_grid"]
            or info["variant"] != VARIANT or info["reference_count"] != DIM
            or info["temperature"] != TEMPERATURE or info["spatial_surprisal"] != 1):
        raise ValueError(f"Unexpected model or evaluation protocol in {run}")
    for key, expected in spec["expected_sha256"].items():
        if key != "source_codes" and hashes[key] != expected:
            raise ValueError(f"Changed release input {key} in {run}")
    with np.load(run / "evaluation/metric_draws.npz", allow_pickle=False) as archive:
        metrics = summarize({key: archive[key] for key in FOUR}, spec["seeds"])
    if metrics != result["metrics"]:
        raise ValueError(f"Draws disagree with reported scores in {run}")
    return metrics, tuple(hashes[k] for k in ("source_codes", *MODEL_INPUTS))


def write_summary(output):
    """Validate the experiment before writing either the summary or seed-level scores."""
    root = Path(output)
    header = [f"{name} {'↑' if key == 'M2_od_cpc' else '↓'}" for key, name in FOUR.items()]
    lines = ["| Direction | " + " | ".join(header) + " |", "|---|---:|---:|---:|---:|"]
    rows, fits = [], {}
    for direction in DIRECTIONS:
        spec = read_spec(ROOT / "configs" / f"{direction}.json", require_fitted=False)
        metrics, fit = _read_run(root / direction, spec)
        if fits.setdefault(spec["source_city"], fit) != fit:
            raise ValueError(f"Different source fits for {direction}")
        cells = [f"{metrics[k]['mean']:.4f} ± {metrics[k]['seed_std']:.4f}" for k in FOUR]
        lines.append(f"| {direction} | " + " | ".join(cells) + " |")
        for seed in spec["seeds"]:
            rows.append([direction, seed, *(metrics[k]["per_seed"][str(seed)] for k in FOUR)])
    lines += ["", "Mean ± sample SD across generation seeds 42–46, with 200 matched-user draws per seed."]
    table = "\n".join(lines) + "\n"
    (root / "summary.md").write_text(table, encoding="utf-8")
    with (root / "per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["direction", "seed", *FOUR.values()])
        writer.writerows(rows)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/no-stage1"))
    print(write_summary(parser.parse_args().output))
