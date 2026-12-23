"""Check the POI baseline against the actual alignment targets and Stage 2 I/O."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from SHAPE import pipeline
from SHAPE.evaluation.matched_users import FOUR, summarize
from SHAPE.evaluation.poi_summary import write_summary
from SHAPE.gridspec import StaticGrid, SparseLatentTable, sha256_file
from SHAPE.reproduce import read_spec, check_inputs
from SHAPE.stage1.contrastive_trainer import poi_profile_target_distribution
from SHAPE.poi_similarity import poi_profiles, select_references, encode_profiles
from SHAPE.stage2 import poi_events
from SHAPE.stage2.config import MODULE2_CONFIG
from SHAPE.stage2.data import EventDrivenDataset, collate_event_seqs
from SHAPE.stage2.sparse_event_data import save_sparse_event_dataset
from SHAPE.stage2.tokenizer import build_tokenizer
from SHAPE.stage3 import landing_head


def test_poi_geometry_matches_training_and_ignores_density_and_transit():
    rng = np.random.default_rng(9)
    x = rng.random((100, 20))
    x[1, :13] = 2 * x[0, :13]
    x[2, :13] = 0
    p = poi_profiles(x)
    refs = select_references(p)
    np.testing.assert_array_equal(refs, select_references(p[::-1]))
    assert np.unique(refs, axis=0).shape == (64, 13)
    h = encode_profiles(p, refs)
    assert h.dtype == np.float32
    np.testing.assert_array_equal(h[0], h[1])
    assert not h[2].any()
    valid = p.any(axis=1)
    expected = poi_profile_target_distribution(torch.from_numpy(p[valid]), torch.from_numpy(refs))
    np.testing.assert_allclose(h[valid], torch.nn.functional.normalize(expected).numpy(),
                               rtol=2e-5, atol=1e-7)
    with pytest.raises(ValueError, match="distinct"):
        select_references(p[:10])


def test_source_events_preserve_splits_and_replace_both_uses_of_h(tmp_path, monkeypatch):
    grid_csv = pipeline.ROOT / "dataset/NYC_grid_merged_features.csv"
    grid = StaticGrid.load(grid_csv, city="nyc")
    # Use a small reference pool here. Real source grid IDs include gaps.
    monkeypatch.setattr("SHAPE.poi_similarity.CITY_CSV_PATHS", {"nyc": str(grid_csv)})
    missing_id = np.flatnonzero(np.diff(grid.grid_ids) > 1)[0]
    ids = [grid.grid_ids[100], grid.grid_ids[missing_id] + 1, grid.grid_ids[15]]
    seq = np.random.default_rng(2).random((3, 136), dtype=np.float32)
    seq[:, 123], seq[:, 135] = ids, [0, 1, 0]
    seq[1, 19:83] = 0
    src = tmp_path / "prepared-source"
    save_sparse_event_dataset({"u": seq}, [dict(user_id="u", length=3)],
        {"train": {"u"}, "val": set(), "test": set()}, src,
        dict(city="nyc", grid_csv_sha256=sha256_file(grid_csv)))
    dest = tmp_path / "poi-jsd"
    info = poi_events.prepare("nyc", grid_csv, src, dest)
    assert info["users"] == 1 and info["events"] == 3
    for name in poi_events.SIDECARS:
        assert (src/name).read_bytes() == (dest/name).read_bytes()
    dataset = EventDrivenDataset(dest/"event_driven_data.npz", dest/"user_meta.json",
                                 dest/"train_user_ids.npy")
    poi = collate_event_seqs([dataset[0]])
    original = seq.copy()
    original[:, 125] = 1
    table = SparseLatentTable.load(tmp_path/"poi-jsd/poi_grid.npz", static_grid=grid)
    h, present = table.lookup(ids)
    assert present.tolist() == [True, False, True] and not h[1].any()
    assert not np.array_equal(h, seq[:, 19:83])
    original[:, 19:83] = h
    np.testing.assert_array_equal(poi["x"][0].numpy(), original)
    np.testing.assert_array_equal(poi["target_H"][0].numpy(), h)
    model = build_tokenizer(dict(MODULE2_CONFIG, d_model=8, nhead=2, dim_feedforward=16,
                                 num_encoder_layers=1, num_decoder_layers=1, dropout=0.0))
    _, paths = model.surprisal_encoder(poi["x"])
    torch.testing.assert_close(paths["spatial"], model.surprisal_encoder.spatial_proj(poi["target_H"]))
    assert model.compute_loss(poi["x"], poi["target_H"]).item() == 0
    assert model.compute_loss(poi["x"], torch.from_numpy(seq[None, :, 19:83])).item() > 0
    h_hat, *_ = model(poi["x"], attention_mask=poi["attention_mask"])
    loss = model.compute_loss(poi["x"], h_hat)
    loss.backward()
    assert torch.isfinite(model.surprisal_encoder.spatial_proj.weight.grad).all()
    with pytest.raises(FileExistsError):
        poi_events.prepare("nyc", grid_csv, src, dest)


@pytest.mark.parametrize("direction", pipeline.DIRECTIONS)
def test_source_only_plan_and_ca_vocabulary(direction, tmp_path):
    spec = read_spec(pipeline.ROOT / "configs" / f"{direction}.json", require_fitted=False)
    commands, paths = pipeline.training_plan(spec, tmp_path, no_stage1=True)
    stages = {cmd[4]: cmd for cmd in commands}
    assert list(stages)[0] == "prepare-poi-events"
    assert "train-grid" not in stages and "extract-grid" not in stages
    assert spec["source_events"] in commands[0]
    assert all(spec[k] not in cmd for cmd in commands
               for k in ("target_reference", "evaluation_metadata", "user_selection", "home_quota"))
    for name in ("train-tokenizer", "encode-source"):
        cmd = stages[name]
        assert cmd[cmd.index("--data-dir") + 1] == paths[spec["source_city"]]["out_dir"]
    landing = stages["train-landing"]
    assert "l2_attributes" in landing and "--grid-latents" not in landing
    if spec["source_city"] == "ca":
        active = stages["prepare-events"]
        assert "--active-only" in active and "--city" in active and "ca" in active
        csv_path = active[active.index("--active-output") + 1]
        assert csv_path == str(tmp_path / "data/CA_active_grids.csv")
        assert landing[landing.index("--ca-active-grids") + 1] == csv_path
    else:
        assert "prepare-events" not in stages and "--ca-active-grids" not in landing


def test_cli_plan_is_source_shared_and_dry(tmp_path, capsys):
    args = ["--mode", "train", "--no-stage1", "--direction", "all", "--output", str(tmp_path)]
    pipeline.main([*args, "--dry-run"])
    plan = capsys.readouterr().out
    assert plan.count(" SHAPE prepare-poi-events ") == 4
    assert plan.count(" SHAPE train-tokenizer ") == plan.count(" SHAPE train-context ") == 2
    assert not list(tmp_path.iterdir())
    for invalid in (["--fresh-grid"], ["--mode", "generate"], ["--spec", "fit/transfer.json"]):
        with pytest.raises(SystemExit):
            pipeline.main(["--mode", "train", "--no-stage1", *invalid, "--dry-run"])
    (tmp_path / "ca_to_paris").mkdir()
    with pytest.raises(SystemExit):
        pipeline.main(args)
    assert not (tmp_path / "nyc_to_ca").exists()


def test_ca_active_file_is_only_used_to_fit_the_source_head(tmp_path, monkeypatch):
    from SHAPE.stage2 import prepare_city_event_data as events

    # One real emitted grid with one synthetic source observation.
    csv_path = pipeline.ROOT / "dataset/CA_grid_merged_features.csv"
    grid = StaticGrid.load(csv_path, city="ca")
    active_id = int(grid.grid_ids[0])
    monkeypatch.setattr(events, "_load_city_records", lambda *args: [])
    monkeypatch.setattr(events, "map_records_to_grid", lambda *args: (
        [{"_grid_id": active_id, "_missing_static": False}], {}
    ))
    active = tmp_path / "fit/data/CA_active_grids.csv"
    manifest = events.main(["--city", "ca", "--active-only", "--active-output", str(active)])
    assert manifest["active_set"]["active_grid_count"] == 1
    assert active.with_suffix(".manifest.json").is_file()
    norm = dict(lower=np.zeros(20), upper=np.ones(20))
    source = landing_head._representation_table("l2_attributes", None, csv_path, norm,
                                                ca_active_grids=active)
    assert source[0].shape == (manifest["active_set"]["anchor_plus_ring_count"], 20)
    target = landing_head._representation_table("l2_attributes", None, csv_path, norm,
                                                vocabulary_policy="all_emitted", ca_active_grids=active)
    assert target[0].shape == (len(grid), 20)
    assert not target[-1]["checkin_active_filter_used"]


def fake_training(cmd, **kwargs):
    """Stand in for expensive stages, with real files for binding checks."""
    stage = cmd[4]
    if stage == "prepare-poi-events":
        path = Path(cmd[cmd.index("--output-dir") + 1])
        path.mkdir()
        city = cmd[cmd.index("--city") + 1]
        for name in ("event_driven_data.npz", "poi_grid.npz", *poi_events.SIDECARS):
            (path / name).write_text(city + name)
        data = dict(city=city, grid_csv_sha256=sha256_file(cmd[cmd.index("--grid-csv") + 1]),
                    grid_ablation=dict(variant="poi-jsd", reference_count=64, temperature=0.1,
                                       spatial_surprisal=1.), original=cmd[cmd.index("--source-events") + 1])
        (path / "data_contract.json").write_text(json.dumps(data))
        return
    if stage == "prepare-events":
        return
    if stage == "train-tokenizer":
        path = Path(cmd[cmd.index("--save-dir") + 1]) / "tokenizer.pth"
    else:
        path = Path(cmd[cmd.index("--output") + 1])
        if stage in ("train-landing-weights", "train-context"):
            path /= "learned_landing.pth" if stage == "train-landing-weights" else "learned_context.pth"
    path.parent.mkdir(exist_ok=True)
    path.write_text(str(path))


def test_fit_sharing_requires_matching_source_files_and_keeps_target_bindings(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.subprocess, "run", fake_training)
    specs = [read_spec(pipeline.ROOT / "configs" / f"ca_to_{target}.json", require_fitted=False)
             for target in ("nyc", "paris")]
    for spec in specs:
        spec["target_reference"] = str(tmp_path / "unreadable")
    first = pipeline.train(specs[0], tmp_path / "one", "cpu", no_stage1=True)
    second = pipeline.train(specs[1], tmp_path / "two", "cpu", no_stage1=True, shared_fit=first)
    assert read_spec(tmp_path / "two/transfer.json") == second
    assert "grid_checkpoint" not in first and "grid_checkpoint" not in second
    for key in ("source_codes", *pipeline.MODEL_INPUTS):
        assert first[key] == second[key]
    for key in ("home_quota", "target_grid", "evaluation_metadata", "user_selection", "target_reference"):
        assert second["expected_sha256"][key] == specs[1]["expected_sha256"][key]
    assert first["grid_ablation_contract"] != second["grid_ablation_contract"]
    check_inputs(second, generation=True)
    with pytest.raises(ValueError, match="Inconsistent"):
        check_inputs(dict(second, grid_ablation="prepared"), generation=True)
    (Path(first["source_events"]) / "val_user_ids.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="val_user_ids"):
        pipeline.train(specs[1], tmp_path / "bad", "cpu", no_stage1=True, shared_fit=first)
    assert not (tmp_path / "bad/transfer.json").exists()


def test_four_direction_summary_and_seed_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.subprocess, "run", fake_training)
    monkeypatch.setattr(pipeline, "generate", lambda spec, *args: check_inputs(spec, generation=True))

    def evaluate(spec, bindings, output):
        output.mkdir()
        draws = {k: np.repeat(np.arange(5)[:, None] / 4, 200, axis=1) for k in FOUR}
        np.savez(output / "metric_draws.npz", **draws)
        payload = dict(direction=spec["direction"], grid_ablation=spec["grid_ablation"],
                       protocol=spec["protocol"], generation_seeds=spec["seeds"], draws=200,
                       training_seed=42, input_sha256=check_inputs(spec), metrics=summarize(draws, spec["seeds"]))
        (output / "result.json").write_text(json.dumps(payload))

    monkeypatch.setattr(pipeline, "evaluate", evaluate)
    pipeline.main(["--mode", "train", "--direction", "all", "--no-stage1", "--output", str(tmp_path)])
    assert (tmp_path / "summary.md").read_text().count("0.5000 ± 0.3953") == 16
    with (tmp_path / "per_seed.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20 and rows[-1]["seed"] == "46" and rows[-1]["OD CPC"] == "1.0"
    path = tmp_path / "ca_to_paris/evaluation/result.json"
    data = json.loads(path.read_text())
    data["input_sha256"]["tokenizer_checkpoint"] = "unrelated"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Different source fits"):
        write_summary(tmp_path)
