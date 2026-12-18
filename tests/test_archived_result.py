"""The historical result is opt-in, hash-bound and numerically unmodified."""
import json
from pathlib import Path

import numpy as np
import pytest

from SHAPE import archived
from SHAPE.reproduce import MODEL_INPUTS, generate, read_spec
from SHAPE.stage3.contracts import sha256_file
from SHAPE.stage3.home_quota import (
    GHS_POP_PROVENANCE, HOME_QUOTA_SCHEMA, quota_probability,
)

ROOT = Path(__file__).resolve().parents[1]


def legacy_quota():
    return dict(schema='target_train_home_quota_v1', grid_ids=[2, 4],
                home_counts=[1, 3], provenance={'target_test_used': False})


def test_legacy_quota_is_opt_in_and_keeps_exact_normalization():
    old = legacy_quota()
    current = dict(old, schema=HOME_QUOTA_SCHEMA,
                   provenance=dict(GHS_POP_PROVENANCE, target_city='paris', quota_total=4))
    with pytest.raises(ValueError, match='GHS-POP'):
        quota_probability(old, [2, 4])
    np.testing.assert_array_equal(quota_probability(old, [2, 4], archived=True),
                                  quota_probability(current, [2, 4], target_city='paris'))
    assert old == legacy_quota()


@pytest.mark.parametrize('change', [dict(grid_ids=[4, 2]), dict(grid_ids=[2.1, 4.1]),
    dict(home_counts=[0, 0]), dict(home_counts=[1, -1]), dict(home_counts=[1, float('nan')]),
    dict(home_counts=[1.5, 2.5]), dict(individual_trajectories=[])])
def test_archive_quota_rejects_invalid_or_person_level_inputs(change):
    with pytest.raises(ValueError):
        quota_probability(dict(legacy_quota(), **change), [2, 4], archived=True)


def archive_fixture(tmp_path, monkeypatch):
    spec = read_spec(ROOT / 'configs/nyc_to_paris.json', require_fitted=False)
    for key in MODEL_INPUTS:
        path = tmp_path / (key + '.pth')
        path.write_bytes(key.encode())
        spec[key] = str(path)
        spec['expected_sha256'][key] = sha256_file(path)
    quota = tmp_path / 'quota.json'
    quota.write_text(json.dumps(legacy_quota()))
    spec['home_quota'] = str(quota)
    spec['expected_sha256']['home_quota'] = sha256_file(quota)
    folder = tmp_path / 'configs'
    folder.mkdir()
    path = folder / 'nyc_to_paris.json'
    path.write_text(json.dumps(spec))
    monkeypatch.setitem(archived.CONFIG_SHA256, 'nyc_to_paris', sha256_file(path))
    return archived.read_archive_spec(tmp_path, 'nyc_to_paris')


def test_archive_configuration_cannot_be_changed_after_loading(tmp_path, monkeypatch):
    spec = archive_fixture(tmp_path, monkeypatch)
    assert archived.validate_archive_spec(spec)['model_commit'] == archived.MODEL_COMMIT
    spec['seeds'] = [42]
    with pytest.raises(ValueError, match='configuration was modified'):
        generate(spec, tmp_path / 'out', 'cpu', archived=True)
    assert not (tmp_path / 'out').exists()


def test_archive_checksum_changes_fail_before_any_generation(tmp_path, monkeypatch):
    spec = archive_fixture(tmp_path, monkeypatch)
    Path(spec['home_quota']).write_text(json.dumps(dict(legacy_quota(), home_counts=[3, 1])))
    with pytest.raises(ValueError, match='checksum mismatch: home_quota'):
        generate(spec, tmp_path / 'out', 'cpu', archived=True)
    assert not (tmp_path / 'out').exists()
    Path(spec['_archive_config']).write_text('{}')
    with pytest.raises(ValueError, match='unchanged configuration'):
        archived.read_archive_spec(tmp_path, 'nyc_to_paris')


def test_current_training_configs_are_not_misidentified_as_archived():
    with pytest.raises(ValueError, match='unchanged configuration'):
        archived.read_archive_spec(ROOT, 'nyc_to_paris')
