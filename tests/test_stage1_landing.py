"""The Stage 1 block must survive context normalization and reach the actual sampler."""
import numpy as np
import pytest
import torch

from SHAPE.stage3.contracts import sha256_file
from SHAPE.stage3.landing_head import (
    LANDING_CHECKPOINT_SCHEMA, STAGE1_MODE, LandingHead, load_landing_runtime,
)
from SHAPE.stage3.sampler import group_autoregressive_landing


@pytest.fixture
def landing(tmp_path):
    # Equal attributes and distances, sparse IDs. CSV order differs from NPZ order.
    csv = tmp_path / 'PARIS_grid.csv'
    csv.write_text('grid_id,grid_lat_max,grid_lat_min,grid_lng_min,grid_lng_max,poi_prop_0\n'
                   '28,0,0,0,0,1\n4,0,0,0,0,1\n91,0,0,0,0,1\n')
    vectors = np.eye(3, 64, dtype=np.float32)
    data = dict(city='paris', grid_csv_sha256=sha256_file(csv), grid_checkpoint_sha256='a'*64,
                grid_ids=np.array([91, 28, 4]), embeddings=vectors)
    model = LandingHead(latent_dim=84)
    with torch.no_grad():
        for param in model.query.parameters():
            param.zero_()
        model.query[-1].bias[20] = 1.0
    checkpoint = tmp_path / 'landing.pth'
    torch.save(dict(schema=LANDING_CHECKPOINT_SCHEMA, landing_mode=STAGE1_MODE,
                    model_config=model.export_config(), model_state_dict=model.state_dict(),
                    source_city='nyc', source_grid_table=dict(grid_checkpoint_sha256='a'*64)),
               checkpoint)

    def load(**overrides):
        path = tmp_path / 'paris_latent.npz'
        np.savez_compressed(path, **{**data, **overrides})
        return load_landing_runtime(checkpoint, path, csv, 'cpu',
                                    normalization={'lower': [0.]*20, 'upper': [1.]*20})
    return load, vectors


def test_swapping_only_target_vectors_changes_next_grid_and_preserves_home(landing):
    load, vectors = landing

    def pick(embeddings):
        model, table, raw, centers, ids, binding, _ = load(embeddings=embeddings)
        np.testing.assert_array_equal(ids, [4, 28, 91])
        assert table.shape == (3, 84)
        assert binding['checkin_active_filter_used'] is False
        return group_autoregressive_landing(
            model, table.numpy(), raw, None, np.zeros((2, 64)), [0, 2], [4], 'cpu',
            target_grid_ids=ids, centers=centers, revisit_beta=0., selection_mode='argmax')

    np.testing.assert_array_equal(pick(vectors), [4, 91])
    np.testing.assert_array_equal(pick(vectors[[1, 0, 2]]), [4, 28])


@pytest.mark.parametrize('invalid,message', [
    (dict(city='nyc'), 'city mismatch'),
    (dict(grid_csv_sha256='b'*64), 'grid_csv_sha256 mismatch'),
    (dict(grid_checkpoint_sha256='c'*64), 'same Stage 1 checkpoint'),
    (dict(grid_ids=[91, 28, 28]), 'duplicate'),
    (dict(grid_ids=[91, 28, 5]), 'exactly'),
    (dict(grid_ids=[91., 28., 4.]), 'integer'),
    (dict(embeddings=np.ones((3, 20))), 'embeddings'),
    (dict(embeddings=np.zeros((3, 64))), 'nonzero'),
    (dict(embeddings=np.full((3, 64), np.nan)), 'finite'),
])
def test_bad_target_table_is_rejected(landing, invalid, message):
    load, _ = landing
    with pytest.raises((RuntimeError, ValueError), match=message):
        load(**invalid)
