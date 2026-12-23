"""Public release bindings, source-only training, and population matching."""
from pathlib import Path
import json

import numpy as np
import pytest

from SHAPE.pipeline import DIRECTIONS, ROOT, main as pipeline_main, train, training_plan
from SHAPE.reproduce import (MODEL_INPUTS, STAGE1_INPUTS, STAGE1_MECHANISM,
                             check_inputs, generate, read_spec)
from SHAPE.evaluation.matched_users import summarize, validate_plans, user_hash, take_users
from SHAPE.stage3.home_quota import GHS_POP_PROVENANCE, HOME_QUOTA_SCHEMA, load_home_quota, quota_probability
from SHAPE.stage3.contracts import sha256_file
from SHAPE.verify import verify


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_bundled_data_and_population_bindings(direction):
    report = verify(ROOT / 'configs' / f'{direction}.json')
    assert report['scope'] == 'data'
    assert 'learned_landing_parameters' not in report
    assert report['users_per_side'] == (1070 if direction.startswith('nyc') else 1032)
    assert report['home_quota_schema'] == HOME_QUOTA_SCHEMA
    assert report['home_quota_provenance']['target_checkins_used'] is False


def bind_model_files(spec, tmp_path):
    """Hash-only fixtures for input validation; model I/O has separate tests."""
    for key in MODEL_INPUTS:
        path = tmp_path / f'{key}.pth'
        path.write_bytes(key.encode())
        spec[key] = str(path)
        spec['expected_sha256'][key] = sha256_file(path)
    return spec


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_generation_checks_do_not_read_target_reference_or_evaluation_plans(direction, tmp_path):
    spec = read_spec(ROOT / 'configs' / f'{direction}.json', require_fitted=False)
    bind_model_files(spec, tmp_path)
    for k in ('target_reference', 'user_selection', 'evaluation_metadata'):
        spec[k] = str(tmp_path / 'must-not-be-read')
    check_inputs(spec, generation=True)


@pytest.mark.parametrize('missing', MODEL_INPUTS)
def test_missing_fitted_weights_never_silently_select_older_model(missing, tmp_path):
    spec = read_spec(ROOT / 'configs/nyc_to_paris.json', require_fitted=False)
    bind_model_files(spec, tmp_path)
    spec.pop(missing)
    with pytest.raises(ValueError, match='Latest SHAPE requires'):
        check_inputs(spec, generation=True)


def test_data_only_spec_rejects_generation_before_creating_output(tmp_path):
    path = ROOT / 'configs/nyc_to_paris.json'
    with pytest.raises(ValueError, match='Train first'):
        read_spec(path)
    spec = read_spec(path, require_fitted=False)
    output = tmp_path / 'generation'
    with pytest.raises(ValueError, match='Train first'):
        generate(spec, output, 'cpu')
    assert not output.exists()


@pytest.mark.parametrize('with_grid,reuse', [(False, False), (True, False), (True, True)])
def test_training_binds_new_model_files_for_generation(tmp_path, monkeypatch, with_grid, reuse):
    spec = read_spec(ROOT / 'configs/nyc_to_paris.json', require_fitted=False)
    checkpoint = tmp_path / 'grid.pth' if with_grid else None
    if with_grid:
        checkpoint.write_bytes(b'encoder')
    tokenizer = tmp_path / 'tokenizer.pth' if reuse else None
    if reuse:
        tokenizer.write_bytes(b'fixed source tokenizer')
        codes = tmp_path / 'fixed.npz'
        np.savez(codes, source_city='nyc', tokenizer_sha256=sha256_file(tokenizer),
                 tokenizer_training_contract=spec['tokenizer_training_contract'])
        spec['source_codes'] = str(codes)
        spec['expected_sha256']['source_codes'] = sha256_file(codes)
        with pytest.raises(RuntimeError, match='tokenizer_sha256 mismatch'):
            train(spec, tmp_path / 'wrong', 'cpu', grid_checkpoint=checkpoint, reuse_tokenizer=checkpoint)

    def fake_fit(command, **kwargs):
        stage = command[4]
        if stage == 'extract-grid':
            directory = Path(command[command.index('--output-dir') + 1])
            directory.mkdir()
            for city in ('nyc', 'paris'):
                (directory / f'{city}_latent.npz').write_bytes(city.encode())
            return
        if stage == 'prepare-events':
            return
        if stage == 'train-tokenizer':
            path = Path(command[command.index('--save-dir') + 1]) / 'tokenizer.pth'
        else:
            path = Path(command[command.index('--output') + 1])
            if stage == 'train-landing-weights':
                path /= 'learned_landing.pth'
            elif stage == 'train-context':
                path /= 'learned_context.pth'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(stage.encode())

    monkeypatch.setattr('SHAPE.pipeline.subprocess.run', fake_fit)
    fitted = train(spec, tmp_path / 'fit', 'cpu', grid_checkpoint=checkpoint, reuse_tokenizer=tokenizer)
    reloaded = read_spec(tmp_path / 'fit/transfer.json')
    bindings = check_inputs(reloaded, generation=True)
    assert set(MODEL_INPUTS) <= set(bindings)
    assert reloaded == fitted
    if reuse:
        assert bindings['source_codes'] == spec['expected_sha256']['source_codes']
        assert reloaded['tokenizer_checkpoint'] == str(tokenizer)
        commands = json.loads((tmp_path / 'fit/training_manifest.json').read_text())['commands']
        assert [c[4] for c in commands] == ['extract-grid', 'train-landing',
                                           'train-landing-weights', 'train-context']
        for command in commands[1:]:
            assert command[command.index('--codes') + 1] == str(codes)
    else:
        assert bindings['source_codes'] != spec['expected_sha256']['source_codes']
    if with_grid:
        assert reloaded['mechanism'] == STAGE1_MECHANISM
        assert set(STAGE1_INPUTS) <= set(bindings)
        assert reloaded['grid_checkpoint'] == str(checkpoint)
        assert reloaded['source_events'] == (spec['source_events'] if reuse else str(tmp_path / 'fit/data/events'))
    else:
        assert reloaded['source_events'] == spec['source_events']
        assert 'grid_checkpoint' not in reloaded

    generated = []
    monkeypatch.setattr('SHAPE.pipeline.generate', lambda spec, output, device, lanes:
                        generated.append(spec))
    pipeline_main(['--mode', 'generate', '--spec', str(tmp_path / 'fit/transfer.json'),
                   '--output', str(tmp_path / 'rerun')])
    assert generated == [fitted]
    if with_grid:
        Path(reloaded['target_grid_latents']).write_bytes(b'changed')
        with pytest.raises(ValueError, match='checksum mismatch: target_grid_latents'):
            check_inputs(reloaded, generation=True)
        del reloaded['target_grid_latents']
        with pytest.raises(ValueError, match='bound input'):
            check_inputs(reloaded, generation=True)


def test_seed_sd_uses_five_means_and_never_pools_user_populations():
    draws = np.tile([0., 1.], (5, 100))
    result = summarize({'test': draws}, list(range(42,47)))['test']
    assert result['mean'] == .5 and result['seed_std'] == 0
    with pytest.raises(ValueError):
        summarize({'test': draws[:, :-1]}, list(range(42,47)))


def test_equal_user_plan_rejects_replacement_or_changed_population():
    su, tu = np.array(['a','b']), np.array(['c','d','e'])
    sp = np.tile([0,1], (200,1))
    tp = sp.copy()
    meta = dict(users_per_side=2, source_user_order_sha256=user_hash(su),
                target_user_order_sha256=user_hash(tu))
    validate_plans(su, tu, sp, tp, meta)
    with pytest.raises(ValueError, match='User order'):
        validate_plans(su[::-1], tu, sp, tp, meta)
    sp[0] = [0,0]
    with pytest.raises(ValueError, match='without replacement'):
        validate_plans(su, tu, sp, tp, meta)


def test_selecting_a_user_preserves_all_eligible_days_and_events():
    sub = dict(offsets=np.array([0,2,5,7]), users=np.array(['a','b','a']),
               minute=np.arange(7), values=np.arange(7)+10)
    selected = take_users(sub, np.array(['a','b']), np.array([0]))
    np.testing.assert_array_equal(selected['offsets'], [0,2,4])
    np.testing.assert_array_equal(selected['values'], [10,11,15,16])


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_training_graph_fits_both_learned_components_on_source_only(direction, tmp_path):
    spec = read_spec(ROOT / 'configs' / f'{direction}.json', require_fitted=False)
    commands, paths = training_plan(spec, tmp_path)
    assert [c[4] for c in commands] == ['train-tokenizer', 'encode-source', 'train-landing',
                                       'train-landing-weights', 'train-context']
    for command in commands:
        for option in ('--city', '--source-city'):
            if option in command:
                assert command[command.index(option)+1] == spec['source_city']
        assert spec['target_reference'] not in command
        assert spec['home_quota'] not in command
    for option in ('--jump-aux-weight','--poi-aux-weight','--time-aux-weight'):
        assert commands[0][commands[0].index(option)+1] == '0'
    assert set(paths) == {spec['source_city']}
    fresh, _ = training_plan(spec, tmp_path, fresh_grid=True)
    assert [c[4] for c in fresh[:3]] == ['train-grid','extract-grid','prepare-events']
    reused, _ = training_plan(spec, tmp_path, grid_checkpoint=tmp_path / 'grid.pth')
    for plan in (fresh[1:], reused):
        extract = plan[0]
        pos = extract.index('--cities') + 1
        assert extract[pos:pos+2] == [spec['source_city'], spec['target_city']]
        assert plan[-3][plan[-3].index('--mode')+1] == 'stage1_attributes'
        for command in plan[-3:]:
            source_file = command[command.index('--grid-latents') + 1]
            assert Path(source_file).name == spec['source_city'] + '_latent.npz'
            assert not any(arg.endswith(spec['target_city'] + '_latent.npz') for arg in command)
            assert spec['target_reference'] not in command


def test_quota_api_accepts_only_aligned_public_population_quotas():
    quota = dict(schema=HOME_QUOTA_SCHEMA, grid_ids=[2,4], home_counts=[1,3],
                 provenance=dict(GHS_POP_PROVENANCE, target_city='paris', quota_total=4))
    np.testing.assert_array_equal(quota_probability(quota, np.array([2,4])), [.25,.75])
    for changed in [dict(quota, individual_trajectories=[]), dict(quota, home_counts=[1.5,2.5]),
                    dict(quota, grid_ids=[4,2]), dict(quota, grid_ids=[2.5,4.5]),
                    dict(quota, home_counts=[0,0]), dict(quota, home_counts=[1,-1]),
                    dict(quota, home_counts=[1,float('nan')]), dict(quota, provenance={}),
                    dict(quota, schema='unsupported_quota')]:
        with pytest.raises(ValueError):
            quota_probability(changed, np.array([2,4]))
    for key, value in [('dataset','other'), ('release','R2022A'), ('population_year',2020),
                       ('population_layer','non-residential'), ('target_checkins_used',True),
                       ('quota_total',5), ('target_city','nyc')]:
        changed=dict(quota,provenance=dict(quota['provenance'],**{key:value}))
        with pytest.raises(ValueError):
            quota_probability(changed,np.array([2,4]),target_city='paris')


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_generation_passes_bundled_quota_to_stage3_without_target_reference(direction, tmp_path, monkeypatch):
    """Exercise the public entry point and real file reads; model I/O is tested separately."""
    from SHAPE import reproduce
    spec=read_spec(ROOT/'configs'/f'{direction}.json',require_fitted=False)
    bind_model_files(spec,tmp_path)
    quota_path=ROOT/'dataset/home_quotas'/f'{direction}.json'
    assert Path(spec['home_quota'])==quota_path
    quota=load_home_quota(quota_path,target_city=spec['target_city'])
    for key in ('target_reference','user_selection','evaluation_metadata'):
        spec[key]=str(tmp_path/'must-not-be-read'/key)
    payloads={'source_train_real':{},'source_test_real':{}}
    monkeypatch.setattr(reproduce,'load_source',lambda spec: ({},payloads))
    entered=[]

    def prepare(source,closeout,cohort,reference,target_cohort,grid,devices,**kwargs):
        assert reference is None and target_cohort is None
        assert grid==spec['target_grid']
        assert kwargs['target_home_quota']==quota
        entered.append(kwargs['target_home_quota'])
        counts=np.asarray(quota['home_counts'],dtype=float)
        return dict(provenance={'target_home_probability':counts/counts.sum()},
                    source_context_homes={seed:np.array([quota['grid_ids'][0]]) for seed in spec['seeds']})

    monkeypatch.setattr(reproduce,'prepare_transfer_runtime',prepare)
    monkeypatch.setattr(reproduce,'_run_e2_tasks',lambda *args,**kwargs:
        [dict(sampling_seed=seed,prediction=np.array([quota['grid_ids'][0]])) for seed in spec['seeds']])
    output=tmp_path/'generation'
    prediction=generate(spec,output,'cpu')
    assert prediction.is_file() and len(entered)==1
    manifest=json.loads((output/'manifest.json').read_text())
    runtime=json.loads((output/'runtime.json').read_text())
    assert manifest['target_checkin_generation_use']=='none'
    assert manifest['target_reference_read_by_generation'] is False
    assert manifest['home_quota_input']==runtime['home_quota_input']
    assert manifest['home_quota_input']['sha256']==sha256_file(quota_path)
    assert manifest['home_quota_input']['provenance']==quota['provenance']
    with np.load(output/'home_assignments.npz') as archive:
        counts=np.asarray(quota['home_counts'],dtype=float)
        np.testing.assert_array_equal(archive['probability'],counts/counts.sum())


def test_changed_quota_file_is_rejected_before_generation(tmp_path):
    spec=read_spec(ROOT/'configs/nyc_to_paris.json',require_fitted=False)
    bind_model_files(spec,tmp_path)
    path=tmp_path/'quota.json'
    quota=json.loads(Path(spec['home_quota']).read_text())
    quota['home_counts'][0]+=1
    quota['provenance']['quota_total']+=1
    path.write_text(json.dumps(quota))
    spec['home_quota']=str(path)
    output=tmp_path/'generation'
    with pytest.raises(ValueError,match='Input checksum mismatch: home_quota'):
        generate(spec,output,'cpu')
    assert not output.exists()
