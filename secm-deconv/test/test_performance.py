from dataclasses import fields
import numpy as np
import pytest
from secm_deconv.model import infer_group, PosteriorResult
from secm_deconv.checkpoints import CheckpointStore, fingerprint


@pytest.mark.parametrize('unknown_enabled', [False, True])
@pytest.mark.parametrize('coupling', ['cut', 'joint'])
@pytest.mark.parametrize('likelihood', ['multinomial', 'dirichlet_multinomial'])
def test_fast_matches_legacy_all_outputs(unknown_enabled, coupling, likelihood):
    rng = np.random.default_rng(81)
    profiles = rng.dirichlet(np.full(35, .3), size=(3, 32))
    profiles[:, :, -2:] = 0  # normalized and tiny-clamped by infer_group
    profiles /= profiles.sum(axis=-1, keepdims=True)
    counts = rng.multinomial(4000, np.full(35, 1/35), size=2)
    counts[:, :4] = 0  # likelihood must ignore zero counts, still allocate all bins
    options = dict(reference_draws=32, grid_points=251, simplex_resolution=15,
        maternal_profile_draws=profiles[0], embryo_profile_draws=profiles[1],
        reference_coupling=coupling, likelihood=likelihood, effective_n=1000,
        prior_a=1.7, prior_b=2.1, prior_unknown=.8, chunk_size=43)
    if unknown_enabled:
        options.update(unknown_alpha=np.ones(35), unknown_profile_draws=profiles[2])
    old = infer_group(counts, [0,.35], np.ones(35), np.ones(35), engine='legacy', **options)
    for workers in [1, 3]:
        new = infer_group(counts, [0,.35], np.ones(35), np.ones(35), workers=workers, **options)
        for field in fields(old):
            np.testing.assert_allclose(getattr(new,field.name), getattr(old,field.name),
                rtol=2e-9, atol=2e-10, err_msg=field.name)


def test_checkpoint_roundtrip_invalidation_and_corruption(tmp_path):
    calls = []
    def compute(counts, seed=1):
        calls.append(seed)
        return infer_group(counts, [0], np.array([9.,1.]), np.array([1.,9.]),
                           reference_draws=32, grid_points=201, seed=seed)
    counts = np.array([[100,200]])
    store=CheckpointStore(tmp_path, resume=True)
    first=store.compute('posterior', 'X', PosteriorResult, compute, counts, seed=1)
    cached=store.compute('posterior', 'X', PosteriorResult, compute, counts, seed=1)
    assert len(calls)==1 and store.hits==1
    for field in fields(first):
        np.testing.assert_array_equal(getattr(first,field.name),getattr(cached,field.name))
    assert isinstance(cached.interval, tuple)
    store.compute('posterior','X',PosteriorResult,compute,counts,seed=2)
    store.compute('posterior','X',PosteriorResult,compute,counts+1,seed=1)
    assert len(calls)==3
    key=fingerprint('posterior','X',(counts,),{'seed':1})
    (tmp_path/f'posterior-{key}.npz').write_bytes(b'broken')
    with pytest.warns(RuntimeWarning, match='Ignoring unreadable'):
        store.compute('posterior','X',PosteriorResult,compute,counts,seed=1)
    assert len(calls)==4


def test_execution_options_rejected():
    for kwargs in [{'workers':0},{'engine':'missing'}]:
        with pytest.raises(ValueError):
            infer_group(np.array([[10,20]]),[0],np.ones(2),np.ones(2),**kwargs)

def test_pipeline_resume_reuses_posterior_and_reference(tmp_path, monkeypatch):
    import json
    import secm_deconv.inference as pipeline
    from secm_deconv.features import extract
    from test_pipeline import fixture
    bundle=tmp_path/'bundle'; output=tmp_path/'output'
    extract(fixture(tmp_path),bundle)
    options=dict(reference_draws=32,grid_points=201,unknown_component='off',
                 reference_decontamination='estimate',decontamination_burn_in=2)
    pipeline.fit_bundle(bundle,output,**options)
    original=(output/'maternal_summary.tsv').read_bytes()
    def no_recomputation(*args,**kwargs):
        raise AssertionError('completed expensive computation should be cached')
    monkeypatch.setattr(pipeline,'infer_group',no_recomputation)
    monkeypatch.setattr(pipeline,'decontaminate_embryo_references',no_recomputation)
    pipeline.infer_bundle(bundle,output/'reference_model',output,resume=True,workers=2,**options)
    assert (output/'maternal_summary.tsv').read_bytes()==original
    metadata=json.loads((output/'model.json').read_text())
    assert metadata['execution']['checkpoint_hits']==2
    assert metadata['execution']['checkpoint_misses']==0


def test_cli_exposes_performance_controls():
    from secm_deconv.cli import parser
    for command in ['fit','infer']:
        options=[command,'--bundle','X','--output','Y','--workers','4','--resume','--grid-chunk-size','128']
        if command=='infer': options += ['--model','Z']
        args=parser().parse_args(options)
        assert args.workers==4 and args.resume and args.grid_chunk_size==128
        assert args.engine=='optimized'
