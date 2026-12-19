"""Execution changes must preserve score bins, posterior mass and rebuilt tables."""
from pathlib import Path
import json,gzip
import numpy as np
import pytest
from secm_deconv.joint_scorer import JointScorer
from secm_deconv.reference_model import transform_with_reference_model
from secm_deconv.inference import infer_bundle
from secm_deconv.separation import separate
from secm_deconv.io import sha256
from test_joint_workflow import workflow,rows
from test_joint_pipeline import joint_fixture


def test_native_scores_exact_with_unknown_categories_and_thresholds(workflow):
    root,model,_,_=workflow
    doc=json.loads((model/'component_0000.json').read_text());payload=doc['scorer']
    rng=np.random.default_rng(84)
    x=np.column_stack([rng.uniform(1,600,1500),rng.integers(0,6,1500),rng.integers(0,3,1500),rng.integers(0,65,(1500,12))])
    x[::19,3:]=np.nan;x[::23,3:]=64
    # Include exact numeric split boundaries and adjacent float64 values.
    extra=[]
    for tree in payload['trees']:
        for j,cat,leaf,threshold in zip(tree['nodes']['feature_idx'],tree['nodes']['is_categorical'],
                tree['nodes']['is_leaf'],tree['nodes']['num_threshold']):
            original=payload['input_order'][j]
            if not cat and not leaf and np.isfinite(threshold):
                for v in [np.nextafter(threshold,-np.inf),threshold,np.nextafter(threshold,np.inf)]:
                    point=x[0].copy();point[original]=v;extra.append(point)
    if extra:x=np.concatenate([x,extra])
    native=JointScorer(payload,'native');python=JointScorer(payload,'python')
    assert native.backend=='native'
    a=native.predict(x);b=python.predict(x)
    np.testing.assert_array_equal(a,b)
    for nbin in [16,64,256]:
        np.testing.assert_array_equal(np.minimum((a*nbin).astype(int),nbin-1),np.minimum((b*nbin).astype(int),nbin-1))


def test_auto_backend_falls_back_without_changing_predictions(workflow,monkeypatch):
    root,model,_,_=workflow;payload=json.loads((model/'component_0000.json').read_text())['scorer']
    def unsupported(self):raise ImportError('test unsupported runtime')
    monkeypatch.setattr(JointScorer,'_init_native',unsupported)
    scorer=JointScorer(payload,'auto')
    assert scorer.backend=='python' and 'unsupported' in scorer.fallback_reason
    with pytest.raises(ValueError,match='unavailable'):JointScorer(payload,'native')
    with pytest.raises(ValueError,match='only to joint'):
        transform_with_reference_model('unused.tsv',root,root/'unused',tree_backend='native')


@pytest.fixture(scope='module')
def parallel_features(workflow):
    root,model,_,_=workflow;manifest=root/'perf_targets.tsv'
    manifest.write_text('sample\tbed\trole\tstage\tpatient\tbatch\n'+''.join(
        f'P{i}\tX.bed\tmixed\tD3\tPERF{i}\tB\n' for i in range(4)))
    slow=root/'perf_python_features';fast=root/'perf_native_features'
    transform_with_reference_model(manifest,model,slow,tree_backend='python',batch_size=113)
    transform_with_reference_model(manifest,model,fast,tree_backend='native',batch_size=32768)
    for name in [f'P{i}' for i in range(4)]:
        a=np.load(slow/f'scores/{name}.npz');b=np.load(fast/f'scores/{name}.npz')
        np.testing.assert_array_equal(a['row_indices'],b['row_indices'])
        np.testing.assert_array_equal(a['codes'],b['codes'])
    execution=json.loads((fast/'transform_execution.json').read_text())
    assert execution['model_cache_hits']==6
    return root,model,fast


@pytest.mark.parametrize('mode',['off','residual','decontamination'])
def test_component_scheduling_preserves_full_cohort_and_posterior(parallel_features,mode):
    root,model,features=parallel_features
    options=dict(reference_draws=32,grid_points=201,effective_n=1000,unknown_component='off',
        batch_model='shared',likelihood='dirichlet_multinomial',simplex_resolution=10)
    if mode=='residual':
        # Artificial unexpected score category; exercise the full four-patient
        # residual pool within every component, never split it across workers.
        features=root/'perf_residual_features'
        import shutil
        shutil.copytree(parallel_features[2],features)
        doc=json.loads((features/'joint_transform.json').read_text())
        for item in doc['records'].values():
            path=features/item['file']
            with np.load(path) as z:index=z['row_indices'];codes=np.full_like(z['codes'],7)
            np.savez_compressed(path,row_indices=index,codes=codes);item['sha256']=sha256(path)
        (features/'joint_transform.json').write_text(json.dumps(doc))
        options.update(unknown_component='residual',residual_z=0)
    if mode=='decontamination':
        options.update(reference_decontamination='estimate',decontamination_burn_in=5,batch_model='hierarchical')
    serial=root/f'perf_serial_{mode}';parallel=root/f'perf_parallel_{mode}'
    a=infer_bundle(features,model,serial,task_workers=1,**options)
    b=infer_bundle(features,model,parallel,task_workers=2,**options)
    assert (serial/'base_composition_posterior.tsv').read_bytes()==(parallel/'base_composition_posterior.tsv').read_bytes()
    assert a==b
    for i in range(4):
        aa=np.load(serial/f'fragment_weights/P{i}.npz');bb=np.load(parallel/f'fragment_weights/P{i}.npz')
        np.testing.assert_array_equal(aa['probabilities'],bb['probabilities'])
    if mode=='residual':assert all(r['unknown_reference_mode']=='cross_fitted_residual' for r in b)
    # Outer concurrency is an execution choice, not a new statistical run.
    again=infer_bundle(features,model,parallel,task_workers=1,resume=True,**options)
    assert a==again


def test_parallel_reconstruction_and_verified_resume(parallel_features):
    root,model,features=parallel_features;inference=root/'perf_serial_off'
    # This test is independently runnable as well.
    if not inference.exists():infer_bundle(features,model,inference,reference_draws=32,grid_points=201,
        effective_n=1000,unknown_component='off',batch_model='shared',likelihood='dirichlet_multinomial',simplex_resolution=10)
    windows=root/'perf_windows.bed';windows.write_text('chr1\t0\t3500000\tchr1p\n')
    te=root/'perf_TE';te.mkdir();(te/'DNA.bed').write_text('chr1\t0\t3500000\n');(te/'TE.info').write_text('DNA\t1\t3500000\n')
    options=dict(fasta_path=root/'hg.fa',bins=windows,arms=windows,rmds_bins=windows,te_dir=te,peaks=root/'wps.bed')
    serial=root/'perf_reconstruction_serial';parallel=root/'perf_reconstruction_parallel'
    separate(features,inference,serial,workers=1,**options)
    separate(features,inference,parallel,workers=2,**options)
    for i in range(4):
        name=f'P{i}';a=serial/name;b=parallel/name
        for path in a.rglob('*.tsv'):
            assert path.read_bytes()==(b/path.relative_to(a)).read_bytes(),path.name
        with gzip.open(a/'weighted_fragments.bed.gz','rb') as f:aa=f.read()
        with gzip.open(b/'weighted_fragments.bed.gz','rb') as f:bb=f.read()
        assert aa==bb
    separate(features,inference,parallel,workers=2,resume=True,**options)
    assert all(r['status']=='resumed' for r in rows(parallel/'reconstruction_timings.tsv'))
    (parallel/'P1/length.tsv').write_text('corrupted')
    separate(features,inference,parallel,workers=2,resume=True,**options)
    status={r['sample']:r['status'] for r in rows(parallel/'reconstruction_timings.tsv')}
    assert status==dict(P0='resumed',P1='computed',P2='resumed',P3='resumed')
    assert (serial/'P1/length.tsv').read_bytes()==(parallel/'P1/length.tsv').read_bytes()
    with pytest.raises(ValueError,match='settings differ'):
        separate(features,inference,parallel,workers=2,resume=True,**dict(options,min_length=50))

