"""Contract/integration tests, not scientific performance benchmarks."""
from pathlib import Path
import csv
import json
import shutil
import numpy as np
import pytest
from secm_deconv.cli import main, parser
from secm_deconv.io import sha256
from secm_deconv.reference_model import train_reference_model, transform_with_reference_model
from secm_deconv.inference import infer_bundle
from secm_deconv.separation import separate
from secm_deconv.shared_batch import technical_basis
from test_joint_pipeline import joint_fixture


def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


@pytest.fixture(scope='module')
def workflow(joint_fixture):
    root, _, target = joint_fixture
    cache = root/'five_reference_features'; model = root/'five_reference'
    main(['extract', '--manifest', str(root/'reference.tsv'), '--output', str(cache),
          '--fasta', str(root/'hg.fa'), '--wps-peaks', str(root/'wps.bed'),
          '--max-fragments', '500'])
    # Reference training must use extracted features, without opening reference
    # BED, FASTA, or WPS again.
    paths = [root/f'{c}{j}.bed' for c in ['M','E'] for j in range(3)] + [root/'hg.fa',root/'wps.bed']
    try:
        for p in paths:
            p.rename(str(p)+'.temporarily_hidden')
        main(['train-reference', '--bundle', str(cache), '--output', str(model),
              '--folds', '2', '--score-bins', '16', '--target-manifest', str(target)])
    finally:
        for p in paths:
            Path(str(p)+'.temporarily_hidden').rename(p)
    features = root/'five_features'
    main(['transform','--manifest',str(target),'--model',str(model),'--output',str(features)])
    return root, model, features, target


def test_main_defaults_and_training_freeze(workflow):
    root, model, features, target = workflow
    assert parser().parse_args(['extract','--manifest','x','--output','y']).feature_profile == 'joint'
    args=parser().parse_args(['infer','--bundle','x','--model','m','--output','y'])
    assert args.batch_model == 'shared' and args.unknown_component == 'off'
    doc=json.loads((model/'joint_reference.json').read_text())
    assert doc['workflow']=='extract/train-reference/transform/infer/separate'
    assert doc['revision']=='joint-workflow-2-perf1'
    assert all(r['n']==500 for r in doc['reference_meta'])
    for c in doc['components']:
        assert not set(c['train_patients'])&set(c['calibration_patients'])
        if c['excluded_patient']=='M0':
            assert 'M0' not in c['train_patients']+c['calibration_patients']


@pytest.mark.parametrize('batch,likelihood,decontamination',[
    ('off','multinomial','off'),
    ('shared','dirichlet_multinomial','off'),
    ('hierarchical','multinomial','estimate'),
])
def test_five_step_inference_modules_and_reconstruction(workflow,batch,likelihood,decontamination):
    root,model,features,target=workflow;out=root/f'five_{batch}'
    opts=dict(reference_draws=32,grid_points=201,effective_n=1000,batch_model=batch,
        unknown_component='off',likelihood=likelihood,reference_decontamination=decontamination,
        decontamination_burn_in=5)
    # Inference must use transformed integer counts, without rereading target BED.
    bed=root/'X.bed';bed.rename(root/'X.hidden')
    try:
        result=infer_bundle(features,model,out,**opts)
    finally:
        (root/'X.hidden').rename(bed)
    assert len(result)==1
    summary=rows(out/'maternal_summary.tsv')[0]
    assert summary['batch_model']==batch
    assert summary['embryo_reference_decontamination']==decontamination
    assert float(summary['total_maternal_mean'])+float(summary['total_embryo_mean'])==pytest.approx(1)
    metadata=json.loads((out/'model.json').read_text())
    assert metadata['settings']['likelihood']==likelihood
    item=metadata['joint_fragment_weights']['X'];z=np.load(out/item['file'])
    assert z['probabilities'].shape==(500,3)
    np.testing.assert_allclose(z['probabilities'].sum(1),1,atol=1e-8)
    # Verify actual posterior-mixture mass and quantile aggregation.
    part=rows(out/'base_composition_posterior.tsv')
    expected=sum(float(p['posterior_mass'])*float(p['base_maternal_fraction']) for p in part)
    assert float(summary['base_maternal_mean'])==pytest.approx(expected)
    component_paths=list((out/'components').glob('*/base_composition_posterior.tsv'))
    averaged={}
    for path in component_paths:
        for p in rows(path):
            key=tuple(float(p[k]) for k in ['base_maternal_fraction','base_embryo_fraction','base_unknown_fraction'])
            averaged[key]=averaged.get(key,0)+float(p['posterior_mass'])/len(component_paths)
    for p in part:
        key=tuple(float(p[k]) for k in ['base_maternal_fraction','base_embryo_fraction','base_unknown_fraction'])
        assert float(p['posterior_mass'])==pytest.approx(averaged[key],abs=1e-12)
    sep=root/f'five_sep_{batch}'
    separate(features,out,sep,fasta_path=root/'hg.fa')
    length=rows(sep/'X/length.tsv')
    assert sum(float(p['embryo_expected']) for p in length)==pytest.approx(z['probabilities'][:,1].sum())
    if batch=='shared':
        assert (out/'shared_batch_effects.tsv').exists()
        assert all(float(r['technical_axes'])==3 for r in rows(out/'shared_batch_effects.tsv'))
    if decontamination=='estimate':
        assert rows(out/'embryo_reference_contamination.tsv')
    # Resume must reuse numerical checkpoints and leave posteriors unchanged.
    again=infer_bundle(features,model,out,resume=True,**opts)
    assert again[0]['base_maternal_mean']==pytest.approx(result[0]['base_maternal_mean'])
    with pytest.raises(ValueError,match='settings differ'):
        infer_bundle(features,model,out,resume=True,**dict(opts,effective_n=1001))


def test_score_shared_basis_has_correct_meaning():
    x,names=technical_basis([f'JOINT_SCORE{i:03d}' for i in range(16)])
    assert x.shape==(16,3)
    assert names==['joint_score_degree1','joint_score_degree2','joint_score_degree3']


def test_joint_reference_audit_uses_score_banks(workflow):
    root,model,_,_=workflow
    out=root/'five_audit'
    main(['audit-references','--bundle',str(root/'five_reference_features'),'--model',str(model),
          '--output',str(out),'--draws','32','--burn-in','5','--batch-model','off'])
    data=rows(out/'embryo_reference_contamination.tsv')
    assert {r['reference_sample'] for r in data}=={'E0','E1','E2'}
    assert all('component' in r for r in data)


def test_background_reference_and_original_reconstruction_modules(workflow):
    root,_,_,target=workflow
    ref=root/'blank_reference.tsv'
    ref.write_text((root/'reference.tsv').read_text()+'Z\tX.bed\tblank_reference\tD3\tZ\tB\n')
    cache=root/'blank_cache';model=root/'blank_five_reference';features=root/'blank_five_features'
    main(['extract','--manifest',str(ref),'--output',str(cache),'--fasta',str(root/'hg.fa'),
          '--wps-peaks',str(root/'wps.bed'),'--max-fragments','500'])
    train_reference_model(cache,model,folds=2,score_bins=16,target_manifest=target)
    transform_with_reference_model(target,model,features)
    out=root/'blank_five_inference'
    result=infer_bundle(features,model,out,reference_draws=32,grid_points=201,
                       batch_model='shared',unknown_component='reference',simplex_resolution=10)
    assert result[0]['unknown_reference_mode']=='blank_reference'
    assert sum(result[0][f'total_{s}_mean'] for s in ['maternal','embryo','unknown'])==pytest.approx(1)
    windows=root/'five_windows.bed';windows.write_text('chr1\t0\t3500000\n')
    arms=root/'five_arms.bed';arms.write_text('chr1\t0\t3500000\tchr1p\n')
    te=root/'five_TE';te.mkdir();(te/'DNA.bed').write_text('chr1\t0\t3500000\n')
    (te/'TE.info').write_text('DNA\t1\t3500000\n')
    sep=root/'blank_five_separated'
    separate(features,out,sep,fasta_path=root/'hg.fa',bins=windows,arms=arms,
        rmds_bins=windows,te_dir=te,te_genome_length=3500000,gc_correction='off')
    assert rows(sep/'X/length.tsv')
    assert (sep/'X/TE').is_dir()
    for name in ['FSC_FSR.tsv','FSD.tsv','rMDS.tsv','TE/embryo/summary.tsv']:
        assert (sep/'X'/name).is_file()


def test_paired_maternal_reference_does_not_train_target_encoder(workflow):
    root,model,features,_=workflow
    result=infer_bundle(features,model,root/'paired_five',matching='paired',reference_draws=32,
        grid_points=201,batch_model='off',unknown_component='off')
    assert result[0]['maternal_reference_mode']=='paired'
    doc=json.loads((model/'joint_reference.json').read_text())
    for c in doc['components']:
        if c['excluded_patient']=='M0':
            obj=json.loads((model/c['file']).read_text())
            assert {r['patient'] for r in obj['paired_maternal_meta']}=={'M0'}
            assert 'M0' not in c['train_patients']


def test_tampered_transform_rejected(workflow):
    root,model,features,target=workflow;bad=root/'bad_five_features'
    shutil.copytree(features,bad)
    doc=json.loads((bad/'joint_transform.json').read_text());doc['records']['X']['sha256']='bad'
    (bad/'joint_transform.json').write_text(json.dumps(doc))
    with pytest.raises(ValueError,match='cache'):
        infer_bundle(bad,model,root/'bad_five_inference',reference_draws=32,grid_points=201)


def test_reference_link_rejects_model_change(workflow):
    root,model,features,target=workflow;other=root/'changed_reference'
    shutil.copytree(model,other)
    doc=json.loads((other/'joint_reference.json').read_text());doc['seed']=99
    (other/'joint_reference.json').write_text(json.dumps(doc))
    with pytest.raises(ValueError,match='another reference'):
        infer_bundle(features,other,root/'bad_link')


def test_known_spike_series_requires_independent_libraries(workflow):
    root,model,_,target=workflow
    source=rows(target)[0]
    series=root/'spike_series.tsv'
    header=['sample','bed','role','stage','patient','batch','base_id','spike_fraction','independent_library']
    with series.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=header,delimiter='\t');w.writeheader()
        for i,fraction in enumerate([0,.2]):
            w.writerow(dict(sample=f'S{i}',bed='X.bed',role='mixed',stage='D3',patient='NEW',batch='B',
                base_id='BASE',spike_fraction=fraction,independent_library='false'))
    features=root/'series_features';transform_with_reference_model(series,model,features)
    with pytest.raises(ValueError,match='independent_library'):
        infer_bundle(features,model,root/'bad_series',reference_draws=32,grid_points=201,batch_model='off',unknown_component='off')
    series.write_text(series.read_text().replace('false','true'))
    features=root/'independent_features';transform_with_reference_model(series,model,features)
    result=infer_bundle(features,model,root/'independent_inference',reference_draws=32,grid_points=201,
        batch_model='off',unknown_component='off')
    assert result[1]['base_maternal_mean']==pytest.approx(result[0]['base_maternal_mean'])
    assert result[1]['total_maternal_mean']==pytest.approx(.2+.8*result[0]['base_maternal_mean'])


def test_residual_module_is_real_cross_patient_fit(workflow):
    root,model,_,_=workflow
    manifest=root/'residual_targets.tsv'
    manifest.write_text('sample\tbed\trole\tstage\tpatient\tbatch\n'+''.join(
        f'R{i}\tX.bed\tmixed\tD3\tRP{i}\tB\n' for i in range(4)))
    features=root/'residual_features';transform_with_reference_model(manifest,model,features)
    doc=json.loads((features/'joint_transform.json').read_text())
    # Put artificial mass in a score category absent/rare in the references.
    # This tests residual plumbing only, not real biological discrimination.
    for item in doc['records'].values():
        path=features/item['file'];z=np.load(path);index=z['row_indices'];code=np.full_like(z['codes'],7);z.close()
        np.savez_compressed(path,row_indices=index,codes=code);item['sha256']=sha256(path)
    (features/'joint_transform.json').write_text(json.dumps(doc))
    result=infer_bundle(features,model,root/'residual_inference',reference_draws=32,grid_points=201,
        batch_model='shared',unknown_component='residual',residual_z=0,simplex_resolution=10)
    assert all(r['unknown_reference_mode']=='cross_fitted_residual' for r in result)
    assert any(r['total_unknown_mean']>.1 for r in result)



