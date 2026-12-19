from pathlib import Path
import json,gzip,csv
import numpy as np
import pytest
from secm_deconv.joint_pipeline import train_joint_reference,infer_joint
from secm_deconv.joint_scorer import JointScorer,fit_joint,PERM
from secm_deconv.separation import separate
from secm_deconv.io import load_bundle


def test_joint_numeric_categorical_export_and_interactions():
    rng=np.random.default_rng(7);n=5000
    length=rng.choice([80,180],size=n);seq=rng.integers(0,2,size=n)
    x=np.column_stack([length,np.full(n,3),np.zeros(n),np.repeat((seq*63)[:,None],12,axis=1)]).astype(float)
    y=((length==80)^(seq==1)).astype(int)
    payload=fit_joint(x,y,np.ones(n))
    scorer=JointScorer(payload);p=scorer.predict(x)
    assert payload['portable_max_error']<1e-10
    assert len(payload['feature_names'])==15
    assert np.mean((p>.5)==y)>.9
    np.testing.assert_allclose(scorer.predict(x[:,PERM]),p,atol=1e-15)


@pytest.fixture(scope='module')
def joint_fixture(tmp_path_factory):
    root=tmp_path_factory.mktemp('joint_full');rng=np.random.default_rng(14)
    genome=bytearray(rng.choice(np.frombuffer(b'ACGT',dtype=np.uint8),size=3500000).tobytes())
    header='sample\tbed\trole\tstage\tpatient\tbatch\n';refs=[];targets=[];peaks=[];counter=0
    def write(name,role,patient,n,source=None):
        nonlocal counter
        lines=[]
        for i in range(n):
            # Source-specific length/sequence interaction; both lengths occur in both sources.
            cc=int(rng.random()<.4) if source is None else source
            length=int(rng.choice([80,180],p=[.55,.45]));a=1000+counter*700;counter+=1
            pattern=b'AAAACCCC' if ((length==80)==bool(cc)) else b'TTTTGGGG'
            genome[a-4:a+4]=pattern;genome[a+length-4:a+length+4]=pattern
            lines.append(f'chr1\t{a}\t{a+length}\t0.5\t60\t+\n')
            peaks.append(f'chr1\t{a+80}\t{a+81}\t.\t.\t.\t{a+80}\n')
        if role=='mixed':
            lines.insert(5,'chr1\t100\t700\t0.5\t60\t+\n')
            lines.insert(10,'chrM\t100\t200\t0.5\t60\t+\n')
            lines.insert(15,'chr1\t100\t200\tbad\t60\t+\n')
        (root/f'{name}.bed').write_text(''.join(lines))
        return f'{name}\t{name}.bed\t{role}\tD3\t{patient}\tB\n'
    for c,role in [(1,'maternal_reference'),(0,'embryo_reference')]:
        for j in range(3):
            name=f'{"M" if c else "E"}{j}';refs.append(write(name,role,name,600,c))
    targets.append(write('X','mixed','M0',500))
    fa=root/'hg.fa';fa.write_bytes(b'>chr1\n'+genome+b'\n')
    Path(str(fa)+'.fai').write_text(f'chr1\t{len(genome)}\t6\t{len(genome)}\t{len(genome)+1}\n')
    wps=root/'wps.bed';wps.write_text(''.join(peaks))
    ref=root/'reference.tsv';ref.write_text(header+''.join(refs))
    target=root/'target.tsv';target.write_text(header+''.join(targets))
    model=root/'model'
    train_joint_reference(ref,model,fa,wps,max_fragments=600,folds=2,score_bins=16,target_manifest=target)
    return root,model,target


def test_crossfit_reference_all_features_and_patient_exclusion(joint_fixture):
    root,model,target=joint_fixture
    data=json.loads((model/'joint_reference.json').read_text())
    assert data['revision']=='joint-workflow-2-perf1'
    assert len(data['components'])==4
    for c in data['components']:
        assert not set(c['train_patients'])&set(c['calibration_patients'])
        if c['excluded_patient']=='M0':assert 'M0' not in c['train_patients']+c['calibration_patients']
        obj=json.loads((model/c['file']).read_text())
        assert len(obj['scorer']['feature_names'])==15


def test_infer_and_all_feature_reconstruction_uses_fragment_weights(joint_fixture):
    root,model,target=joint_fixture;out=root/'inference'
    infer_joint(target,model,out,reference_draws=32,grid_points=201,effective_n=1000)
    p=json.loads((out/'model.json').read_text());item=p['joint_fragment_weights']['X']
    zz=np.load(out/item['file']);weights=zz['probabilities']
    assert len(weights)==500 and len(zz['row_indices'])==500
    np.testing.assert_allclose(weights.sum(1),1,atol=1e-8)
    assert p['settings']['extra_length_likelihood'] is False
    assert p['settings']['model_averaging'].startswith('equal posterior')
    row=next(csv.DictReader((out/'maternal_summary.tsv').open(),delimiter='\t'))
    assert row['excluded_reference_patient']=='M0'
    assert row['joint_components']=='2'
    separate(out/'reconstruction_bundle',out,root/'separated',fasta_path=root/'hg.fa')
    with gzip.open(root/'separated/X/weighted_fragments.bed.gz','rt') as f:
        data=[line.strip().split('\t') for line in f if not line.startswith('#')]
    got=np.array([[float(x) for x in r[-3:]] for r in data])
    assert len(data)==500
    np.testing.assert_allclose(got,weights,atol=1e-9)
    lengths=list(csv.DictReader((root/'separated/X/length.tsv').open(),delimiter='\t'))
    assert sum(float(r['observed_count']) for r in lengths)==500
    assert sum(float(r['embryo_expected']) for r in lengths)==pytest.approx(weights[:,1].sum())
    assert (root/'separated/X/EM5.tsv').is_file()
    for r in lengths:
        assert float(r['observed_count'])==pytest.approx(sum(float(r[k]) for k in ['maternal_expected','embryo_expected','unknown_expected']))
    assert 'per-fragment joint crossfit' in (root/'separated/X/interpretation.json').read_text()


def test_bad_source_probability_cannot_fall_back_to_sample_means(joint_fixture):
    root,model,target=joint_fixture;out=root/'tamper_inference'
    infer_joint(target,model,out,reference_draws=32,grid_points=201,effective_n=1000)
    doc=json.loads((out/'model.json').read_text());doc['joint_fragment_weights']['X']['file_sha256']='bad'
    (out/'model.json').write_text(json.dumps(doc))
    with pytest.raises(ValueError,match='changed'):separate(out/'reconstruction_bundle',out,root/'bad_separation')


def test_not_frozen_target_patient_is_rejected(joint_fixture):
    root,model,target=joint_fixture
    other=root/'other.tsv';other.write_text(target.read_text().replace('\tM0\t','\tE1\t'))
    with pytest.raises(ValueError,match='not frozen'):
        infer_joint(other,model,root/'not_frozen',reference_draws=32,grid_points=201)


def test_component_posteriors_are_averaged_not_multiplied(joint_fixture,monkeypatch):
    from types import SimpleNamespace
    import secm_deconv.joint_pipeline as module
    root,model,target=joint_fixture
    def fixed(counts,*args,**kwargs):
        k=counts.shape[1]
        return SimpleNamespace(composition_grid=np.array([[.2,.8,0],[.8,.2,0]]),
            composition_mass=np.array([.25,.75]),maternal_feature_probability=np.full((1,k),.65),
            embryo_feature_probability=np.full((1,k),.35),unknown_feature_probability=np.zeros((1,k)),
            posterior_predictive_mean=counts/counts.sum(),mean=.65,reference_draw_ess=32)
    monkeypatch.setattr(module,'infer_group',fixed)
    rows=infer_joint(target,model,root/'average_check',reference_draws=32,grid_points=201)
    assert rows[0]['total_maternal_mean']==pytest.approx(.65)
    post=list(csv.DictReader((root/'average_check/composition_posterior.tsv').open(),delimiter='\t'))
    np.testing.assert_allclose([float(r['posterior_mass']) for r in post],[.25,.75])


def test_blank_reference_three_source_workflow(joint_fixture):
    root,_,target=joint_fixture
    blank=root/'U.bed'
    blank.write_text(''.join(f'chr1\t{3100000+i*700}\t{3100120+i*700}\t0.5\t60\t+\n' for i in range(300)))
    refs=root/'refs_blank.tsv';refs.write_text((root/'reference.tsv').read_text()+'U\tU.bed\tblank_reference\tD3\tU\tB\n')
    model=root/'blank_model'
    train_joint_reference(refs,model,root/'hg.fa',root/'wps.bed',max_fragments=600,folds=2,score_bins=16,target_manifest=target)
    rows=infer_joint(target,model,root/'blank_inference',reference_draws=32,grid_points=201,
        unknown_component='reference',simplex_resolution=10)
    r=rows[0]
    assert r['unknown_reference_mode']=='blank_reference'
    assert sum(r[f'total_{name}_mean'] for name in ['maternal','embryo','unknown'])==pytest.approx(1.)


def test_joint_weights_reconstruct_regional_nucleosome_and_te_features(joint_fixture):
    root,model,target=joint_fixture;out=root/'complete_inference'
    infer_joint(target,model,out,reference_draws=32,grid_points=201,effective_n=1000)
    regions=root/'regions.bed';regions.write_text('chr1\t0\t3500000\tchr1p\n')
    te=root/'TE';te.mkdir();(te/'SINE.Alu.bed').write_text('chr1\t0\t3500000\n')
    (te/'TE.info').write_text('SINE.Alu\t1\t3500000\n')
    separate(out/'reconstruction_bundle',out,root/'complete_separated',fasta_path=root/'hg.fa',
        peaks=root/'wps.bed',bins=regions,arms=regions,rmds_bins=regions,te_dir=te)
    dest=root/'complete_separated/X'
    for f in ['FSC_FSR.tsv','FSD.tsv','rMDS.tsv','nucleosome_distance.tsv','TE/embryo/summary.tsv']:
        assert (dest/f).is_file()
    doc=json.loads((out/'model.json').read_text());item=doc['joint_fragment_weights']['X']
    expected=np.load(out/item['file'])['probabilities'][:,1].sum()
    row=next(csv.DictReader((dest/'TE/embryo/summary.tsv').open(),delimiter='\t'))
    assert float(row['total_fragments'])==pytest.approx(expected)

