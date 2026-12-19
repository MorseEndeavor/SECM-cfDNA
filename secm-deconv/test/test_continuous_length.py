import csv
import gzip
import json
from pathlib import Path
import numpy as np
import pytest
from secm_deconv.features import FeatureSpec,FeatureEncoder,IneligibleFragment,extract,WPSCenterIndex
from secm_deconv.continuous_length import smooth_profiles
from secm_deconv.io import load_bundle
from secm_deconv.reference_model import train_reference_model,transform_with_reference_model
from secm_deconv.inference import infer_bundle
from secm_deconv.separation import separate
from secm_deconv.continuous_reuse import retune_reference,rebind_bundle


def test_exact_length_contract_and_boundaries():
    spec=FeatureSpec.create_continuous_gc(bandwidth_bp=1.)
    assert len(spec.labels)==599*6
    assert FeatureSpec.from_dict(spec.to_dict()).to_dict()==spec.to_dict()
    enc=FeatureEncoder(spec)
    assert enc.encode('chr1',10,11,['chr1','10','11','.5'])==3
    assert enc.encode('chr1',10,609,['chr1','10','609','.5'])==598*6+3
    for length in [600,601,1000]:
        with pytest.raises(IneligibleFragment):enc.encode('chr1',10,10+length,['chr1','10',str(10+length),'.5'])
    a=enc.encode('chr1',0,235,['chr1','0','235','.5'])
    b=enc.encode('chr1',0,236,['chr1','0','236','.5'])
    assert b-a==6
    bad=spec.to_dict();bad['labels'][0]='bad'
    with pytest.raises(ValueError,match='labels'):FeatureSpec.from_dict(bad)
    for bw in [-1,np.nan,np.inf]:
        with pytest.raises(ValueError):FeatureSpec.create_continuous_gc(bandwidth_bp=bw)


def test_regularization_preserves_simplex_and_gc_mass():
    spec=FeatureSpec.create_continuous_gc(bandwidth_bp=3.)
    rng=np.random.default_rng(17)
    v=rng.dirichlet(np.ones(len(spec.labels)),size=3)
    before=v.reshape(3,599,6).sum(1)
    after=smooth_profiles(v,spec,n_donors=4)
    assert np.isfinite(after).all() and (after>0).all()
    np.testing.assert_allclose(after.sum(1),1,atol=1e-12)
    np.testing.assert_allclose(after.reshape(3,599,6).sum(1),before,atol=1e-12)
    np.testing.assert_allclose(smooth_profiles(v[0],spec,4),after[0])
    assert smooth_profiles(v,FeatureSpec.create([1,100],0)) is v


def test_wps_continuous_contract(tmp_path):
    peaks=tmp_path/'peaks.bed'
    peaks.write_text('chr1\t0\t200\t.\t.\t.\t100\n')
    spec=FeatureSpec.create_continuous_gc(wps_path=peaks,wps_reference_status='independent')
    assert len(spec.labels)==599*18
    assert FeatureSpec.from_dict(spec.to_dict()).to_dict()==spec.to_dict()
    enc=FeatureEncoder(spec,wps=WPSCenterIndex(peaks,7))
    # 200 bp fragment: both endpoints within 63..103 bp of center100.
    code=enc.encode('chr1',0,200,['chr1','0','200','.5'])
    assert code==199*18+3*3+2
    v=np.ones(len(spec.labels))/len(spec.labels);sm=smooth_profiles(v,spec)
    np.testing.assert_allclose(sm,np.ones(len(v))/len(v),atol=1e-12)


def test_periodic_attenuation_is_explicit_not_claimed_preserved():
    length=np.arange(1,600)
    signal=1+.3*np.cos(2*np.pi*length/10)
    cube=np.repeat(signal[:,None],6,axis=1);cube/=cube.sum()
    before=cube[99:499,0]
    amplitudes=[]
    for sigma in [1.,3.]:
        spec=FeatureSpec.create_continuous_gc(bandwidth_bp=sigma,conditional_shrinkage=0)
        after=smooth_profiles(cube.ravel(),spec).reshape(599,6)[99:499,0]
        amplitudes.append(np.std(after)/np.std(before))
    assert amplitudes[0]>.8
    assert .1<amplitudes[1]<.25


def continuous_fixture(tmp_path,blank=False):
    rng=np.random.default_rng(123)
    L=np.arange(1,600)
    pm=np.exp(-.5*((L-190)/35)**2);pm/=pm.sum()
    pe=np.exp(-.5*((L-90)/25)**2);pe/=pe.sum()
    pu=np.exp(-.5*((L-350)/25)**2);pu/=pu.sum()
    entries=[]
    def add(name,role,p,n,patient,base=''):
        lengths=rng.choice(L,size=n,p=p)
        path=tmp_path/f'{name}.bed'
        with path.open('w') as f:
            for i,ell in enumerate(lengths):
                start=1000+i*700
                f.write(f'chr1\t{start}\t{start+ell}\t0.5\t60\t+\n')
        entries.append([name,path.name,role,'D3' if role!='maternal_reference' else 'CC',patient,'B',base or name,'0','false'])
    for j in range(2):
        add(f'M{j}','maternal_reference',pm,2500,f'M{j}')
        add(f'E{j}','embryo_reference',pe,2500,f'E{j}')
    if blank:
        add('U','blank_reference',pu,4000,'U')
        mixed=.3*pm+.5*pe+.2*pu
    else:mixed=.3*pm+.7*pe
    add('X','mixed',mixed,5000,'heldout')
    header='sample\tbed\trole\tstage\tpatient\tbatch\tbase_id\tspike_fraction\tindependent_library\n'
    ref=tmp_path/'refs.tsv';target=tmp_path/'target.tsv'
    ref.write_text(header+''.join('\t'.join(row)+'\n' for row in entries[:-1]))
    target.write_text(header+'\t'.join(entries[-1])+'\n')
    return ref,target


@pytest.mark.parametrize('batch',['off','shared'])
def test_end_to_end_reusable_reference_weights_and_reconstruction(tmp_path,batch):
    refs,target=continuous_fixture(tmp_path)
    rb=tmp_path/'reference_features';rm=tmp_path/'reference';tb=tmp_path/'targets';out=tmp_path/'inference'
    extract(refs,rb,feature_profile='continuous-gc',length_bandwidth_bp=1.)
    _,rc,sp=load_bundle(rb)
    assert rc.dtype.kind in 'iu' and (rc.sum(1)==2500).all()
    train_reference_model(rb,rm)
    transform_with_reference_model(target,rm,tb)
    _,before,_=load_bundle(tb)
    kwargs=dict(reference_draws=32,grid_points=201,effective_n=2000,batch_model=batch,
        reference_decontamination='off',unknown_component='off',resume=True)
    infer_bundle(tb,rm,out,**kwargs)
    report=json.loads((out/'model.json').read_text())
    assert report['continuous_length']['bandwidth_bp']==1.
    rows=list(csv.DictReader((out/'maternal_summary.tsv').open(),delimiter='\t'))
    assert abs(float(rows[0]['total_maternal_mean'])-.3)<.07
    _,after,_=load_bundle(tb);np.testing.assert_array_equal(before,after)
    first=(out/'source_weights.npz').read_bytes()
    infer_bundle(tb,rm,out,**kwargs)
    assert first==(out/'source_weights.npz').read_bytes()
    dest=tmp_path/'separated';separate(tb,out,dest)
    with gzip.open(dest/'X/weighted_fragments.bed.gz','rt') as f:
        bed=[line.rstrip().split('\t') for line in f if not line.startswith('#')]
    pp=np.array([[float(x) for x in row[-3:]] for row in bed])
    assert len(bed)==5000
    np.testing.assert_allclose(pp.sum(1),1,atol=1e-9)
    src=np.load(out/'source_weights.npz');enc=FeatureEncoder(FeatureSpec.from_dict(sp))
    expected=np.zeros(599)
    for row in bed:
        a,b=int(row[1]),int(row[2]);feature=enc.encode(row[0],a,b,row)
        expected[b-a-1]+=src['embryo'][0,feature]
        assert float(row[-2])==pytest.approx(src['embryo'][0,feature],abs=1e-9)
    length=list(csv.DictReader((dest/'X/length.tsv').open(),delimiter='\t'))
    got=np.zeros(599)
    for row in length:
        got[int(row['feature'])-1]=float(row['embryo_expected'])
        assert float(row['observed_count'])==pytest.approx(sum(float(row[k]) for k in ['maternal_expected','embryo_expected','unknown_expected']),abs=1e-8)
    np.testing.assert_allclose(expected,got,atol=1e-9)
    with pytest.raises(ValueError,match='reference-decontamination off'):
        infer_bundle(tb,rm,tmp_path/'bad',**(kwargs|dict(reference_decontamination='estimate')))


def test_reference_unknown_component_and_contract_mismatch(tmp_path):
    refs,target=continuous_fixture(tmp_path,blank=True)
    rb=tmp_path/'rb';rm=tmp_path/'rm';tb=tmp_path/'tb';out=tmp_path/'out'
    extract(refs,rb,feature_profile='continuous-gc',length_bandwidth_bp=1.)
    train_reference_model(rb,rm);transform_with_reference_model(target,rm,tb)
    infer_bundle(tb,rm,out,reference_draws=32,grid_points=201,simplex_resolution=20,
        effective_n=2000,batch_model='off',unknown_component='reference')
    row=next(csv.DictReader((out/'maternal_summary.tsv').open(),delimiter='\t'))
    assert abs(float(row['total_unknown_mean'])-.2)<.08
    weights=np.load(out/'source_weights.npz')
    np.testing.assert_allclose(weights['maternal']+weights['embryo']+weights['unknown'],1,atol=1e-8)
    p=out/'model.json';obj=json.loads(p.read_text());obj['continuous_length']['bandwidth_bp']=3;p.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match='contract'):
        separate(tb,out,tmp_path/'bad_separation')


def test_bandwidth_sensitivity_reuses_raw_statistics_without_beds(tmp_path):
    refs,target=continuous_fixture(tmp_path)
    rb=tmp_path/'rb';rm=tmp_path/'rm';tb=tmp_path/'tb'
    extract(refs,rb,feature_profile='continuous-gc',length_bandwidth_bp=3.)
    train_reference_model(rb,rm);transform_with_reference_model(target,rm,tb)
    # Delete the test input BEDs: sensitivity commands must not attempt to read them.
    for bed in tmp_path.glob('*.bed'):bed.unlink()
    rm1=tmp_path/'rm1';tb1=tmp_path/'tb1'
    retune_reference(rm,rm1,bandwidth_bp=1.)
    rebind_bundle(tb,rm1,tb1)
    assert (rm/'reference_bank.npz').read_bytes()==(rm1/'reference_bank.npz').read_bytes()
    assert (tb/'counts.npz').read_bytes()==(tb1/'counts.npz').read_bytes()
    assert json.loads((tb1/'features.json').read_text())['length_bandwidth_bp']==1.
    assert json.loads((tb/'features.json').read_text())['length_bandwidth_bp']==3.
    with pytest.raises(ValueError,match='already exists'):retune_reference(rm,rm1,1.)


def test_continuous_cross_fitted_residual_uses_transformed_known_profiles(tmp_path):
    refs,target=continuous_fixture(tmp_path,blank=True)
    lines=refs.read_text().splitlines()
    refs.write_text('\n'.join(line for line in lines if not line.startswith('U\t'))+'\n')
    header=target.read_text().splitlines()[0]
    targets=[target.read_text().splitlines()[1]]
    rng=np.random.default_rng(17);L=np.arange(1,600)
    p=[]
    for mean,sd in [(190,35),(90,25),(350,25)]:
        v=np.exp(-.5*((L-mean)/sd)**2);p.append(v/v.sum())
    mix=.3*p[0]+.5*p[1]+.2*p[2]
    for j in range(3):
        name=f'Q{j}';bed=tmp_path/f'{name}.bed'
        with bed.open('w') as f:
            for i,ell in enumerate(rng.choice(L,5000,p=mix)):
                start=1000+i*700;f.write(f'chr1\t{start}\t{start+ell}\t0.5\t60\t+\n')
        targets.append(f'{name}\t{name}.bed\tmixed\tD3\t{name}\tB\t{name}\t0\tfalse')
    target.write_text(header+'\n'+'\n'.join(targets)+'\n')
    rb=tmp_path/'rb';rm=tmp_path/'rm';tb=tmp_path/'tb';out=tmp_path/'out'
    extract(refs,rb,feature_profile='continuous-gc',length_bandwidth_bp=1.)
    train_reference_model(rb,rm);transform_with_reference_model(target,rm,tb)
    infer_bundle(tb,rm,out,reference_draws=32,grid_points=201,simplex_resolution=20,
        effective_n=2000,batch_model='shared',unknown_component='residual',residual_z=1.,residual_min_groups=3)
    rows=list(csv.DictReader((out/'maternal_summary.tsv').open(),delimiter='\t'))
    assert len(rows)==4
    assert all(r['unknown_reference_mode']=='cross_fitted_residual' for r in rows)
    assert all(.08<float(r['total_unknown_mean'])<.35 for r in rows)
    assert json.loads((out/'model.json').read_text())['settings']['residual_candidate_profiles']==4
