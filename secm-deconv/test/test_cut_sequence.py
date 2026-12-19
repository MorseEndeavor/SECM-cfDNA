import csv,gzip,json
import numpy as np
import pytest
from secm_deconv.cut_sequence import train_cut_encoder,CutEncoder,triplets
from secm_deconv.features import FeatureSpec,FeatureEncoder,FeatureExtractor,IndexedFasta,extract,encoded_bed_fragments
from secm_deconv.reference_model import train_reference_model,transform_with_reference_model
from secm_deconv.inference import infer_bundle
from secm_deconv.separation import separate
from secm_deconv.io import load_bundle
from secm_deconv.continuous_length import smooth_profiles
from secm_deconv.model import infer_group


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    p=tmp_path_factory.mktemp('cut_encoder');rng=np.random.default_rng(17)
    genome=''.join(rng.choice(list('ACGT'),size=130000))
    fasta=p/'hg.fa';fasta.write_bytes(('>chr1\n'+genome+'\n').encode())
    (p/'hg.fa.fai').write_text('chr1\t130000\t6\t130000\t130001\n')
    header='sample\tbed\trole\tstage\tpatient\tbatch\n'
    rows=[]
    for name,role,base in [('CM','maternal_reference',1000),('CE','embryo_reference',55000)]:
        with (p/f'{name}.bed').open('w') as f:
            for i in range(700):
                a=base+i*30;f.write(f'chr1\t{a}\t{a+100}\t0.5\t60\t+\n')
        rows.append(f'{name}\t{name}.bed\t{role}\tD3\t{name}\tB\n')
    manifest=p/'train.tsv';manifest.write_text(header+''.join(rows))
    path=p/'encoder.json';data=train_cut_encoder(manifest,fasta,path,max_fragments=700)
    return p,fasta,path,data


def test_portable_scorer_swap_and_triplet_contract(trained):
    p,fa,path,data=trained
    assert data['portable_prediction_max_error']<1e-10
    rng=np.random.default_rng(4);a=rng.integers(0,4,size=(100,2,8))
    x=triplets(a);assert x.shape==(100,12)
    scorer=CutEncoder(path)
    np.testing.assert_allclose(scorer.predict(x),scorer.predict(triplets(a[:,::-1])),atol=1e-15)


def test_joint_encoding_batch_and_missing_sequence(trained,tmp_path):
    _,fa,path,_=trained
    spec=FeatureSpec.create_continuous_gc(cut_encoder_path=path,bandwidth_bp=1.)
    assert len(spec.labels)==599*6*5
    assert FeatureSpec.from_dict(spec.to_dict()).to_dict()==spec.to_dict()
    fasta=IndexedFasta(fa);encoder=FeatureEncoder(spec,fasta)
    bed=tmp_path/'x.bed';bed.write_text('chr1\t0\t100\t0.5\t60\t+\nchr1\t1000\t1100\t0.5\t60\t+\n')
    records=list(encoded_bed_fragments(bed,encoder,batch_size=2))
    assert records[0][3]%5==4
    for fields,a,b,code in records:assert encoder.encode(fields[0],a,b,fields)==code
    fasta.close()


def test_sequence_changes_source_posterior_at_identical_length_gc(trained):
    _,_,path,_=trained
    spec=FeatureSpec.create_continuous_gc(cut_encoder_path=path,bandwidth_bp=1.)
    m=np.ones((599,6,5))*1e-8;e=m.copy()
    m[99,3,3]=.9;m[99,3,0]=.1;e[99,3,3]=.1;e[99,3,0]=.9
    mm=smooth_profiles(m.ravel(),spec);ee=smooth_profiles(e.ravel(),spec)
    i=(99*6+3)*5;target=np.zeros(len(mm));target[i]=500;target[i+3]=500
    result=infer_group(target[None,:],np.array([0.]),mm*10000,ee*10000,
        reference_draws=32,grid_points=201,
        maternal_profile_draws=np.tile(mm,(32,1)),embryo_profile_draws=np.tile(ee,(32,1)))
    assert result.maternal_feature_probability[0,i+3]>.85
    assert result.embryo_feature_probability[0,i]>.85


@pytest.mark.parametrize('bandwidth',[0.,1.])
def test_cut_end_to_end_and_donor_leakage_guard(trained,tmp_path,bandwidth):
    _,fa,path,_=trained;rng=np.random.default_rng(71)
    header='sample\tbed\trole\tstage\tpatient\tbatch\n'
    rows=[]
    for name,role,mean in [('M','maternal_reference',190),('E','embryo_reference',80),('X','mixed',110)]:
        with (tmp_path/f'{name}.bed').open('w') as f:
            for i in range(1000):
                length=int(np.clip(rng.normal(mean,18),25,350));a=80000+i*30
                f.write(f'chr1\t{a}\t{a+length}\t0.5\t60\t+\n')
        rows.append(f'{name}\t{name}.bed\t{role}\tD3\tBANK{name}\tB\n')
    ref=tmp_path/'ref.tsv';ref.write_text(header+''.join(rows[:2]))
    target=tmp_path/'target.tsv';target.write_text(header+rows[2])
    rb=tmp_path/'rf';rm=tmp_path/'rm';tb=tmp_path/'tf';out=tmp_path/'infer'
    extract(ref,rb,fasta_path=fa,feature_profile='continuous-gc',cut_encoder_path=path,length_bandwidth_bp=bandwidth)
    _,counts,_=load_bundle(rb);assert counts.shape==(2,17970) and (counts.sum(1)==1000).all()
    train_reference_model(rb,rm);transform_with_reference_model(target,rm,tb)
    infer_bundle(tb,rm,out,reference_draws=32,grid_points=201,effective_n=1000,
        batch_model='shared',unknown_component='off')
    model=json.loads((out/'model.json').read_text());assert model['continuous_length']['cut_sequence_likelihood']
    separate(tb,out,tmp_path/'sep',fasta_path=fa)
    src=np.load(out/'source_weights.npz')
    np.testing.assert_allclose(src['maternal']+src['embryo']+src['unknown'],1,atol=1e-8)
    enc=FeatureEncoder(FeatureSpec.from_dict(load_bundle(tb)[2]),IndexedFasta(fa))
    with gzip.open(tmp_path/'sep/X/weighted_fragments.bed.gz','rt') as f:
        for i,line in enumerate(f):
            if line.startswith('#'):continue
            fields=line.strip().split('\t');a,b=map(int,fields[1:3]);code=enc.encode(fields[0],a,b,fields)
            assert float(fields[-2])==pytest.approx(src['embryo'][0,code],abs=1e-9)
            if i>20:break
    enc.fasta.close()
    bad=tmp_path/'leak.tsv';bad.write_text(header+rows[2].replace('BANKX','CM'))
    with pytest.raises(ValueError,match='donor overlaps'):transform_with_reference_model(bad,rm,tmp_path/'bad')
