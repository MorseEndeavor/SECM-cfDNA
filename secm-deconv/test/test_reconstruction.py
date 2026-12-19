import csv
import gzip
import json

import numpy as np
import pytest

from secm_deconv.features import extract
from secm_deconv.io import load_bundle, sha256
from secm_deconv.reconstruction import Resources, Reconstruction, Regions
from secm_deconv.separation import separate


def rows(path):
    with open(path,encoding='utf-8') as f:
        return list(csv.DictReader(f,delimiter='\t'))


def frozen_fixture(tmp_path):
    bed=tmp_path/'X.bed'
    lengths=[19,20,50,64,65,100,150,151,167,280,281,449,450,599,600,601,1001]
    bed.write_text(''.join(f'chr1\t{100+i*1200}\t{100+i*1200+n}\t0.5\t30\t{["+","-"][i%2]}\n'
                           for i,n in enumerate(lengths)),encoding='utf-8')
    manifest=tmp_path/'manifest.tsv'
    manifest.write_text('sample\tbed\trole\tstage\tpatient\tbatch\nX\tX.bed\tmixed\tD5\tP\tB\n',encoding='utf-8')
    bundle=tmp_path/'bundle';extract(manifest,bundle,motif_k=0)
    _,counts,spec=load_bundle(bundle)
    model=tmp_path/'model';model.mkdir()
    (model/'model.json').write_text(json.dumps({'bundle_hashes':{name:sha256(bundle/name) for name in ['manifest.tsv','counts.npz','features.json']}}),encoding='utf-8')
    size=(1,counts.shape[1])
    np.savez(model/'source_weights.npz',samples=np.array(['X']),maternal=np.full(size,.2),embryo=np.full(size,.3),unknown=np.full(size,.5))
    return bundle,model,lengths


def test_exclusive_length_and_original_histogram_conservation(tmp_path):
    bundle,model,lengths=frozen_fixture(tmp_path)
    separate(bundle,model,tmp_path/'out')
    p=tmp_path/'out'/'X'
    table=rows(p/'length.tsv')
    assert sorted(int(r['feature']) for r in table)==sorted(n for n in lengths if n<600)
    assert all(float(r['embryo_expected'])==pytest.approx(.3) for r in table)
    assert sum(float(r['observed_count']) for r in table)==14
    with gzip.open(p/'weighted_fragments.bed.gz','rt') as f:
        out=[line.split() for line in f if not line.startswith('#')]
    assert len(out)==14 and all(int(r[2])-int(r[1])<600 for r in out)
    qc=json.loads((p/'interpretation.json').read_text())
    assert qc['fitted_eligible_fragments']==17
    assert qc['excluded_by_reconstruction_length']==3
    assert qc['reconstructed_mass'][2]==pytest.approx(14*.3)
    # Reconstruction is restricted to fragments strictly below 600 bp.
    with pytest.raises(ValueError, match='max-length <= 600'):
        separate(bundle,model,tmp_path/'inclusive',max_length=601)


def test_all_feature_families_and_weighted_denominators(tmp_path):
    bundle,model,_=frozen_fixture(tmp_path)
    sequence='ACGTTGCA'*4000
    fa=tmp_path/'ref.fa';fa.write_bytes(('>chr1\n'+sequence+'\n').encode('ascii'))
    (tmp_path/'ref.fa.fai').write_text(f'chr1\t{len(sequence)}\t6\t{len(sequence)}\t{len(sequence)+1}\n',encoding='ascii')
    regions=tmp_path/'regions.bed';regions.write_text('chr1\t0\t16000\nchr1\t16000\t32000\n')
    te=tmp_path/'te.bed';te.write_text('1\t0\t32000\n1\t0\t32000\n')
    peaks=tmp_path/'peaks.bed';peaks.write_text('chr1\t80\t120\n')
    separate(bundle,model,tmp_path/'out',str(fa),bins=regions,arms=regions,
             region_sets=[f'LINE={te}'],nucleosome_maps=[f'plasma={peaks}'])
    p=tmp_path/'out'/'X'
    for name in ['BP','BPM','BPM_left','BPM_right','PREM','EM5','EM5_left','EM5_right','FOTP','SOTP','Dinuc','FSD','FSC_FSR','rMDS','TE_LINE_length','TE_LINE_EM5','nucleosome_distance_plasma']:
        assert (p/(name+'.tsv')).exists()
    for name in ['PREM','EM5_left','BPM_right']:
        values=rows(p/(name+'.tsv'))
        for r in values:
            assert float(r['embryo_count'])==pytest.approx(.3*float(r['observed_count']))
            assert float(r['embryo_frequency'])==pytest.approx(float(r['observed_frequency']))
    fsd=rows(p/'FSD.tsv')
    first=[r for r in fsd if r['region'].startswith('chr1:0-')]
    assert float(next(r for r in first if r['length_low']=='50')['observed_count'])==1
    assert float(next(r for r in first if r['length_low']=='60')['observed_count'])==1
    assert float(next(r for r in first if r['length_low']=='65')['observed_count'])==1
    # Duplicate TE annotations must not double count a fragment.
    assert sum(float(r['observed_count']) for r in rows(p/'TE_LINE_length.tsv'))==14
    fs=rows(p/'FSC_FSR.tsv')
    observed=next(r for r in fs if r['source']=='observed')
    embryo=next(r for r in fs if r['source']=='embryo')
    assert float(embryo['total'])==pytest.approx(.3*float(observed['total']))
    assert float(embryo['short_ratio'])==pytest.approx(float(observed['short_ratio']))
    dn=rows(p/'Dinuc.tsv')
    assert sum(float(r['observed_count']) for r in dn if r['position']=='1')==1
    assert sum(float(r['embryo_count']) for r in dn if r['position']=='1')==pytest.approx(.3)


def test_region_index_overlap_boundaries_and_aliases(tmp_path):
    p=tmp_path/'r.bed';p.write_text('chr1\t0\t10\nchr1\t5\t20\nchr1\t30\t40\n')
    r=Regions(p)
    assert sorted(r.point('1',5))==[0,1]
    assert r.point('chr1',20)==[]
    assert sorted(r.overlap('1',9,31))==[(0,1),(1,11),(2,1)]


def test_invalid_probability_and_parameters_rejected(tmp_path):
    bundle,model,_=frozen_fixture(tmp_path)
    with pytest.raises(ValueError,match='max-length'):separate(bundle,model,tmp_path/'out',max_length=1)
    weights=np.load(model/'source_weights.npz');values={key:weights[key] for key in weights.files};weights.close()
    values['embryo']=np.full_like(values['maternal'],.8)
    np.savez(model/'source_weights.npz',**values)
    with pytest.raises(ValueError,match='summing to one'):separate(bundle,model,tmp_path/'out')


def test_heterogeneous_weights_bin_ratios_and_blacklist(tmp_path):
    bins=tmp_path/'bins.bed';bins.write_text('chr1\t0\t1000\nchr1\t1000\t2000\n')
    deny=tmp_path/'deny.bed';deny.write_text('chr1\t800\t900\n')
    resource=Resources(None,bins=bins,exclude=[deny],merge_bins=1)
    rec=Reconstruction(resource)
    rec.consume(['chr1','100','200','0.4','30','+'],100,200,(.8,.1,.1),4)
    rec.consume(['chr1','300','600','0.6','30','+'],300,600,(.1,.8,.1),4)
    rec.consume(['chr1','790','910','0.5','30','+'],790,910,(.2,.3,.5),4)
    rec.export(tmp_path)
    values=rows(tmp_path/'FSC_FSR.tsv')
    obs=next(r for r in values if r['source']=='observed')
    emb=next(r for r in values if r['source']=='embryo')
    assert float(obs['total'])==2
    assert float(obs['short_ratio'])==pytest.approx(.5)
    assert float(emb['short_ratio'])==pytest.approx(.1/.9)
    # Empty bins stay missing, rather than fabricating a zero-source spectrum.
    empty=[r for r in values if r['region']=='chr1:1000-2000']
    assert all(np.isnan(float(r['short_ratio'])) for r in empty)
    assert rec.mass[0]==3 and rec.qc['excluded_from_bins']==1


def test_empty_reconstruction_qc(tmp_path):
    rec=Reconstruction(Resources(None));rec.export(tmp_path)
    qc=json.loads((tmp_path/'reconstruction_qc.json').read_text())
    assert qc['source_kish_effective_fragments']['embryo']==0
