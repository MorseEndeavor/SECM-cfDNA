import csv
import gzip
import importlib.util
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from secm_deconv.regional_reconstruction import reconstruct_regional
from secm_deconv.features import reverse_complement

def table(p):
    with Path(p).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))

def fixture(tmp):
    seq=('AACCGGTTACGTTCGA'*250)
    fa=tmp/'ref.fa';fa.write_bytes(('>chr1\n'+seq+'\n>chr2\n'+seq+'\n').encode('ascii'))
    off2=6+len(seq)+1+6
    Path(str(fa)+'.fai').write_text(f'chr1\t{len(seq)}\t6\t{len(seq)}\t{len(seq)+1}\nchr2\t{len(seq)}\t{off2}\t{len(seq)}\t{len(seq)+1}\n',encoding='ascii')
    bins=tmp/'bins.bed';bins.write_text('chr1\t0\t1000\nchr1\t1000\t3000\nchr2\t0\t3000\n')
    rmds=tmp/'rmds.bed';rmds.write_text('1\t0\t3000\n1\t3000\t4000\n2\t0\t4000\n')
    arms=tmp/'arms.bed';arms.write_text('chr1\t0\t4000\nchr2\t0\t4000\n')
    blacklist=tmp/'blacklist.bed';blacklist.write_text('chr1\t1700\t1800\n')
    data=[('chr1',10,60,.2,.3,.5),('chr1',300,450,.1,.8,.1),
          ('chr1',600,880,.4,.5,.1),('chr1',1000,1599,.6,.3,.1),
          ('chr1',2000,2600,.5,.4,.1),('chr1',1700,1750,.1,.7,.2),
          ('chr2',10,40,.3,.4,.3)]
    bed=tmp/'weighted.bed.gz'
    with gzip.open(bed,'wt') as f:
        f.write('# original BED6 plus pM,pE,pU\n')
        for chrom,a,b,pm,pe,pu in data:f.write(f'{chrom}\t{a}\t{b}\t0.5\t30\t+\t{pm}\t{pe}\t{pu}\n')
    return dict(seq=seq,fa=fa,bins=bins,rmds=rmds,arms=arms,blacklist=blacklist,data=data,bed=bed)

def run(tmp,**kw):
    f=fixture(tmp)
    reconstruct_regional(tmp/'out',bed=f['bed'],sample='S',bins=f['bins'],rmds_bins=f['rmds'],
        arms=f['arms'],fasta=f['fa'],blacklist=f['blacklist'],merge_bins=1,**kw)
    return f,tmp/'out/S'

def test_all_regional_outputs_weighted_counts_and_feature_specific_filters(tmp_path):
    f,out=run(tmp_path)
    qc=json.loads((out/'reconstruction_qc.json').read_text())
    assert qc['input']['input_fragments']==7
    assert qc['input']['excluded_length']==1
    assert qc['counts']['reconstructed_fragments']==6
    rows=table(out/'FSC_FSR.tsv')
    e=next(r for r in rows if r['source']=='embryo' and r['region']=='chr1:0-1000')
    assert float(e['total'])==pytest.approx(1.6)
    assert float(e['short_ratio'])==pytest.approx(1.1/1.6)
    assert float(e['intermediate_ratio'])==pytest.approx(.5/1.6)
    long=next(r for r in rows if r['source']=='embryo' and r['region']=='chr1:1000-3000')
    assert float(long['total'])==pytest.approx(.3)
    # Exclusions apply to FSC/FSR and rMDS, not the original arm-based FSD.
    fsd=table(out/'FSD.tsv')
    assert sum(float(r['observed_count']) for r in fsd)==4
    assert sum(float(r['embryo_count']) for r in fsd)==pytest.approx(2.3)
    for source in ['observed','embryo']:
        for family in ['FSC','FSR','FSD','rMDS']:assert (out/f'{source}.{family}.tsv').is_file()
    assert len(table(out/'embryo.FSD.tsv')[0])==81

def test_double_endpoint_entropy_matches_original_script_function(tmp_path):
    f,out=run(tmp_path)
    source=Path(__file__).resolve().parent/'reference_scripts/rmds_oracle_20261031.py'
    spec=importlib.util.spec_from_file_location('original_rmds_oracle',source)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    counters={name:Counter() for name in ['observed','maternal','embryo','unknown']}
    for chrom,a,b,pm,pe,pu in f['data']:
        if chrom!='chr1' or not 50<=b-a<=450 or (a<1800 and b>1700):continue
        for word in [f['seq'][a:a+4],reverse_complement(f['seq'][b-4:b])]:
            for source,w in zip(counters,[1,pm,pe,pu]):counters[source][word]+=w
    rows=table(out/'rMDS.tsv')
    for source,counter in counters.items():
        row=next(r for r in rows if r['region']=='1:0-3000' and r['source']==source)
        assert float(row['motif_mass'])==pytest.approx(sum(counter.values()))
        assert float(row['normalized_entropy'])==pytest.approx(mod.normalized_entropy(counter),abs=1e-12)
        # Only one occupied bin per source: across-bin variance is zero, not evidence for z=0.
        assert np.isnan(float(row['zscore']))
    assert float(next(r for r in rows if r['source']=='embryo' and r['region']=='1:0-3000')['motif_mass'])==pytest.approx(3.2)

def test_fsd_boundaries_correct_legacy_65bp_offset(tmp_path):
    arms=tmp_path/'arms.bed';arms.write_text('chr1\t0\t1000\n')
    bed=tmp_path/'w.bed';lengths=[49,50,54,55,64,65,449,450,599,600]
    bed.write_text(''.join(f'chr1\t0\t{n}\t0.5\t30\t+\t0\t1\t0\n' for n in lengths))
    reconstruct_regional(tmp_path/'out',bed=bed,sample='S',features='FSD',arms=arms)
    rows=table(tmp_path/'out/S/FSD.tsv')
    obs={int(r['length_low']):float(r['observed_count']) for r in rows}
    assert obs[50]==2 and obs[55]==1 and obs[60]==1 and obs[65]==1 and obs[445]==1
    assert sum(obs.values())==6
    assert all(float(r['maternal_frequency'])!=float(r['maternal_frequency']) for r in rows)

def test_alias_input_and_strand_independence(tmp_path):
    f=fixture(tmp_path)
    with gzip.open(f['bed'],'rt') as h:s=h.read()
    bed2=tmp_path/'alias.bed';bed2.write_text(s.replace('chr1','1').replace('\t+\t','\t-\t'))
    for name,p in [('A',f['bed']),('B',bed2)]:
        reconstruct_regional(tmp_path/name,bed=p,sample='S',features='rMDS',rmds_bins=f['rmds'],fasta=f['fa'],blacklist=f['blacklist'])
    a=table(tmp_path/'A/S/rMDS.tsv');b=table(tmp_path/'B/S/rMDS.tsv')
    for x,y in zip(a,b):
        assert x.keys()==y.keys()
        for col in ['motif_mass','normalized_entropy','zscore']:
            assert np.allclose(float(x[col]),float(y[col]),equal_nan=True)

def test_malformed_weights_missing_resources_and_overlap_are_errors(tmp_path):
    f=fixture(tmp_path)
    with pytest.raises(ValueError,match='FSD requires'):reconstruct_regional(tmp_path/'out',bed=f['bed'],features='FSD')
    bad=tmp_path/'bad.bed';bad.write_text('chr1\t0\t100\t.5\t30\t+\t.5\t.9\t.1\n')
    with pytest.raises(ValueError,match='sum to one'):
        reconstruct_regional(tmp_path/'out',bed=bad,sample='BAD',features='FSD',arms=f['arms'])
    assert not (tmp_path/'out/BAD').exists()
    assert not list((tmp_path/'out').glob('.*.work-*'))
    overlap=tmp_path/'overlap.bed';overlap.write_text('chr1\t0\t1000\n1\t500\t2000\n')
    with pytest.raises(ValueError,match='overlapping'):
        reconstruct_regional(tmp_path/'over',bed=f['bed'],features='FSC',bins=overlap)
    with pytest.raises(ValueError,match='max-length'):
        reconstruct_regional(tmp_path/'over',bed=f['bed'],features='FSD',arms=f['arms'],max_length=601)

def test_missing_gc_is_not_silently_corrected_and_no_gc_dependency_when_off(tmp_path):
    f=fixture(tmp_path)
    # The no-GC path must be usable without optional LOESS libraries.
    reconstruct_regional(tmp_path/'out',bed=f['bed'],features='FSC',bins=f['bins'],gc_correction='off')
    from importlib.util import find_spec
    if find_spec('skmisc') is None:
        with pytest.raises(ValueError,match='scikit-misc'):
            reconstruct_regional(tmp_path/'gc',bed=f['bed'],features='FSC',bins=f['bins'],gc_correction='loess')

def test_relative_manifest_input_and_preserve_existing_results(tmp_path):
    f=fixture(tmp_path);manifest=tmp_path/'manifest.tsv';manifest.write_text('sample\tweighted_bed\nS\tweighted.bed.gz\n')
    reconstruct_regional(tmp_path/'out',manifest=manifest,features='FSD',arms=f['arms'])
    p=tmp_path/'out/S/FSD.tsv';before=p.read_bytes()
    with pytest.raises(ValueError,match='new output'):
        reconstruct_regional(tmp_path/'out',manifest=manifest,features='FSD',arms=f['arms'])
    assert p.read_bytes()==before

def test_directory_parallel_matches_single_and_does_not_use_stale_saved_paths(tmp_path):
    f=fixture(tmp_path);inp=tmp_path/'separated';inp.mkdir()
    for s in ['A','B']:
        p=inp/s;p.mkdir();(p/'weighted_fragments.bed.gz').write_bytes(f['bed'].read_bytes())
    (inp/'sample_outputs.tsv').write_text('sample\toutput_directory\nA\t/old/linux/A\nB\t/old/linux/B\n')
    for workers in [1,2]:
        reconstruct_regional(tmp_path/f'out{workers}',input_separated=inp,features='FSC,FSD,rMDS',
            bins=f['bins'],rmds_bins=f['rmds'],arms=f['arms'],fasta=f['fa'],workers=workers,merge_bins=1)
    for name in ['FSC_FSR.tsv','FSD.tsv','rMDS.tsv','embryo.FSC.tsv']:
        for sample in ['A','B']:
            assert (tmp_path/'out1'/sample/name).read_bytes()==(tmp_path/'out2'/sample/name).read_bytes()

def test_direct_script_entrypoint_uses_this_checkout(tmp_path):
    f=fixture(tmp_path);script=Path(__file__).resolve().parents[1]/'scripts/reconstruct_from_weighted_bed.py'
    result=subprocess.run([sys.executable,'-B','-X','utf8',str(script),'--bed',str(f['bed']),'--sample','S',
        '--output',str(tmp_path/'cli'),'--features','FSD','--arms',str(f['arms'])],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert (tmp_path/'cli/S/embryo.FSD.tsv').exists()



def test_non_autosomal_reference_rows_follow_global_filter(tmp_path):
    f=fixture(tmp_path)
    arms=tmp_path/'all_arms.bed';arms.write_text('chr1\t0\t4000\nchrX\t0\t4000\n')
    reconstruct_regional(tmp_path/'out',bed=f['bed'],features='FSD',arms=arms)
    assert all(row['region'].startswith('chr1:') for row in table(tmp_path/'out/weighted/FSD.tsv'))


def test_unit_weights_fsc_fsr_match_original_executable(tmp_path):
    f=fixture(tmp_path);raw=tmp_path/'raw.bed';weighted=tmp_path/'unit.bed'
    kept=[row for row in f['data'] if row[2]-row[1]<600]
    raw.write_text(''.join(f'{ch}\t{a}\t{b}\t.\t30\t+\n' for ch,a,b,*_ in kept))
    weighted.write_text(''.join(f'{ch}\t{a}\t{b}\t.\t30\t+\t0\t1\t0\n' for ch,a,b,*_ in kept))
    script=Path(__file__).resolve().parent/'reference_scripts/fsc_fsr_reference_20261031.py'
    result=subprocess.run([sys.executable,'-B','-X','utf8',str(script),'-b',str(raw),'-bin',str(f['bins']),'-c','1','-o',str(tmp_path/'original')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    reconstruct_regional(tmp_path/'out',bed=weighted,sample='S',features='FSC,FSR',bins=f['bins'],merge_bins=1)
    for family,extension in [('FSC','fsc'),('FSR','fsr')]:
        original=table(tmp_path/f'original.{extension}.txt');new=table(tmp_path/f'out/S/embryo.{family}.tsv')
        assert len(original)==len(new)
        for a,b in zip(original,new):
            assert a.keys()==b.keys()
            for col in a:
                if col=='region':assert a[col]==b[col]
                else:assert float(a[col])==pytest.approx(float(b[col]),abs=6e-7)
