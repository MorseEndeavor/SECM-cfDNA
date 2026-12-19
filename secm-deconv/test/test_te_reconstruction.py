import csv
import gzip
import json
import numpy as np
import pytest
from secm_deconv.te_reconstruction import TEReference, TEReconstruction
from secm_deconv.features import IndexedFasta
from secm_deconv.separation import separate
from test_reconstruction import frozen_fixture


def read(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def fixture(tmp_path):
    root = tmp_path/'te';root.mkdir()
    (root/'TE.info').write_text('SINE.Alu\t3\t300\nEMPTY\t1\t100\n')
    with gzip.open(root/'SINE.Alu.bed.gz','wt') as f:
        f.write('chr1\t0\t100\nchr1\t0\t100\nchr1\t150\t250\n')
    (root/'EMPTY.bed').write_text('chr2\t0\t100\n')
    fa = tmp_path/'ref.fa';sequence='CCCA'*200
    fa.write_bytes(('>chr1\n'+sequence+'\n').encode())
    Path = type(fa)
    Path(str(fa)+'.fai').write_text('chr1\t800\t6\t800\t801\n')
    return root, fa


def test_individual_half_overlap_duplicates_and_unique(tmp_path):
    root,_ = fixture(tmp_path)
    ref = TEReference(root)
    assert dict(ref.hits('1',50,150)) == {'SINE.Alu':2} # exact 50%, duplicated
    assert dict(ref.hits('chr1',100,200)) == {'SINE.Alu':1}
    assert dict(TEReference(root,overlap_mode='unique').hits('1',50,150)) == {'SINE.Alu':1}
    # Two intervals covering <half individually must not be merged into eligibility.
    (root/'SINE.Alu.bed.gz').unlink()
    (root/'SINE.Alu.bed').write_text('chr1\t0\t30\nchr1\t30\t60\n')
    assert not dict(TEReference(root).hits('chr1',0,100))


def test_weighted_formulas_orientation_and_empty(tmp_path):
    root,fa = fixture(tmp_path)
    fasta=IndexedFasta(fa)
    rec=TEReconstruction(TEReference(root,genome_length=1000),fasta)
    rec.consume(['chr1','0','100','.','.','+'],0,100,(.2,.8,0))
    rec.consume(['chr1','100','300','.','.','-'],100,300,(.6,.4,0))
    rec.consume(['chr1','400','550','.','.','+'],400,550,(.3,.7,0)) # denominator includes outside TE
    rec.export(tmp_path)
    summary=read(tmp_path/'TE/embryo/summary.tsv')
    row=summary[0]
    assert float(row['total_fragments'])==pytest.approx(2)
    assert float(row['short_le150_ratio'])==pytest.approx(.8)
    assert float(row['RSD'])==pytest.approx((2/300)/(1.9/1000))
    assert float(row['MDS'])==pytest.approx(1/8)
    assert float(row['CCCA_freq'])==pytest.approx(.5)
    motif=read(tmp_path/'TE/embryo/EM5/embryo.SINE.Alu.EM5_stats.txt')
    assert float(next(r for r in motif if r['motif']=='TGGG')['freq_end'])==pytest.approx(1)
    assert np.isnan(float(summary[1]['MDS']))
    assert np.isnan(float(read(tmp_path/'TE/unknown/summary.tsv')[0]['RSD']))
    # Source expected counts conserve observed counts, including repeated intersections.
    all_rows=read(tmp_path/'TE/summary.tsv')
    mass={r['source']:float(r['total_fragments']) for r in all_rows if r['family']=='SINE.Alu'}
    assert mass['observed']==pytest.approx(sum(mass[s] for s in ['maternal','embryo','unknown']))
    fasta.close()


def test_separate_te_end_to_end_excludes_600(tmp_path):
    bundle,model,lengths=frozen_fixture(tmp_path)
    te=tmp_path/'te';te.mkdir()
    (te/'TE.info').write_text('LINE.L1\t1\t30000\n')
    (te/'LINE.L1.bed').write_text('chr1\t0\t30000\n')
    separate(bundle,model,tmp_path/'out',te_dir=te)
    root=tmp_path/'out/X'
    row=read(root/'TE/embryo/summary.tsv')[0]
    assert float(row['total_fragments'])==pytest.approx(14*.3)
    assert float(row['short_le150_fragments'])==pytest.approx(7*.3)
    assert max(int(r['length']) for r in read(root/'TE/embryo/Length/embryo.LINE.L1.length.txt'))==599
    assert json.loads((root/'interpretation.json').read_text())['available_features']['TE_full']


def test_invalid_te_inputs(tmp_path):
    root,_=fixture(tmp_path)
    with pytest.raises(ValueError,match='positive'):TEReference(root,genome_length=0)
    (root/'TE.info').write_text('../unsafe\t1\t100\n')
    with pytest.raises(ValueError,match='unsafe'):TEReference(root)


def test_te_only_preserves_existing_files_and_weights(tmp_path):
    from secm_deconv.te_reconstruction import reconstruct_te
    root,fa=fixture(tmp_path)
    sample=tmp_path/'separated/X';sample.mkdir(parents=True)
    original='chr1\t0\t100\t.\t30\t+\t0.2\t0.7\t0.1\nchr1\t0\t600\t.\t30\t+\t0.1\t0.9\t0\n'
    with gzip.open(sample/'weighted_fragments.bed.gz','wt') as f:f.write(original)
    (sample/'length.tsv').write_text('unchanged\n')
    bed_bytes=(sample/'weighted_fragments.bed.gz').read_bytes()
    reconstruct_te(tmp_path/'separated',tmp_path/'separated',root,fa)
    assert (sample/'length.tsv').read_text()=='unchanged\n'
    assert (sample/'weighted_fragments.bed.gz').read_bytes()==bed_bytes
    assert float(read(sample/'TE/embryo/summary.tsv')[0]['total_fragments'])==pytest.approx(1.4)
    assert json.loads((sample/'TE/input_qc.json').read_text())['excluded_length']==1
    with pytest.raises(ValueError,match='already exists'):
        reconstruct_te(tmp_path/'separated',tmp_path/'separated',root,fa)
    reconstruct_te(tmp_path/'separated',tmp_path/'te_only',root,fa)
    assert not (tmp_path/'te_only/X/length.tsv').exists()
    assert (tmp_path/'te_only/X/TE/summary.tsv').is_file()


def test_te_only_rejects_invalid_posteriors(tmp_path):
    from secm_deconv.te_reconstruction import reconstruct_te
    root,fa=fixture(tmp_path)
    sample=tmp_path/'sample';sample.mkdir()
    (sample/'weighted_fragments.bed').write_text('chr1\t0\t100\t.\t30\t+\t0.2\t0.9\t0.1\n')
    # _inputs accepts single sample .gz or a parent containing plain BEDs.
    with pytest.raises(ValueError,match='sum to one'):
        reconstruct_te(tmp_path,tmp_path/'out',root,fa)
