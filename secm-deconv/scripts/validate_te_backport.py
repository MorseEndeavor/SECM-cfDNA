"""Local validation against supplied original helpers and real TE references."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from secm_deconv.te_reconstruction import TEReference, TEReconstruction
from secm_deconv.features import IndexedFasta


def load(name):
    path=Path('D:/Documents/游离DNA/脚本/特征计算')/(name+'.py')
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def main():
    output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=True)
    root=output/'fixture';root.mkdir(exist_ok=True)
    (root/'TE.info').write_text('DNA\t2\t1000\n')
    (root/'DNA.bed').write_text('chr1\t0\t500\nchr1\t0\t500\n')
    sequence='CCCAACGT'*200
    fa=root/'ref.fa';fa.write_bytes(('>chr1\n'+sequence+'\n').encode())
    Path(str(fa)+'.fai').write_text('chr1\t1600\t6\t1600\t1601\n')
    fasta=IndexedFasta(fa);rec=TEReconstruction(TEReference(root),fasta)
    fragments=[(0,50),(50,200),(100,251),(300,499),(700,799)]
    bed=[]
    for i,(a,b) in enumerate(fragments):
        fields=['chr1',str(a),str(b),'.','30','+']
        rec.consume(fields,a,b,(.2,.7,.1))
        bed.extend(['\t'.join(fields)+'\n']*len(list(rec.reference.hits('chr1',a,b)))*2)
    rec.export(output)
    family_bed=root/'observed.DNA.bed';family_bed.write_text(''.join(bed))
    table=list(csv.DictReader((output/'TE/observed/summary.tsv').open(),delimiter='\t'))[0]
    short=load('calcTEshortFrag').compute_short_fragment_ratio(str(output/'TE/observed/Length/observed.DNA.length.txt'))
    h,hn,n,total=load('calcTEmds').compute_motif_diversity(str(output/'TE/observed/EM5/observed.DNA.EM5_stats.txt'),'total_freq')
    freq=load('calcTEmotif').get_motif_freq(str(output/'TE/observed/EM5/observed.DNA.EM5_stats.txt'),'CCCA')
    rsd=load('calcTErsd').count_bed_lines(str(family_bed))/1000/(len(fragments)/2875254618)
    errors={'short_ratio':abs(short[2]-float(table['short_le150_ratio'])),
            'MDS':abs(hn-float(table['MDS'])), 'CCCA':abs(freq-float(table['CCCA_freq'])),
            'RSD':abs(rsd-float(table['RSD']))}
    assert max(errors.values())<1e-12,errors
    fasta.close()
    start=time.perf_counter();ref=TEReference('D:/Documents/codex_work/deMaternal/TE')
    load_seconds=time.perf_counter()-start
    bed_path=Path('D:/Documents/codex_work/deMaternal/bed/1539-10.gene_structure.bed')
    probes=[]
    with bed_path.open() as f:
        for line in f:
            cols=line.split()
            if len(cols)<3 or cols[0].startswith('#'):continue
            a,b=int(cols[1]),int(cols[2])
            if 0<b-a<600:probes.append((cols[0],a,b))
            if len(probes)==10000:break
    start=time.perf_counter();matches=sum(sum(n for _,n in ref.hits(*p)) for p in probes)
    query_seconds=time.perf_counter()-start
    report={'original_helper_max_absolute_errors':errors,'real_reference_load_seconds':load_seconds,
            'real_reference_intervals':sum(v['intervals_in_file'] for k,v in ref.provenance.items() if k!='info'),
            'real_fragment_queries':len(probes),'matching_pairs':matches,'query_seconds':query_seconds,
            'bedtools_semantics':'unit-tested individual >=50% overlap, duplicate pairs and unique option; no bedtools executable used'}
    (output/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
