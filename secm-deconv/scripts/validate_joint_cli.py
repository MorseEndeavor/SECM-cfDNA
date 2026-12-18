"""Synthetic complete CLI smoke run; does not validate real biological sources."""
from pathlib import Path
import subprocess,sys,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation_five_step_cli'
ENTRY=ROOT/'scripts/secm_deconv_v0113.py'

def main():
    if OUT.exists():raise ValueError('validation output already exists')
    OUT.mkdir();rng=np.random.default_rng(31)
    genome=bytearray(rng.choice(np.frombuffer(b'ACGT',np.uint8),size=2000000).tobytes())
    refs=[];peaks=[];pos=1000;truth=[]
    def bed(name,n,source=None):
        nonlocal pos
        lines=[]
        for _ in range(n):
            cc=int(rng.random()<.4) if source is None else source
            length=int(rng.choice([80,180],p=[.55,.45]));a=pos;pos+=700
            pattern=b'AAAACCCC' if ((length==80)==bool(cc)) else b'TTTTGGGG'
            genome[a-4:a+4]=pattern;genome[a+length-4:a+length+4]=pattern
            lines.append(f'chr1\t{a}\t{a+length}\t0.5\t60\t+\n')
            peaks.append(f'chr1\t{a+80}\t{a+81}\t.\t.\t.\t{a+80}\n')
            if source is None:truth.append(cc)
        (OUT/f'{name}.bed').write_text(''.join(lines))
    for source,role in [(1,'maternal_reference'),(0,'embryo_reference')]:
        for j in range(3):
            name=f'{"M" if source else "E"}{j}';bed(name,350,source)
            refs.append(f'{name}\t{name}.bed\t{role}\tD3\t{name}\tB\n')
    bed('X',400)
    header='sample\tbed\trole\tstage\tpatient\tbatch\n'
    (OUT/'ref.tsv').write_text(header+''.join(refs));(OUT/'target.tsv').write_text(header+'X\tX.bed\tmixed\tD3\tM0\tB\n')
    (OUT/'hg.fa').write_bytes(b'>chr1\n'+genome+b'\n')
    (OUT/'hg.fa.fai').write_text(f'chr1\t{len(genome)}\t6\t{len(genome)}\t{len(genome)+1}\n')
    (OUT/'wps.bed').write_text(''.join(peaks))
    commands=[['--version'],
      ['extract','--manifest','ref.tsv','--output','reference_features','--feature-profile','joint',
       '--fasta','hg.fa','--wps-peaks','wps.bed','--max-fragments','350'],
      ['train-reference','--bundle','reference_features','--target-manifest','target.tsv',
       '--output','model','--folds','2','--score-bins','16'],
      ['transform','--manifest','target.tsv','--model','model','--output','features','--tree-backend','native','--batch-size','32768'],
      ['infer','--bundle','features','--model','model','--output','inference','--reference-draws','32',
       '--grid-points','201','--effective-n','1000','--likelihood','dirichlet_multinomial',
       '--batch-model','shared','--unknown-component','off','--maternal-reference-strategy','population','--task-workers','2','--workers','1'],
      ['separate','--bundle','features','--model','inference','--output','separated','--fasta','hg.fa','--workers','2','--resume'],
      ['report','--model','inference','--output','report.md'],
      ['audit-references','--bundle','reference_features','--model','model','--output','audit',
       '--draws','32','--burn-in','5','--batch-model','off']]
    logs=[]
    for args in commands:
        p=subprocess.run([sys.executable,'-B',str(ENTRY),*args],cwd=OUT,capture_output=True,text=True,encoding='utf-8')
        logs.append(dict(command=args,exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
        (OUT/'commands.json').write_text(json.dumps(logs,indent=2),encoding='utf-8')
        if p.returncode:raise RuntimeError(p.stdout+p.stderr)
    assert 'joint-workflow-2-perf1' in logs[0]['stdout']
    import csv,gzip
    row=next(csv.DictReader((OUT/'inference/maternal_summary.tsv').open(),delimiter='\t'))
    with gzip.open(OUT/'separated/X/weighted_fragments.bed.gz','rt') as f:
        n=sum(not line.startswith('#') for line in f)
    assert n==400
    result=dict(status='PASS',commands=len(commands),model_revision='joint-workflow-2-perf1',
        synthetic_true_maternal_fraction=float(np.mean(truth)),estimated_maternal_fraction=float(row['total_maternal_mean']),
        reconstructed_fragments=n,real_data_validation=False)
    (OUT/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()

