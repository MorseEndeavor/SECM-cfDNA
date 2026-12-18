"""Small synthetic CLI smoke run; not a real-data performance validation."""
from pathlib import Path
import subprocess,sys,json,csv,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation_continuous_cli'
ENTRY=ROOT/'scripts/secm_deconv_continuous.py'

def main():
    if OUT.exists():raise ValueError('validation output exists; choose a fresh checkout')
    OUT.mkdir()
    rng=np.random.default_rng(42);length=np.arange(1,600)
    pm=np.exp(-.5*((length-185)/30)**2);pm/=pm.sum()
    pe=np.exp(-.5*((length-85)/25)**2);pe/=pe.sum()
    header='sample\tbed\trole\tstage\tpatient\tbatch\tbase_id\tspike_fraction\tindependent_library\n'
    rows=[]
    for name,role,prob,n,patient in [('M','maternal_reference',pm,4000,'M'),
       ('E','embryo_reference',pe,4000,'E'),('X','mixed',.3*pm+.7*pe,5000,'heldout')]:
        with (OUT/f'{name}.bed').open('w') as f:
            for i,L in enumerate(rng.choice(length,size=n,p=prob)):
                start=1000+i*700;f.write(f'chr1\t{start}\t{start+L}\t0.5\t60\t+\n')
        rows.append(f'{name}\t{name}.bed\t{role}\tD3\t{patient}\tB\t{name}\t0\tfalse\n')
    (OUT/'reference.tsv').write_text(header+''.join(rows[:2]));(OUT/'targets.tsv').write_text(header+rows[2])
    (OUT/'wps.bed').write_text('chr1\t0\t200\t.\t.\t.\t100\n')
    commands=[['extract','--manifest','reference.tsv','--output','rf3','--feature-profile','continuous-gc-wps',
       '--wps-peaks','wps.bed','--length-bandwidth-bp','3'],
       ['train-reference','--bundle','rf3','--output','rm3'],
       ['transform','--manifest','targets.tsv','--model','rm3','--output','tf3'],
       ['retune-length-reference','--model','rm3','--output','rm1','--length-bandwidth-bp','1'],
       ['rebind-length-bundle','--bundle','tf3','--model','rm1','--output','tf1']]
    for suffix in ['3','1']:
        commands += [['infer','--bundle','tf'+suffix,'--model','rm'+suffix,'--output','inf'+suffix,
          '--reference-draws','32','--grid-points','201','--effective-n','2000',
          '--batch-model','off','--unknown-component','off','--reference-decontamination','off'],
          ['separate','--bundle','tf'+suffix,'--model','inf'+suffix,'--output','sep'+suffix]]
    logs=[]
    for args in commands:
        cmd=[sys.executable,'-B',str(ENTRY),*args]
        p=subprocess.run(cmd,cwd=OUT,capture_output=True,text=True,encoding='utf-8')
        logs.append(dict(command=cmd,exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
        (OUT/'commands.json').write_text(json.dumps(logs,indent=2),encoding='utf-8')
        if p.returncode:raise RuntimeError(p.stdout+p.stderr)
    results=[]
    for suffix in ['3','1']:
        row=next(csv.DictReader((OUT/f'inf{suffix}/maternal_summary.tsv').open(),delimiter='\t'))
        fraction=float(row['total_maternal_mean']);assert abs(fraction-.3)<.06
        model=json.loads((OUT/f'inf{suffix}/model.json').read_text())
        assert model['continuous_length']['bandwidth_bp']==float(suffix)
        assert (OUT/f'sep{suffix}/X/weighted_fragments.bed.gz').is_file()
        results.append(dict(sigma_bp=int(suffix),truth_maternal=.3,estimated_maternal=fraction))
    assert (OUT/'tf3/counts.npz').read_bytes()==(OUT/'tf1/counts.npz').read_bytes()
    (OUT/'result.json').write_text(json.dumps(dict(status='PASS',CLI_commands=len(commands),
         results=results,counts_identical=True,real_data_validation=False),indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
