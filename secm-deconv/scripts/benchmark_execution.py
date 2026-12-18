"""Reproducible synthetic execution benchmark, not biological validation."""
from pathlib import Path
import sys,json,time,subprocess,gzip,platform,os
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from secm_deconv.joint_scorer import fit_joint,JointScorer
from secm_deconv.features import FeatureSpec
from secm_deconv.io import save_bundle,sha256,write_json


def main():
    out=ROOT/'performance_benchmark_20261127'
    if out.exists():raise ValueError('benchmark output exists; use a fresh checkout')
    out.mkdir();rng=np.random.default_rng(271)
    def matrix(n):return np.column_stack([rng.integers(1,600,n),rng.integers(0,6,n),
        rng.integers(0,3,n),rng.integers(0,64,(n,12))]).astype(float)
    x=matrix(18000)
    logit=.8*np.sin(x[:,0]*2*np.pi/10)+.012*(x[:,0]-160)+.3*(x[:,1]-3)+.4*x[:,2]
    logit+=1.5*((x[:,3]<16)^(x[:,0]<150))+.5*(x[:,5]%3==0)
    y=(rng.random(len(x))<1/(1+np.exp(-logit))).astype(int)
    payload=fit_joint(x,y,np.ones(len(x)));probe=matrix(80000);probe[::101,3:]=64
    scorers={name:JointScorer(payload,name) for name in ['python','native']}
    timings={name:[] for name in scorers};predictions={}
    for repeat in range(3):
        for name in (['python','native'] if repeat%2==0 else ['native','python']):
            started=time.perf_counter();predictions[name]=scorers[name].predict(probe)
            timings[name].append(time.perf_counter()-started)
    assert np.array_equal(predictions['python'],predictions['native'])
    for bins in [16,64,256]:assert np.array_equal((predictions['python']*bins).astype(int),(predictions['native']*bins).astype(int))
    result=dict(kind='synthetic execution benchmark; not real-data performance',python=platform.python_version(),
        logical_cpus=os.cpu_count(),tree=dict(fragments=len(probe),trees=len(payload['trees']),
        seconds=timings,speedup=float(np.median(timings['python'])/np.median(timings['native'])),
        predictions_bitwise_equal=True,score_categories_equal=True))
    write_json(out/'results.json',result)
    print(json.dumps(result['tree']),flush=True)
    # Frozen per-fragment weights exercise the reconstruction code directly.
    genome=rng.choice(np.frombuffer(b'ACGT',np.uint8),size=1000000).tobytes()
    fa=out/'hg.fa';fa.write_bytes(b'>chr1\n'+genome+b'\n')
    Path(str(fa)+'.fai').write_text('chr1\t1000000\t6\t1000000\t1000001\n')
    windows=out/'windows.bed';windows.write_text(''.join(f'chr1\t{i}\t{i+100000}\tchr1p\n' for i in range(0,1000000,100000)))
    arms=out/'arms.bed';arms.write_text('chr1\t0\t1000000\tchr1p\n')
    peaks=out/'peaks.bed';peaks.write_text(''.join(f'chr1\t{i}\t{i+1}\n' for i in range(500,999500,190)))
    te=out/'TE';te.mkdir();families=['DNA','LINE.L1','LINE.L2','LTR.ERV1','LTR.ERVL','SINE.Alu']
    for family in families:(te/f'{family}.bed').write_text('chr1\t0\t1000000\n')
    (te/'TE.info').write_text(''.join(f'{family}\t1\t1000000\n' for family in families))
    model=out/'model';model.mkdir();(model/'fragment_weights').mkdir();manifest=[];files={};means=[];n=12000
    for k in range(4):
        name=f'B{k}';bed=out/f'{name}.bed';length=rng.integers(50,400,n);start=np.arange(n)*50+100
        bed.write_text(''.join(f'chr1\t{a}\t{a+l}\t0.5\t60\t+\n' for a,l in zip(start,length)))
        pm=.1+.6*length/600;pu=np.full(n,.02);weights=np.column_stack([pm,1-pm-pu,pu])
        file=f'fragment_weights/{name}.npz';np.savez_compressed(model/file,row_indices=np.arange(n),probabilities=weights)
        files[name]=dict(file=file,n=n,bed_sha256=sha256(bed),file_sha256=sha256(model/file))
        manifest.append(dict(sample=name,bed=str(bed.resolve()),bed_sha256=sha256(bed),role='mixed',stage='D3',
            patient=name,batch='B',base_id=name,spike_fraction='0',independent_library='false'))
        means.append(weights.mean(0))
    bundle=out/'features';save_bundle(bundle,[[n]]*4,manifest,FeatureSpec.create([1],0).with_reference(fa).to_dict(),[])
    means=np.array(means)
    np.savez_compressed(model/'source_weights.npz',samples=np.array([r['sample'] for r in manifest]),
        maternal=means[:,0,None],embryo=means[:,1,None],unknown=means[:,2,None])
    write_json(model/'model.json',dict(model_type='secm_joint_crossfit_inference',joint_fragment_weights=files,
        bundle_hashes={name:sha256(bundle/name) for name in ['counts.npz','manifest.tsv','features.json']}))
    entry=ROOT/'scripts/secm_deconv_v0113.py';old=ROOT.parent/'deconvolution_v0113_full/scripts/secm_deconv_v0113.py'
    commands=[];times={}
    for mode,selected_entry,extra in [('baseline',old if old.exists() else entry,[]),('parallel',entry,['--workers','2'])]:
        destination=out/mode
        command=[sys.executable,'-B',str(selected_entry),'separate','--bundle',str(bundle),'--model',str(model),
            '--output',str(destination),'--fasta',str(fa),'--bins',str(windows),'--arms',str(arms),
            '--rmds-bins',str(windows),'--peaks',str(peaks),'--te-dir',str(te),'--te-genome-length','1000000',*extra]
        started=time.perf_counter();p=subprocess.run(command,capture_output=True,text=True,encoding='utf-8')
        times[mode]=time.perf_counter()-started
        commands.append(dict(command=command,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
        write_json(out/'commands.json',commands)
        if p.returncode:raise RuntimeError(p.stdout+p.stderr)
        print(mode,times[mode],flush=True)
    tables=0
    for k in range(4):
        baseline=out/'baseline'/f'B{k}';parallel=out/'parallel'/f'B{k}'
        for table in baseline.rglob('*.tsv'):
            assert table.read_bytes()==(parallel/table.relative_to(baseline)).read_bytes(),str(table)
            tables+=1
        with gzip.open(baseline/'weighted_fragments.bed.gz','rb') as f:a=f.read()
        with gzip.open(parallel/'weighted_fragments.bed.gz','rb') as f:b=f.read()
        assert a==b
    result['reconstruction']=dict(samples=4,fragments_per_sample=n,TE_families=6,seconds=times,
        speedup=times['baseline']/times['parallel'],tables_identical=tables,weighted_BED_identical=True,
        baseline='previous full release serial' if old.exists() else 'current serial')
    write_json(out/'results.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
