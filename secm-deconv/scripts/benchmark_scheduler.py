"""Synthetic 64-category inference scheduling benchmark; no biological claim."""
from pathlib import Path
import sys,json,time,contextlib,copy,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from secm_deconv.joint_workflow import _run_component_job
from secm_deconv.features import FeatureSpec
from secm_deconv.io import save_bundle,write_json


def main():
    root=ROOT/'scheduler_benchmark_20261127'
    if root.exists():raise ValueError('scheduler benchmark output already exists')
    root.mkdir();rng=np.random.default_rng(882)
    labels=tuple(f'JOINT_SCORE{i:03d}' for i in range(64))
    spec=replace(FeatureSpec.create([1],0),feature_profile='joint_score',labels=labels).to_dict()
    m=np.exp(-np.arange(64)/40);m/=m.sum();e=m[::-1].copy()
    refs=[];reference_counts=[]
    for source,profile in [('maternal_reference',m),('embryo_reference',e)]:
        for j in range(3):
            refs.append(dict(sample=f'{source}{j}',patient=f'{source}{j}',batch=f'B{j}',role=source,stage='D3'))
            reference_counts.append(rng.multinomial(5000,profile))
    manifest=[dict(sample=f'T{i}',patient=f'T{i}',batch='B1',base_id=f'T{i}',stage='D3',role='mixed',
        spike_fraction='0',independent_library='false',bed='synthetic-not-read.bed') for i in range(8)]
    counts=np.array([rng.multinomial(12000,.4*m+.6*e) for _ in manifest]);bundle=root/'features'
    save_bundle(bundle,counts,manifest,spec,[])
    options=dict(reference_draws=128,grid_points=2001,effective_n=10000,likelihood='dirichlet_multinomial',
        batch_model='shared',unknown_component='off',workers=1,reference_coupling='cut',seed=42)
    result={}
    for mode in ['serial','parallel']:
        jobs=[dict(bundle=bundle,output=root/mode/f'component{i}',manifest=manifest,counts=counts,
            spec=spec,reference_manifest=refs,reference_counts=np.array(reference_counts),options=options) for i in range(2)]
        started=time.perf_counter()
        if mode=='serial':
            for job in jobs:_run_component_job(job)
        else:
            with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:list(pool.map(_run_component_job,jobs))
        result[mode]=time.perf_counter()-started
        print(mode,result[mode],flush=True)
    for i in range(2):
        a=root/'serial'/f'component{i}';b=root/'parallel'/f'component{i}'
        assert (a/'base_composition_posterior.tsv').read_bytes()==(b/'base_composition_posterior.tsv').read_bytes()
        with np.load(a/'source_weights.npz') as x,np.load(b/'source_weights.npz') as y:
            for name in ['maternal','embryo','unknown']:assert np.array_equal(x[name],y[name])
    result.update(kind='synthetic score-count workload, not real data',samples=8,components=2,categories=64,
        reference_draws=128,grid_points=2001,speedup=result['serial']/result['parallel'],
        posterior_and_allocations_bitwise_equal=True)
    write_json(root/'results.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
