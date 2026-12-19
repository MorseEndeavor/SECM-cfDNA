"""Joint interactions -> donor-held-out score references -> cut model averaging.

Each component calibrates and predicts with its own classifier. Component
posteriors are averaged, never multiplied as independent evidence.
"""
from pathlib import Path
import json,hashlib
import numpy as np
from .features import (FeatureSpec,FeatureEncoder,IndexedFasta,WPSCenterIndex,
    bed_fragments,is_autosome,IneligibleFragment)
from .cut_sequence import sequences,triplets
from .joint_scorer import JointScorer,fit_joint
from .io import read_manifest,sha256,write_json,write_tsv,save_bundle
from .model import infer_group,dirichlet_parameters,hierarchical_reference_draws,total_variation
from .version import MODEL_REVISION

REVISION=MODEL_REVISION

def _seed(seed,*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str,(seed,*parts))).encode()).digest()[:4],'little')

def _matrix(records,encoder):
    base=[];valid=[]
    for j,(fields,a,b) in enumerate(records):
        if not is_autosome(fields[0]) or not 1<=b-a<600:continue
        try:code=encoder._encode_base(fields[0],a,b,fields)
        except IneligibleFragment:continue
        valid.append(j)
        if encoder.spec.wps_path:base.append([b-a,(code//3)%6,code%3])
        else:base.append([b-a,code%6,0])
    if not valid:return np.empty((0,15),np.float32),np.array([],int)
    seq=triplets(sequences(encoder.fasta,[records[j] for j in valid]))
    return np.column_stack([base,seq]).astype(np.float32),np.array(valid)

def _iter_features(path,encoder,batch_size=4096):
    records=[];indices=[]
    for i,rec in enumerate(bed_fragments(path)):
        records.append(rec);indices.append(i)
        if len(records)==batch_size:
            x,j=_matrix(records,encoder)
            if len(j):yield x,np.array(indices)[j]
            records=[];indices=[]
    if records:
        x,j=_matrix(records,encoder)
        if len(j):yield x,np.array(indices)[j]

def _encoder(spec):
    if sha256(str(spec.fasta)+'.fai')!=spec.fasta_fai_sha256:raise ValueError('FASTA index changed')
    if spec.wps_path and sha256(spec.wps_path)!=spec.wps_sha256:raise ValueError('WPS file changed')
    fa=IndexedFasta(spec.fasta)
    return FeatureEncoder(spec,fa,WPSCenterIndex(spec.wps_path,spec.wps_center_column) if spec.wps_path else None)

def _weights(meta,ids):
    result=[]
    for i in ids:
        r=meta[i];same=[meta[k] for k in ids if meta[k]['role']==r['role']]
        donors={a['patient'] for a in same};libs=sum(a['patient']==r['patient'] for a in same)
        result.extend([.5/len(donors)/libs/r['n']]*r['n'])
    w=np.array(result);return w*len(w)/w.sum()

def _folds(meta,ids,nfold,seed):
    from sklearn.model_selection import StratifiedGroupKFold
    labels=np.array([int(meta[i]['role']=='maternal_reference') for i in ids]);patients=np.array([meta[i]['patient'] for i in ids])
    n=min(nfold,*[len(set(patients[labels==c])) for c in [0,1]])
    if n<2:raise ValueError('joint crossfit needs at least two independent donors in each source after target-patient exclusion')
    for attempt in range(100):
        cv=StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=(seed+attempt)%(2**32))
        out=[]
        for tr,cal in cv.split(np.zeros(len(ids)),labels,patients):
            if len(set(labels[tr]))<2 or len(set(labels[cal]))<2:break
            out.append(([ids[j] for j in tr],[ids[j] for j in cal]))
        if len(out)==n:return out
    raise ValueError('could not construct donor-disjoint folds with both sources in train/calibration')

def train_joint_reference(manifest_path,output,fasta_path,wps_path=None,gc_column=4,
    wps_center_column=7,wps_edge_low=63,wps_edge_high=103,max_fragments=10000,folds=3,
    score_bins=64,seed=42,target_manifest=None,cached=None):
    if max_fragments<100 or folds<2 or not 8<=score_bins<=256:raise ValueError('require max-fragments>=100, folds>=2, score-bins 8..256')
    output=Path(output)
    if output.exists():raise ValueError('joint reference output exists; choose a new directory')
    rows=read_manifest(manifest_path) if cached is None else cached[0]
    if any(float(r['spike_fraction'])!=0 for r in rows):raise ValueError('joint reference training requires unspiked reference samples')
    if any(r['role'] not in {'maternal_reference','embryo_reference','blank_reference'} for r in rows):raise ValueError('reference manifest cannot contain mixed samples')
    if any(not r['patient'] for r in rows):raise ValueError('unique donor IDs required')
    stages=sorted({r['stage'] for r in rows if r['role']=='embryo_reference'})
    known_patients={r['patient'] for r in rows if r['role']!='blank_reference'}
    if known_patients&{r['patient'] for r in rows if r['role']=='blank_reference'}:
        raise ValueError('blank reference donors must be distinct from known-source training donors')
    if not stages or not any(r['role']=='maternal_reference' for r in rows):raise ValueError('both maternal and embryo references required')
    if cached is not None:
        _,data,meta,spec=cached
    else:
        spec=FeatureSpec.create_continuous_gc(gc_column=gc_column,wps_path=wps_path,
            wps_center_column=wps_center_column,wps_edge_low=wps_edge_low,wps_edge_high=wps_edge_high).with_reference(fasta_path)
        encoder=_encoder(spec);data=[];meta=[]
        try:
            for r in rows:
                rng=np.random.default_rng(_seed(seed,r['sample']));reservoir=[];seen=0
                # Sample eligible BED records BEFORE expensive sequence annotation.
                for fields,start,end in bed_fragments(r['bed']):
                    if not is_autosome(fields[0]) or not 1<=end-start<600:continue
                    try:encoder._encode_base(fields[0],start,end,fields)
                    except IneligibleFragment:continue
                    seen+=1;record=(fields,start,end)
                    if len(reservoir)<max_fragments:reservoir.append(record)
                    else:
                        j=int(rng.integers(seen))
                        if j<max_fragments:reservoir[j]=record
                n=min(max_fragments,seen)
                if n<100:raise ValueError(f"{r['sample']}: fewer than 100 eligible fragments")
                sampled,valid=_matrix(reservoir,encoder)
                if len(valid)!=n:raise ValueError('sampled reference eligibility changed')
                data.append(sampled);meta.append(dict(sample=r['sample'],role=r['role'],stage=r['stage'],patient=r['patient'],batch=r['batch'],n=n,bed_sha256=sha256(r['bed'])))
        finally:encoder.fasta.close()
    refpatients={r['patient'] for r in rows}
    target_meta=read_manifest(target_manifest) if target_manifest is not None else None
    patients_by_stage={stage:sorted({r['patient'] for r in rows if r['role']!='embryo_reference' or r['stage']==stage}) for stage in stages}
    output.mkdir(parents=True);components=[];cv_metrics=[]
    for stage in stages:
        relevant=set(patients_by_stage[stage])
        exclusions=sorted(relevant if target_meta is None else relevant&{r['patient'] for r in target_meta if r['stage']==stage})
        for excluded in ['',*exclusions]:
            ids=[i for i,r in enumerate(meta) if r['patient']!=excluded and (r['role']=='maternal_reference' or r['role']=='embryo_reference' and r['stage']==stage)]
            blanks=[i for i,r in enumerate(meta) if r['role']=='blank_reference' and r['patient']!=excluded]
            for fold,(tr,cal) in enumerate(_folds(meta,ids,folds,_seed(seed,stage,excluded)),1):
                x=np.concatenate([data[i] for i in tr]);y=np.concatenate([np.full(meta[i]['n'],int(meta[i]['role']=='maternal_reference')) for i in tr])
                payload=fit_joint(x,y,_weights(meta,tr),seed=_seed(seed,stage,excluded,fold));scorer=JointScorer(payload)
                held=cal+blanks;hist=[];held_scores=[]
                for i in held:
                    scores=scorer.predict(data[i]);held_scores.append(scores)
                    code=np.minimum((scores*score_bins).astype(int),score_bins-1)
                    hist.append(np.bincount(code,minlength=score_bins).tolist())
                name=f'component_{len(components):04d}.json'
                from sklearn.metrics import roc_auc_score
                yy=np.concatenate([np.full(meta[i]['n'],int(meta[i]['role']=='maternal_reference')) for i in cal])
                auc=float(roc_auc_score(yy,np.concatenate(held_scores[:len(cal)]),sample_weight=_weights(meta,cal)))
                cv_metrics.append(dict(component=name,stage=stage,excluded_patient=excluded,fold=fold,
                    heldout_reference_AUROC=auc,training_donors=len({meta[i]['patient'] for i in tr}),
                    maternal_calibration_donors=len({meta[i]['patient'] for i in cal if meta[i]['role']=='maternal_reference'}),
                    embryo_calibration_donors=len({meta[i]['patient'] for i in cal if meta[i]['role']=='embryo_reference'})))
                write_json(output/name,dict(scorer=payload,reference_counts=hist,reference_meta=[meta[i] for i in held]))
                components.append(dict(stage=stage,excluded_patient=excluded,fold=fold,file=name,sha256=sha256(output/name),
                    train_patients=sorted({meta[i]['patient'] for i in tr}),calibration_patients=sorted({meta[i]['patient'] for i in cal})))
                print(f'[joint] {stage} exclusion={excluded or "population"} fold={fold}',flush=True)
    contract=dict(features=['exact_length','GC_category','WPS_edge_hits']+[f'triplet{j}_end{s}' for j in range(6) for s in range(2)],
        sequence_window_offsets=list(range(-4,4)),right_end_orientation='reverse complement',
        triplet_starts=[-4,-3,-2,-1,0,1],symmetry='average predictions under endpoint exchange',
        classifier='ONE joint 15-feature HGB; no sequence-only intermediate classifier',
        likelihood='ONE calibrated joint score distribution; no extra length likelihood')
    model=dict(model_type='secm_joint_crossfit_reference',version='0.11.3',revision=REVISION,base_feature_spec=spec.to_dict(),joint_feature_contract=contract,
        score_bins=score_bins,max_fragments_per_reference=max_fragments,seed=seed,stages=stages,
        reference_patients=sorted(refpatients),reference_patients_by_stage=patients_by_stage,reference_meta=meta,components=components,
        likelihood='ONE joint classifier score view; no independent length/GC/WPS/sequence likelihood',
        ensemble='equal cut average of component posteriors; never multiply correlated folds',
        limitation='HGB and score bins remain piecewise; no guarantee of smooth reconstructed length profiles; validate true-label spike-ins')
    write_json(output/'joint_reference.json',model)
    write_tsv(output/'reference_manifest.tsv',list(rows[0]),([r[k] for k in rows[0]] for r in rows))
    write_tsv(output/'reference_crossfit_metrics.tsv',list(cv_metrics[0]),([r[k] for k in cv_metrics[0]] for r in cv_metrics))
    return model

def _sample_summary(grid,mass,col):
    order=np.argsort(grid[:,col]);x=grid[order,col];p=mass[order];c=np.cumsum(p)
    return float(mass@grid[:,col]),float(x[min(np.searchsorted(c,.025),len(x)-1)]),float(x[min(np.searchsorted(c,.975),len(x)-1)])

def infer_joint(manifest_path,model_directory,output,reference_draws=64,grid_points=1001,
    effective_n=10000,prior_strength=1.,prior_a=1.,prior_b=1.,unknown_component='off',
    prior_unknown=1.,simplex_resolution=50,workers=1,seed=42):
    root=Path(model_directory);model=json.loads((root/'joint_reference.json').read_text())
    if model.get('model_type')!='secm_joint_crossfit_reference':raise ValueError('not a joint crossfit reference')
    if unknown_component not in {'off','reference','auto'}:raise ValueError('joint supports unknown off/reference/auto; residual and batch models are not silently reused')
    if reference_draws<32 or grid_points<201 or workers<1 or min(prior_strength,prior_a,prior_b,prior_unknown)<=0:
        raise ValueError('reference-draws>=32, grid-points>=201, workers>=1 and positive priors required')
    if effective_n is not None and (not np.isfinite(effective_n) or effective_n<=0):raise ValueError('effective-n must be finite and positive')
    output=Path(output)
    if output.exists():raise ValueError('joint inference output exists; choose a new directory')
    rows=read_manifest(manifest_path)
    if any(r['role']!='mixed' or float(r['spike_fraction'])!=0 for r in rows):raise ValueError('joint pilot requires mixed samples with spike_fraction=0; known-spike joint fitting is not implemented')
    for r in rows:
        if any(c in r['sample'] for c in ['/','\\']) or r['sample'] in {'.','..'}:raise ValueError('unsafe sample name')
    spec=FeatureSpec.from_dict(model['base_feature_spec']);encoder=_encoder(spec)
    output.mkdir(parents=True);(output/'fragment_weights').mkdir()
    manifest=[];counts=[];summaries=[];sample_means=[];weight_files={};group_posts=[]
    try:
        for row in rows:
            before=sha256(row['bed']);excluded=row['patient'] if row['patient'] in model['reference_patients_by_stage'].get(row['stage'],[]) else ''
            selected=[c for c in model['components'] if c['stage']==row['stage'] and c['excluded_patient']==excluded]
            if not selected:raise ValueError(f"{row['sample']}: stage/leave-patient-out reference not frozen; rebuild with this target manifest")
            features=[];indices=[]
            for x,j in _iter_features(row['bed'],encoder):features.append(x);indices.append(j)
            if not features:raise ValueError('no eligible target fragments')
            x=np.concatenate(features);index=np.concatenate(indices);weights=np.zeros((len(x),3));post=None;tv=[];component_rows=[]
            for ci,c in enumerate(selected):
                path=root/c['file']
                if sha256(path)!=c['sha256']:raise ValueError('joint component changed')
                obj=json.loads(path.read_text());rm=obj['reference_meta'];rc=np.array(obj['reference_counts'],float)
                if excluded and (excluded in c['train_patients'] or excluded in c['calibration_patients']):raise ValueError('target patient leakage')
                if set(c['train_patients'])&set(c['calibration_patients']):raise ValueError('training/calibration donor leakage')
                score=JointScorer(obj['scorer']).predict(x);code=np.minimum((score*model['score_bins']).astype(int),model['score_bins']-1)
                target=np.bincount(code,minlength=model['score_bins'])
                ids=[[i for i,r in enumerate(rm) if r['role']==role] for role in ['maternal_reference','embryo_reference','blank_reference']]
                use_u=bool(ids[2]) and unknown_component in {'auto','reference'}
                if unknown_component=='reference' and not use_u:raise ValueError('no blank reference in joint component')
                alpha=[];draws=[]
                for k,ii in enumerate(ids[:3 if use_u else 2]):
                    alpha.append(dirichlet_parameters(rc[ii],prior_strength))
                    draws.append(hierarchical_reference_draws(rc[ii],[rm[i]['patient'] for i in ii],reference_draws,prior_strength,False,_seed(seed,row['sample'],ci,k)))
                result=infer_group(target[None,:],np.array([0.]),alpha[0],alpha[1],reference_draws=reference_draws,
                    grid_points=grid_points,prior_a=prior_a,prior_b=prior_b,prior_unknown=prior_unknown,
                    effective_n=effective_n,likelihood='multinomial',reference_coupling='cut',workers=workers,
                    maternal_profile_draws=draws[0],embryo_profile_draws=draws[1],
                    unknown_alpha=alpha[2] if use_u else None,unknown_profile_draws=draws[2] if use_u else None,
                    simplex_resolution=simplex_resolution)
                if post is None:grid=result.composition_grid;post=np.zeros_like(result.composition_mass)
                if not np.array_equal(grid,result.composition_grid):raise ValueError('component simplex grids differ')
                post+=result.composition_mass/len(selected)
                for k,p in enumerate([result.maternal_feature_probability,result.embryo_feature_probability,result.unknown_feature_probability]):weights[:,k]+=p[0,code]/len(selected)
                tv.append(total_variation(target/target.sum(),result.posterior_predictive_mean[0]))
                component_rows.append(dict(sample=row['sample'],component=c['file'],fold=c['fold'],maternal_mean=result.mean,reference_draw_ess=result.reference_draw_ess))
            if sha256(row['bed'])!=before:raise ValueError('target BED changed during scoring')
            if not np.isfinite(weights).all() or not np.allclose(weights.sum(1),1,atol=1e-8):raise ValueError('invalid averaged fragment probabilities')
            filename=f"fragment_weights/{row['sample']}.npz"
            np.savez_compressed(output/filename,row_indices=index,probabilities=weights)
            weight_files[row['sample']]=dict(file=filename,bed_sha256=before,n=len(x),file_sha256=sha256(output/filename))
            manifest.append(dict(row,bed_sha256=before));counts.append([len(x)])
            means=[_sample_summary(grid,post,k) for k in range(3)]
            sample_means.append([m[0] for m in means])
            summary=dict(sample=row['sample'],stage=row['stage'],patient=row['patient'],batch=row['batch'],n_fragments=len(x),
                base_id=row['base_id'],eligible_fragments=len(x),known_spike_fraction=0.,
                maternal_reference_mode='donor_crossfit_score_reference',unknown_reference_mode='blank_reference' if use_u else 'off',
                embryo_reference_decontamination='off',
                joint_components=len(selected),posterior_predictive_tv=float(np.mean(tv)),batch_model='off_joint_score',
                excluded_reference_patient=excluded,model_revision=REVISION)
            for k,name in enumerate(['maternal','embryo','unknown']):
                summary[f'total_{name}_mean']=means[k][0];summary[f'base_{name}_mean']=means[k][0]
                summary[f'total_{name}_lower']=means[k][1];summary[f'total_{name}_upper']=means[k][2]
                summary[f'base_{name}_ci_low']=means[k][1];summary[f'base_{name}_ci_high']=means[k][2]
                summary[f'total_{name}_ci_low']=means[k][1];summary[f'total_{name}_ci_high']=means[k][2]
            summary.update(base_ci_low=means[0][1],base_ci_high=means[0][2],total_ci_low=means[0][1],total_ci_high=means[0][2])
            summaries.append(summary)
            group_posts.extend([row['sample'],*g,p] for g,p in zip(grid,post))
            write_tsv(output/f"{row['sample']}_component_diagnostics.tsv",list(component_rows[0]),([r[k] for k in component_rows[0]] for r in component_rows))
            print(f"[joint] inferred {row['sample']}: {len(x)} fragments, {len(selected)} components",flush=True)
    finally:encoder.fasta.close()
    # Reconstruction adapter only: one placeholder category is NOT the source model.
    # Per-fragment files above are authoritative; separate must never use these means as weights.
    reconstruction_spec=FeatureSpec.create([1],0).with_reference(spec.fasta)
    bundle=output/'reconstruction_bundle';save_bundle(bundle,counts,manifest,reconstruction_spec.to_dict(),[])
    (bundle/'README.txt').write_text('Reconstruction adapter only. One placeholder count category is NOT the joint feature model. Authoritative per-fragment probabilities are in ../fragment_weights/*.npz; separate verifies row alignment and hashes.\n',encoding='utf-8')
    mean=np.array(sample_means)
    np.savez_compressed(output/'source_weights.npz',samples=np.array([r['sample'] for r in manifest]),maternal=mean[:,0,None],embryo=mean[:,1,None],unknown=mean[:,2,None])
    write_json(output/'model.json',dict(model_type='secm_joint_crossfit_inference',version='0.11.3',revision=REVISION,
        source_weights_are_sample_means_only=True,joint_fragment_weights=weight_files,
        joint_reference_sha256=sha256(root/'joint_reference.json'),joint_reference=str(root.resolve()),
        joint_feature_contract=model['joint_feature_contract'],score_bins=model['score_bins'],
        bundle_hashes={n:sha256(bundle/n) for n in ['counts.npz','manifest.tsv','features.json']},
        settings=dict(reference_draws=reference_draws,grid_points=grid_points,effective_n=effective_n,unknown_component=unknown_component,
            prior_strength=prior_strength,prior_a=prior_a,prior_b=prior_b,prior_unknown=prior_unknown,
            simplex_resolution=simplex_resolution,workers=workers,seed=seed,
            reference_coupling='cut',model_averaging='equal posterior mixture, not likelihood multiplication',
            Gaussian_length_smoothing=False,extra_length_likelihood=False),
        warning='Joint score bins and HGB are piecewise; biological source calibration and smooth length reconstruction are not established.'))
    write_tsv(output/'maternal_summary.tsv',list(summaries[0]),([r[k] for k in summaries[0]] for r in summaries))
    write_tsv(output/'composition_posterior.tsv',['sample','maternal_fraction','embryo_fraction','unknown_fraction','posterior_mass'],group_posts)
    return summaries
