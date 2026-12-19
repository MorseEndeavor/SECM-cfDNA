"""Five-step, immutable joint-feature workflow using the established inference engine.

Each donor-crossfit encoder has its own calibrated integer score-count bank.
All original inference modules run within each encoder; correlated encoders are
combined by an equal mixture of posteriors, never by multiplying likelihoods.
"""
from pathlib import Path
from dataclasses import replace
import csv
import json
import time
import numpy as np

from .io import read_manifest, sha256, write_json, write_tsv, save_bundle, load_bundle
from .features import FeatureSpec, bed_fragments, is_autosome, IneligibleFragment
from .joint_pipeline import _encoder, _matrix, _iter_features, _seed, _sample_summary
from .joint_scorer import JointScorer
from .version import MODEL_REVISION


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _rows(path):
    with Path(path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def _table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    write_tsv(path, fields, ([row.get(k, '') for k in fields] for row in rows))


def _fresh(path):
    path = Path(path)
    if path.exists():
        raise ValueError(f'output already exists: {path}; choose a new directory')
    path.mkdir(parents=True)
    return path


def _safe_name(name):
    if not name or name in {'.', '..'} or any(c in name for c in '/\\:'):
        raise ValueError(f'unsafe sample name: {name}')


def extract_joint(manifest, output, fasta, wps_peaks=None, gc_column=4,
                  wps_center_column=7, wps_edge_low=63, wps_edge_high=103,
                  max_fragments=10000, seed=42, wps_reference_status='exploratory'):
    """Cache raw joint inputs, without supervised fitting or hidden reference reads.

    Reference libraries use reproducible reservoir sampling. Mixed libraries keep
    every eligible fragment. The root single-count bundle is a reconstruction
    adapter, explicitly tagged, and cannot be passed to categorical inference.
    """
    if not fasta or max_fragments < 100:
        raise ValueError('joint extraction requires --fasta and max-fragments >=100')
    rows = read_manifest(manifest)
    for row in rows:
        _safe_name(row['sample'])
    spec = FeatureSpec.create_continuous_gc(gc_column=gc_column, wps_path=wps_peaks,
        wps_center_column=wps_center_column, wps_edge_low=wps_edge_low,
        wps_edge_high=wps_edge_high)
    spec = replace(spec.with_reference(str(Path(fasta).resolve())),
                   wps_reference_status=wps_reference_status)
    encoder = _encoder(spec)
    out = _fresh(output)
    records = {}; counts = []; qc = []; saved = []
    try:
        for row in rows:
            before = sha256(row['bed'])
            rng = np.random.default_rng(_seed(seed, row['sample']))
            if row['role'] == 'mixed':
                arrays = list(_iter_features(row['bed'], encoder))
                if not arrays:
                    raise ValueError(f"{row['sample']}: no eligible fragments")
                x = np.concatenate([a for a, _ in arrays])
                index = np.concatenate([i for _, i in arrays]); seen = len(x)
            else:
                reservoir = []; seen = 0
                for index_bed, (fields, a, b) in enumerate(bed_fragments(row['bed'])):
                    if not is_autosome(fields[0]) or not 1 <= b-a < 600:
                        continue
                    try:
                        encoder._encode_base(fields[0], a, b, fields)
                    except IneligibleFragment:
                        continue
                    seen += 1
                    record = (index_bed, (fields, a, b))
                    if len(reservoir) < max_fragments:
                        reservoir.append(record)
                    else:
                        j = int(rng.integers(seen))
                        if j < max_fragments:
                            reservoir[j] = record
                reservoir.sort(key=lambda pair: pair[0])
                x, valid = _matrix([rec for _, rec in reservoir], encoder)
                index = np.array([i for i, _ in reservoir], dtype=np.int64)[valid]
                if len(x) < 100:
                    raise ValueError(f"{row['sample']}: fewer than 100 eligible reference fragments")
            if sha256(row['bed']) != before:
                raise ValueError('BED changed during extraction')
            file = f"raw/{row['sample']}.npz"
            (out/'raw').mkdir(exist_ok=True)
            np.savez_compressed(out/file, features=x, row_indices=index)
            records[row['sample']] = dict(file=file, sha256=sha256(out/file),
                cached_fragments=len(x), eligible_fragments=seen, bed_sha256=before)
            counts.append([seen]); saved.append(dict(row, bed_sha256=before))
            qc.append([row['sample'], '', seen, '', ''])
            print(f"[extract joint] {row['sample']}: {len(x)}/{seen} cached", flush=True)
    finally:
        encoder.fasta.close()
    adapter = FeatureSpec.create([1], 0).with_reference(spec.fasta)
    save_bundle(out, counts, saved, adapter.to_dict(), qc)
    write_json(out/'joint_raw.json', dict(schema=1, kind='joint_raw', revision=MODEL_REVISION,
        base_feature_spec=spec.to_dict(), max_fragments=max_fragments, seed=seed, records=records,
        adapter_warning='counts.npz is total eligible depth only; train-reference uses raw/*.npz'))
    return records


def _cached_reference(bundle):
    root = Path(bundle); doc = _json(root/'joint_raw.json')
    rows = _rows(root/'manifest.tsv'); data = []; meta = []
    if any(r['role'] == 'mixed' for r in rows):
        raise ValueError('train-reference requires reference-only extract bundle')
    for row in rows:
        item = doc['records'][row['sample']]; path = root/item['file']
        if sha256(path) != item['sha256']:
            raise ValueError('raw feature cache changed after extraction')
        with np.load(path, allow_pickle=False) as z:
            x = z['features']
        if x.shape != (item['cached_fragments'], 15) or not np.isfinite(x).all():
            raise ValueError('invalid cached joint feature matrix')
        data.append(x); meta.append(dict(row, n=len(x)))
    return rows, data, meta, FeatureSpec.from_dict(doc['base_feature_spec'])


def train_joint_bundle(bundle, output, prior_strength=1., equal_library_weight=False,
                       folds=3, score_bins=64, seed=42, target_manifest=None):
    from .joint_pipeline import train_joint_reference
    if not np.isfinite(prior_strength) or prior_strength <= 0:
        raise ValueError('prior-strength must be finite and positive')
    rows, data, meta, spec = _cached_reference(bundle)
    root = Path(bundle); doc = _json(root/'joint_raw.json')
    model = train_joint_reference(root/'manifest.tsv', output, spec.fasta, spec.wps_path,
        gc_column=spec.gc_column, wps_center_column=spec.wps_center_column,
        wps_edge_low=spec.wps_edge_low, wps_edge_high=spec.wps_edge_high,
        max_fragments=doc['max_fragments'], folds=folds, score_bins=score_bins,
        seed=seed, target_manifest=target_manifest, cached=(rows, data, meta, spec))
    model['workflow'] = 'extract/train-reference/transform/infer/separate'
    model['training_settings'] = dict(prior_strength=prior_strength,
                                     equal_library_weight=equal_library_weight)
    model['training_bundle_hashes'] = {n: sha256(root/n) for n in
                                      ['joint_raw.json', 'manifest.tsv', 'features.json']}
    original = {r['sample']: r for r in rows}
    raw_by_sample = {r['sample']: x for r, x in zip(rows, data)}
    score_spec = replace(FeatureSpec.create([1], 0),
        feature_profile='joint_score', labels=tuple(f'JOINT_SCORE{i:03d}' for i in range(score_bins)))
    for c in model['components']:
        obj = _json(Path(output)/c['file'])
        obj['reference_meta'] = [dict(original[r['sample']], n=r['n']) for r in obj['reference_meta']]
        # A known maternal library from the target donor can be an explicit
        # paired source reference, while remaining excluded from classifier
        # fitting. It is stored separately from donor-held-out calibration and
        # only used by auto/paired matching, never by population matching.
        paired = [r for r in rows if r['role']=='maternal_reference' and r['patient']==c['excluded_patient']]
        scorer = JointScorer(obj['scorer'])
        obj['paired_maternal_meta'] = [dict(r,n=len(raw_by_sample[r['sample']])) for r in paired]
        obj['paired_maternal_counts'] = [np.bincount(np.minimum(
            (scorer.predict(raw_by_sample[r['sample']])*score_bins).astype(int),score_bins-1),
            minlength=score_bins).tolist() for r in paired]
        write_json(Path(output)/c['file'], obj); c['sha256'] = sha256(Path(output)/c['file'])
        bank = Path(output)/'calibration_bundles'/Path(c['file']).stem
        save_bundle(bank, obj['reference_counts'], obj['reference_meta'], score_spec.to_dict(), [])
    model['score_feature_spec'] = score_spec.to_dict()
    write_json(Path(output)/'joint_reference.json', model)
    write_json(Path(output)/'reference_model.json', dict(model_type='secm_joint_crossfit_reference',
        version='0.11.3', revision=MODEL_REVISION, workflow=model['workflow'],
        primary='joint_reference.json', sha256=sha256(Path(output)/'joint_reference.json')))
    return model


def _selection(model, row):
    excluded = row['patient'] if row['patient'] in model['reference_patients_by_stage'].get(row['stage'], []) else ''
    selected = [c for c in model['components'] if c['stage'] == row['stage'] and c['excluded_patient'] == excluded]
    if not selected:
        raise ValueError(f"{row['sample']}: missing stage or patient-excluded view; retrain reference without --target-manifest or include this patient")
    return selected


def _relocate(spec, fasta=None, wps=None):
    if fasta:
        if sha256(str(fasta)+'.fai') != spec.fasta_fai_sha256:
            raise ValueError('relocated FASTA index differs')
        spec = replace(spec, fasta=str(Path(fasta).resolve()))
    if wps:
        if not spec.wps_path or sha256(wps) != spec.wps_sha256:
            raise ValueError('relocated WPS reference differs')
        spec = replace(spec, wps_path=str(Path(wps).resolve()))
    return spec


def transform_joint(manifest, model_directory, output, fasta_path=None, feature_wps_peaks=None,
                    tree_backend='auto', batch_size=32768):
    if batch_size<1:raise ValueError('batch-size must be positive')
    started=time.perf_counter()
    root = Path(model_directory); model = _json(root/'joint_reference.json')
    rows = read_manifest(manifest)
    if any(r['role'] != 'mixed' for r in rows):
        raise ValueError('joint transform expects mixed samples only')
    for row in rows:
        _safe_name(row['sample']); _selection(model, row)
    spec = _relocate(FeatureSpec.from_dict(model['base_feature_spec']), fasta_path, feature_wps_peaks)
    encoder = _encoder(spec); out = _fresh(output)
    records = {}; saved = []; counts = []; qc = []; timings=[]
    # Population and patient-excluded encoders are immutable. Reuse parsed and
    # verified models across libraries, with bounded retention for large banks.
    from functools import lru_cache
    @lru_cache(maxsize=32)
    def load_scorer(file,expected):
        if sha256(root/file)!=expected:raise ValueError('reference component changed')
        return JointScorer(_json(root/file)['scorer'],backend=tree_backend)
    try:
        for row in rows:
            sample_started=time.perf_counter()
            before = sha256(row['bed']); selected = _selection(model, row)
            scorers = []
            for c in selected:
                scorers.append(load_scorer(c['file'],c['sha256']))
            indices = []; code_blocks = [[] for _ in selected]
            for x, index in _iter_features(row['bed'], encoder,batch_size=batch_size):
                indices.append(index)
                for blocks, scorer in zip(code_blocks, scorers):
                    code = np.minimum((scorer.predict(x)*model['score_bins']).astype(int), model['score_bins']-1)
                    blocks.append(code.astype(np.uint16))
            if not indices:
                raise ValueError(f"{row['sample']}: no eligible fragments")
            if sha256(row['bed']) != before:
                raise ValueError('BED changed during transform')
            index = np.concatenate(indices); codes = np.array([np.concatenate(b) for b in code_blocks])
            (out/'scores').mkdir(exist_ok=True); file = f"scores/{row['sample']}.npz"
            np.savez_compressed(out/file, row_indices=index, codes=codes)
            records[row['sample']] = dict(file=file, sha256=sha256(out/file),
                components=[c['file'] for c in selected], n=len(index), bed_sha256=before)
            counts.append([len(index)]); saved.append(dict(row, bed_sha256=before))
            qc.append([row['sample'], '', len(index), '', ''])
            timings.append(dict(sample=row['sample'],fragments=len(index),
                elapsed_seconds=time.perf_counter()-sample_started,
                tree_backends=','.join(sorted({s.backend for s in scorers})),
                fallback_reasons=';'.join(sorted({s.fallback_reason for s in scorers if s.fallback_reason})),
                batch_size=batch_size))
            print(f"[transform joint] {row['sample']}: {len(index)} fragments", flush=True)
    finally:
        encoder.fasta.close()
    save_bundle(out, counts, saved, FeatureSpec.create([1], 0).with_reference(spec.fasta).to_dict(), qc)
    write_json(out/'joint_transform.json', dict(schema=1, kind='joint_transform', revision=MODEL_REVISION,
        reference_sha256=sha256(root/'joint_reference.json'), records=records,
        adapter_warning='root counts are reconstruction totals; infer uses frozen component score histograms'))
    _table(out/'transform_timings.tsv',timings)
    write_json(out/'transform_execution.json',dict(elapsed_seconds=time.perf_counter()-started,
        batch_size=batch_size,requested_backend=tree_backend,model_cache_hits=load_scorer.cache_info().hits))
    return records


def infer_joint_bundle(bundle, reference_model_directory, output, **settings):
    from .inference import _infer_targets
    import inspect
    task_workers=int(settings.pop('task_workers',1))
    if task_workers<1:raise ValueError('task-workers must be positive')
    started=time.perf_counter()
    defaults = {name: parameter.default for name, parameter in inspect.signature(_infer_targets).parameters.items()
                if parameter.default is not inspect.Parameter.empty and name != 'reference_model'}
    defaults.update(batch_model='shared', unknown_component='off')
    defaults.update(settings)
    settings = defaults
    root = Path(reference_model_directory); model = _json(root/'joint_reference.json')
    bundle = Path(bundle); link = _json(bundle/'joint_transform.json')
    if link['reference_sha256'] != sha256(root/'joint_reference.json'):
        raise ValueError('target features were transformed for another reference model')
    manifest, totals, adapter_spec = load_bundle(bundle)
    out = Path(output)
    if out.exists() and not settings.get('resume', False):
        raise ValueError('inference output exists; use --resume for identical inputs/settings or a new directory')
    out.mkdir(parents=True, exist_ok=True)
    defaults = model['training_settings']
    for name in ['prior_strength', 'equal_library_weight']:
        if settings.get(name) is None:
            settings[name] = defaults[name]
    identity = dict(reference=link['reference_sha256'],
        bundle={n: sha256(bundle/n) for n in ['joint_transform.json', 'manifest.tsv', 'counts.npz', 'features.json']},
        settings={k: v for k, v in settings.items() if k not in {'resume', 'workers'}})
    identity_path = out/'run_identity.json'
    if identity_path.exists() and _json(identity_path) != identity:
        raise ValueError('resume inputs/settings differ; choose a new output directory')
    write_json(identity_path, identity)
    cache = {}; selections = {}; probabilities = {}; sample_rows = {}; group_components = {}; diag_tables = {}
    (out/'working_arrays').mkdir(exist_ok=True)
    for row in manifest:
        item = link['records'][row['sample']]; path = bundle/item['file']
        if sha256(path) != item['sha256'] or item['bed_sha256'] != row['bed_sha256']:
            raise ValueError('transformed score cache or BED identity changed')
        with np.load(path, allow_pickle=False) as z:
            index = z['row_indices']; codes = z['codes']
        if index.shape != (item['n'],) or codes.shape != (len(item['components']), len(index)) or not np.all(np.diff(index)>0):
            raise ValueError('invalid transformed row alignment')
        if codes.size and (codes.min()<0 or codes.max()>=model['score_bins']):
            raise ValueError('score category outside frozen vocabulary')
        selected = _selection(model, row)
        if item['components'] != [c['file'] for c in selected]:
            raise ValueError('component selection differs from transform')
        cache[row['sample']] = (index, codes)
        selections[row['sample']] = item['components']
        # Disk-backed accumulation keeps hundreds of low-input libraries from
        # allocating all N_fragments x 3 float64 matrices in RAM at once.
        probabilities[row['sample']] = np.lib.format.open_memmap(
            out/'working_arrays'/f"{row['sample']}.npy", mode='w+', dtype=np.float64, shape=(len(index),3))
        probabilities[row['sample']][:] = 0
        sample_rows[row['sample']] = []
    # A base must stay in one stage/patient/view, and known in-silico reuse is
    # rejected by the established engine's independent_library check.
    group_meta = {}
    for row in manifest:
        key = (row['stage'], row['patient'], row['batch'], tuple(selections[row['sample']]))
        if row['base_id'] in group_meta and group_meta[row['base_id']] != key:
            raise ValueError('base_id must share stage, patient, batch and encoder view')
        group_meta[row['base_id']] = key
    jobs=[];planned=[]
    for c in model['components']:
        rows = [r for r in manifest if c['file'] in selections[r['sample']]]
        if not rows:
            continue
        if sha256(root/c['file']) != c['sha256']:
            raise ValueError('reference component changed')
        obj = _json(root/c['file'])
        if set(c['train_patients']) & set(c['calibration_patients']):
            raise ValueError('training/calibration patient leakage')
        if c['excluded_patient'] and c['excluded_patient'] in c['train_patients'] + c['calibration_patients']:
            raise ValueError('target patient leakage')
        counts = []
        for row in rows:
            _, code = cache[row['sample']]; j = selections[row['sample']].index(c['file'])
            counts.append(np.bincount(code[j], minlength=model['score_bins']))
        counts = np.array(counts)
        component_out = out/'components'/Path(c['file']).stem
        component_bundle = out/'component_bundles'/Path(c['file']).stem
        save_bundle(component_bundle, counts, rows, model['score_feature_spec'], [])
        reference_meta=list(obj['reference_meta']);reference_counts=list(obj['reference_counts'])
        if settings['matching'] in {'auto','paired','patient'}:
            if any(r['patient'] in c['train_patients'] for r in obj.get('paired_maternal_meta',[])):
                raise ValueError('paired maternal donor was used to train the target encoder')
            reference_meta+=obj.get('paired_maternal_meta',[])
            reference_counts+=obj.get('paired_maternal_counts',[])
        jobs.append(dict(bundle=component_bundle,output=component_out,manifest=rows,counts=counts,
            spec=model['score_feature_spec'],reference_manifest=reference_meta,
            reference_counts=np.array(reference_counts,dtype=np.int64),
            options=dict(settings,reference_model=dict(joint_reference=link['reference_sha256'],component=c['sha256']))))
        planned.append((c,rows,component_out))
    if task_workers==1 or len(jobs)<2:
        task_timings=[_run_component_job(job) for job in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=min(task_workers,len(jobs)),mp_context=mp.get_context('spawn')) as pool:
            task_timings=list(pool.map(_run_component_job,jobs))
    # Only the parent reduces weights, in frozen model order. No concurrent
    # writes to a sample's memmap and no changed residual-reference cohort.
    for c,rows,component_out in planned:
        summary = {r['sample']: r for r in _rows(component_out/'maternal_summary.tsv')}
        with np.load(component_out/'source_weights.npz', allow_pickle=False) as z:
            wi = {str(s): i for i, s in enumerate(z['samples'])}
            for row in rows:
                sample = row['sample']; j = selections[sample].index(c['file']); code = cache[sample][1][j]
                for k, name in enumerate(['maternal', 'embryo', 'unknown']):
                    probabilities[sample][:, k] += z[name][wi[sample], code]/len(selections[sample])
                sample_rows[sample].append(dict(summary[sample], component=c['file']))
        component_posts = {}
        for p in _rows(component_out/'base_composition_posterior.tsv'):
            component_posts.setdefault(p['base_id'], []).append([float(p[k]) for k in
                ['base_maternal_fraction', 'base_embryo_fraction', 'base_unknown_fraction', 'posterior_mass']])
        for base, values in component_posts.items():
            group_components.setdefault(base, []).append(np.array(values))
        for filename in ['batch_effects.tsv', 'shared_batch_effects.tsv', 'embryo_reference_contamination.tsv', 'timings.tsv']:
            path = component_out/filename
            if path.exists():
                diag_tables.setdefault(filename, []).extend(dict(r, component=c['file']) for r in _rows(path))
    posteriors = {}; posterior_rows = []
    for base, parts in group_components.items():
        # Different components can enable different unknown modes under auto.
        # Union the supports, then average probabilities without interpolating.
        masses = {}
        for part in parts:
            for point in part:
                key = tuple(point[:3])
                masses[key] = masses.get(key, 0.) + point[3]/len(parts)
        grid = np.array(sorted(masses)); mass = np.array([masses[tuple(p)] for p in grid])
        mass /= mass.sum(); posteriors[base] = (grid, mass)
        posterior_rows.extend([base, *p, w] for p, w in zip(grid, mass))
    summaries = []; mean_weights = []; files = {}
    (out/'fragment_weights').mkdir(exist_ok=True)
    for row in manifest:
        sample = row['sample']; grid, mass = posteriors[row['base_id']]
        parts = sample_rows[sample]; summary = dict(parts[0]); summary.pop('component', None)
        spike = float(row['spike_fraction']); total_grid = grid*(1-spike); total_grid[:,0] += spike
        for k, source in enumerate(['maternal', 'embryo', 'unknown']):
            for prefix, points in [('base', grid), ('total', total_grid)]:
                mean, low, high = _sample_summary(points, mass, k)
                summary[f'{prefix}_{source}_mean'] = mean
                summary[f'{prefix}_{source}_ci_low'] = low; summary[f'{prefix}_{source}_ci_high'] = high
                if source == 'maternal':
                    summary[f'{prefix}_ci_low'] = low; summary[f'{prefix}_ci_high'] = high
                order = np.argsort(points[:,k]); median = points[order, k][np.searchsorted(np.cumsum(mass[order]), .5)]
                summary[f'{prefix}_{source}_median'] = float(median)
                if prefix == 'base' and source == 'maternal':
                    summary['base_median'] = float(median)
        # Every other numerical diagnostic is explicitly a component average.
        composition_keys = {k for k in summary if k.startswith(('base_', 'total_'))}
        for key in set(summary) - composition_keys - {'sample', 'stage', 'eligible_fragments', 'known_spike_fraction'}:
            try:
                vals = np.array([float(r[key]) for r in parts])
                if np.isfinite(vals).all():
                    summary[key] = float(vals.mean())
            except (ValueError, TypeError):
                pass
        for key in ['maternal_reference_mode', 'unknown_reference_mode', 'maternal_batch_mode',
                    'embryo_batch_mode', 'unknown_batch_mode']:
            summary[key] = ';'.join(sorted({r[key] for r in parts}))
        summary.update(patient=row['patient'], batch=row['batch'], model_revision=MODEL_REVISION,
            joint_components=len(parts), excluded_reference_patient=_selection(model, row)[0]['excluded_patient'],
            flags=';'.join(sorted({flag for r in parts for flag in r['flags'].split(';') if flag != 'none'})) or 'none')
        summaries.append(summary)
        p = probabilities[sample]
        if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1), 1, atol=1e-8):
            raise ValueError('invalid combined fragment responsibilities')
        file = f'fragment_weights/{sample}.npz'; index = cache[sample][0]
        np.savez_compressed(out/file, row_indices=index, probabilities=p)
        files[sample] = dict(file=file, n=len(index), file_sha256=sha256(out/file), bed_sha256=row['bed_sha256'])
        mean_weights.append(p.mean(0))
        _table(out/f'{sample}_component_diagnostics.tsv', parts)
    mean_weights = np.array(mean_weights)
    np.savez_compressed(out/'source_weights.npz', samples=np.array([r['sample'] for r in manifest]),
        maternal=mean_weights[:,0,None], embryo=mean_weights[:,1,None], unknown=mean_weights[:,2,None])
    _table(out/'maternal_summary.tsv', summaries)
    write_tsv(out/'base_composition_posterior.tsv', ['base_id', 'base_maternal_fraction',
        'base_embryo_fraction', 'base_unknown_fraction', 'posterior_mass'], posterior_rows)
    for filename, rows in diag_tables.items():
        _table(out/filename, rows)
    _table(out/'component_timings.tsv',task_timings)
    write_json(out/'inference_execution.json',dict(elapsed_seconds=time.perf_counter()-started,
        task_workers=task_workers,grid_workers=settings['workers'],components=len(jobs),
        deterministic_reduction='frozen component order in parent'))
    write_json(out/'model.json', dict(model_type='secm_joint_crossfit_inference', version='0.11.3',
        revision=MODEL_REVISION, workflow='extract/train-reference/transform/infer/separate',
        settings=settings, joint_fragment_weights=files, source_weights_are_sample_means_only=True,
        joint_feature_contract=model['joint_feature_contract'], joint_reference_sha256=link['reference_sha256'],
        score_bins=model['score_bins'], bundle_hashes={n: sha256(bundle/n) for n in ['counts.npz', 'manifest.tsv', 'features.json']},
        ensemble='equal mixture of component posteriors; not product of correlated likelihoods',
        diagnostic_space='joint classifier score; TV is not raw length/GC/WPS TV',
        fragment_probability_interpretation='conditional-mean allocation under DM; model posterior responsibility under multinomial',
        extra_length_likelihood=False, Gaussian_length_smoothing=False))
    return summaries


def _run_component_job(job):
    """A whole scoring view is the scheduling unit, including its residual pool."""
    from .inference import _infer_targets
    from threadpoolctl import threadpool_limits
    started=time.perf_counter()
    with threadpool_limits(limits=1):
        _infer_targets(job['bundle'],job['output'],job['manifest'],job['counts'],job['spec'],
            job['reference_manifest'],job['reference_counts'],**job['options'])
    return dict(component=Path(job['output']).name,samples=len(job['manifest']),
                elapsed_seconds=time.perf_counter()-started)


def audit_joint_references(bundle, model_directory, output, **settings):
    """Audit each population encoder's held-out calibration references.

    Outputs retain encoder identity; score profiles from different encoders are
    never treated as the same categories or pooled into a fictitious spectrum.
    """
    from .reference_decontamination import audit_reference_bundle
    root=Path(model_directory); model=_json(root/'joint_reference.json')
    for name, expected in model['training_bundle_hashes'].items():
        if sha256(Path(bundle)/name)!=expected:
            raise ValueError('audit bundle differs from reference training bundle')
    out=_fresh(output); combined=[]
    for c in model['components']:
        if c['excluded_patient']:
            continue
        if sha256(root/c['file'])!=c['sha256']:
            raise ValueError('reference component changed')
        bank=root/'calibration_bundles'/Path(c['file']).stem
        # Recreate from authoritative checksummed JSON instead of trusting a
        # separately edited bank directory.
        obj=_json(root/c['file'])
        local=out/'calibration_bundles'/Path(c['file']).stem
        save_bundle(local,obj['reference_counts'],obj['reference_meta'],model['score_feature_spec'],[])
        dest=out/'components'/Path(c['file']).stem
        audit_reference_bundle(local,dest,**settings)
        combined.extend(dict(r,component=c['file']) for r in _rows(dest/'embryo_reference_contamination.tsv'))
    _table(out/'embryo_reference_contamination.tsv',combined)
    write_json(out/'audit.json',dict(revision=MODEL_REVISION,reference_sha256=sha256(root/'joint_reference.json'),
        interpretation='Each reference audited in its donor-held-out population encoder. Profiles retained per encoder; not pooled. Diagnostic, not evidence of absolute purity.'))
    return combined
