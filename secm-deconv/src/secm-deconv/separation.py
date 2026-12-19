from __future__ import annotations

import bisect
import csv
import gzip
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .features import (FeatureEncoder, FeatureSpec, IndexedFasta, IneligibleFragment,
                       WPSCenterIndex, bed_fragments, is_autosome, reverse_complement)
from .io import load_bundle, sha256, write_json, write_tsv
from .reconstruction import Resources, Reconstruction, read_named
from .te_reconstruction import TEReference, TEReconstruction
from .continuous_length import describe as describe_continuous, is_continuous
from .features import encoded_bed_fragments,validate_cut_manifest


def _add(counter, key, source_probability):
    maternal, embryo, unknown = source_probability
    counter.setdefault(key, np.zeros(4))
    counter[key] += (1, maternal, embryo, unknown)


def _export(path, counter, keys):
    total = sum(counter.values(), np.zeros(4))
    rows = []
    for key in keys:
        count = counter.get(key, np.zeros(4))
        frequency = np.divide(count, total, out=np.zeros(4), where=total > 0)
        rows.append([key, *count, *frequency])
    write_tsv(path, ["feature", "observed_count", "maternal_expected", "embryo_expected",
              "unknown_expected", "observed_frequency", "maternal_frequency",
              "embryo_frequency", "unknown_frequency"], rows)


def _valid(sequence, length):
    return sequence is not None and len(sequence) == length and all(x in "ACGT" for x in sequence)


def _transitions(sequence, initial, arrays, order, weight):
    _add(initial, sequence[:order], weight)
    for position, counter in enumerate(arrays):
        _add(counter, sequence[position:position+order+1], weight)


def _transition_rows(initial, arrays, order):
    prefixes = ["".join(x) for x in itertools.product("ACGT", repeat=order)]
    total = sum(initial.values(), np.zeros(4))
    for prefix in prefixes:
        count = initial.get(prefix, np.zeros(4))
        probability = np.divide(count, total, out=np.zeros(4), where=total > 0)
        yield ["P_"+prefix, *count, *probability]
    for position, counter in enumerate(arrays, 1):
        for prefix in prefixes:
            denominator = sum((counter.get(prefix+base, np.zeros(4)) for base in "ACGT"), np.zeros(4))
            for base in "ACGT":
                count = counter.get(prefix+base, np.zeros(4))
                probability = np.divide(count, denominator, out=np.zeros(4), where=denominator > 0)
                yield [f"T{position}_{prefix+base}", *count, *probability]


def _read_centers(path):
    values = defaultdict(list)
    if path:
        for fields, start, end in bed_fragments(path):
            chrom = fields[0][3:] if fields[0].startswith("chr") else fields[0]
            values[chrom].append((start+end)//2)
    return {chrom: sorted(set(x)) for chrom, x in values.items()}


def _nearest(values, position):
    if not values:
        return None
    index = bisect.bisect_left(values, position)
    choices = values[max(0, index-1):index+1]
    return min((position-x for x in choices), key=lambda value: (abs(value), value))


def _separate_serial(bundle, model_directory, output, fasta_path=None, peaks=None, feature_wps_peaks=None,
             fotp_n=10, sotp_upstream=5, sotp_downstream=10, max_distance=1000,
             min_length=1, max_length=600, bins=None, arms=None, blacklist=None,
             gap=None, vntr=None, region_sets=None, nucleosome_maps=None,
             gc_column=4, gc_correction='off', merge_bins=5, dinuc_length=167,
             dinuc_extend=50, breakpoint_radius=15, rmds_bins=None,
             rmds_min_length=50, rmds_max_length=450, rmds_ends="both",
             gc_method="legacy_two_step", te_dir=None, te_info=None,
             te_genome_length=2875254618, te_overlap_mode='pairs',
             _sample_names=None,_write_index=True,_completion_identity=None):
    if min_length < 1 or max_length <= min_length or max_length > 600:
        raise ValueError('require 1 <= min-length < max-length <= 600 (exclusive upper bound)')
    if gc_column < 1:
        raise ValueError('gc-column must be a positive 1-based BED column')
    if te_info and not te_dir:
        raise ValueError('te-info requires te-dir')
    if fotp_n < 2 or sotp_upstream < 0 or sotp_downstream < 0 or sotp_upstream+sotp_downstream < 3 or max_distance < 0:
        raise ValueError('invalid sequence window or nucleosome distance')
    manifest, fitted_counts, spec = load_bundle(bundle)
    feature_spec = FeatureSpec.from_dict(spec)
    validate_cut_manifest(feature_spec,manifest)
    model_directory = Path(model_directory)
    model = json.loads((model_directory/"model.json").read_text(encoding="utf-8"))
    joint_files=model.get('joint_fragment_weights')
    if model.get('model_type')=='secm_joint_crossfit_inference' and not joint_files:
        raise ValueError('joint inference missing authoritative per-fragment weights; sample means cannot reconstruct')
    if is_continuous(feature_spec) and model.get('continuous_length') != describe_continuous(feature_spec):
        raise ValueError('continuous length contract differs from inference; rerun infer with this reference specification')
    for name, expected in model["bundle_hashes"].items():
        if sha256(Path(bundle)/name) != expected:
            raise ValueError("feature bundle changed after model fitting")
    data = np.load(model_directory/"source_weights.npz", allow_pickle=False)
    samples = [str(sample) for sample in data["samples"]]
    maternal = data["maternal"]
    if "embryo" in data.files:
        embryo = data["embryo"]
        unknown = data["unknown"]
    else:
        embryo = 1-maternal
        unknown = np.zeros_like(maternal)
    weights = {sample: (maternal[i], embryo[i], unknown[i])
               for i, sample in enumerate(samples)}
    if len(weights)!=len(samples) or any(a.shape != maternal.shape for a in (embryo,unknown)):
        raise ValueError('invalid source weight shapes or duplicate sample IDs')
    if maternal.shape != (len(samples),len(feature_spec.labels)):
        raise ValueError('source weights do not match fitted vocabulary')
    if not all(np.isfinite(a).all() and (a>=0).all() and (a<=1).all() for a in (maternal,embryo,unknown)) or not np.allclose(maternal+embryo+unknown,1,atol=1e-7):
        raise ValueError('source weights must be finite probabilities summing to one')
    fasta_path = fasta_path or feature_spec.fasta
    fasta = IndexedFasta(fasta_path) if fasta_path else None
    if feature_spec.motif_k and fasta is None:
        raise ValueError("the original FASTA is required to reproduce fitted categories")
    if fasta_path and feature_spec.fasta_fai_sha256 and sha256(str(fasta_path) + ".fai") != feature_spec.fasta_fai_sha256:
        raise ValueError("FASTA index differs from the reference used for feature extraction")
    feature_wps_path = feature_wps_peaks or feature_spec.wps_path
    if feature_spec.wps_path:
        if not feature_wps_path:
            raise ValueError("the fitted WPS reference is required to reproduce fitted categories")
        if sha256(feature_wps_path) != feature_spec.wps_sha256:
            raise ValueError("WPS reference differs from the reference used for feature extraction")
    feature_wps = (WPSCenterIndex(feature_wps_path, feature_spec.wps_center_column)
                   if feature_wps_path else None)
    encoder = FeatureEncoder(feature_spec, fasta, feature_wps)
    centers = _read_centers(peaks)
    named_centers={name:_read_centers(path) for name,path in read_named(nucleosome_maps).items()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    index_rows = []
    try:
        te_reference = (TEReference(te_dir, te_info, te_genome_length, te_overlap_mode,
                                    feature_spec.autosomes_only) if te_dir else None)
        resources=Resources(fasta,feature_spec.autosomes_only,bins,arms,
                            (blacklist,gap,vntr),region_sets,gc_correction,merge_bins,
                            dinuc_length,dinuc_extend,breakpoint_radius,
                            rmds_bins=rmds_bins,rmds_min_length=rmds_min_length,
                            rmds_max_length=rmds_max_length,rmds_ends=rmds_ends,
                            gc_method=gc_method)
        for manifest_index, row in enumerate(manifest):
            sample = row["sample"]
            if sample not in weights or (_sample_names is not None and sample not in _sample_names):
                continue
            sample_started=time.perf_counter()
            if sha256(row["bed"]) != row["bed_sha256"]:
                raise ValueError(f"{sample}: BED changed after extraction")
            sample_dir = output/sample
            sample_dir.mkdir(exist_ok=True)
            index_rows.append([sample, str(sample_dir.resolve())])
            length, em5, bpm, nuc = {}, {}, {}, {}
            extra=Reconstruction(resources)
            te = TEReconstruction(te_reference, fasta) if te_reference else None
            named_nuc={name:{} for name in named_centers}
            joint_index=joint_prob=None;joint_pointer=0
            if joint_files is not None:
                item=joint_files.get(sample)
                if item is None:raise ValueError(f'{sample}: missing joint fragment weights')
                path=(model_directory/item['file']).resolve()
                if not path.is_relative_to(model_directory.resolve()):raise ValueError('joint weight path outside inference directory')
                if sha256(path)!=item['file_sha256'] or item['bed_sha256']!=row['bed_sha256']:
                    raise ValueError('joint weight file or input BED changed')
                joint=np.load(path,allow_pickle=False);joint_index=joint['row_indices'];joint_prob=joint['probabilities']
                if joint_index.ndim!=1 or joint_prob.shape!=(len(joint_index),3) or len(joint_index)!=item['n'] or not np.all(np.diff(joint_index)>0):
                    raise ValueError('invalid joint row alignment')
                if (joint_index<0).any() or not np.isfinite(joint_prob).all() or (joint_prob<0).any() or not np.allclose(joint_prob.sum(1),1,atol=1e-8):
                    raise ValueError('invalid joint probabilities')
            excluded_length=0; eligible_mass=np.zeros(4)
            f_init, s_init = {}, {}
            f_trans = [{} for _ in range(fotp_n-1)]
            sotp_n = sotp_upstream+sotp_downstream
            s_trans = [{} for _ in range(sotp_n-2)]
            histogram = np.zeros(len(feature_spec.labels), dtype=np.int64)
            with gzip.open(sample_dir/"weighted_fragments.bed.gz", "wt", encoding="utf-8") as out_bed:
                out_bed.write("# Original BED columns followed by p_maternal, p_embryo and p_unknown; probabilities are not hard labels.\n")
                for record_index,(fields, start, end, feature) in enumerate(encoded_bed_fragments(row["bed"],encoder)):
                    if joint_index is not None:
                        if joint_pointer>=len(joint_index) or joint_index[joint_pointer]!=record_index:continue
                        source_weight=tuple(joint_prob[joint_pointer]);joint_pointer+=1
                    chrom = fields[0]
                    if feature_spec.autosomes_only and not is_autosome(chrom):
                        continue
                    if feature is None:
                        continue
                    histogram[feature] += 1
                    if joint_index is None:
                        source_weight = tuple(float(values[feature]) for values in weights[sample])
                    eligible_mass += (1,*source_weight)
                    if not min_length <= end-start < max_length:
                        excluded_length+=1
                        continue
                    out_bed.write("\t".join(fields)+"\t"+"\t".join(f"{x:.10g}" for x in source_weight)+"\n")
                    _add(length, end-start, source_weight)
                    extra.consume(fields,start,end,source_weight,gc_column)
                    if te is not None:
                        te.consume(fields,start,end,source_weight)
                    if fasta:
                        left, right = fasta.fetch(chrom, start, start+4), fasta.fetch(chrom, end-4, end)
                        for sequence in (left, reverse_complement(right) if right else None):
                            if _valid(sequence, 4): _add(em5, sequence, source_weight)
                        left, right = fasta.fetch(chrom, start-3, start+3), fasta.fetch(chrom, end-3, end+3)
                        for sequence in (left, reverse_complement(right) if right else None):
                            if _valid(sequence, 6): _add(bpm, sequence, source_weight)
                        strand = fields[5] if len(fields) >= 6 else None
                        if strand in {"+", "-"} and end-start >= max(20,fotp_n):
                            sequence = fasta.fetch(chrom, start, start+fotp_n) if strand == "+" else fasta.fetch(chrom, end-fotp_n, end)
                            sequence = reverse_complement(sequence) if sequence and strand == "-" else sequence
                            if _valid(sequence, fotp_n): _transitions(sequence, f_init, f_trans, 1, source_weight)
                        if strand in {"+", "-"}:
                            point = start if strand == "+" else end
                            # Preserve compSOTP genomic breakpoint window before reverse complement.
                            up, down = sotp_upstream, sotp_downstream
                            sequence = fasta.fetch(chrom, point-up, point+down)
                            sequence = reverse_complement(sequence) if sequence and strand == "-" else sequence
                            if _valid(sequence, sotp_n): _transitions(sequence, s_init, s_trans, 2, source_weight)
                    if min_length <= end-start < max_length:
                        key = chrom[3:] if chrom.startswith("chr") else chrom
                        for position in (start, end):
                            distance = _nearest(centers.get(key, []), position)
                            if distance is not None and abs(distance) <= max_distance: _add(nuc, distance, source_weight)
                            for name,index in named_centers.items():
                                distance=_nearest(index.get(key,[]),position)
                                if distance is not None and abs(distance)<=max_distance:
                                    _add(named_nuc[name],distance,source_weight)
            if joint_index is not None and joint_pointer!=len(joint_index):raise ValueError('joint fragment rows not fully consumed')
            original = next(i for i, item in enumerate(manifest) if item["sample"] == sample)
            if not np.array_equal(histogram, fitted_counts[original]):
                raise ValueError(f"{sample}: reproduced feature histogram differs from fitted input")
            _export(sample_dir/"length.tsv", length, sorted(length))
            extra.export(sample_dir)
            if te is not None:
                te.export(sample_dir)
            if fasta:
                _export(sample_dir/"EM5.tsv", em5, ["".join(x) for x in itertools.product("ACGT", repeat=4)])
                _export(sample_dir/"BPM.tsv", bpm, ["".join(x) for x in itertools.product("ACGT", repeat=6)])
                columns = ["feature", "observed_count", "maternal_expected", "embryo_expected",
                           "unknown_expected", "observed_probability", "maternal_probability",
                           "embryo_probability", "unknown_probability"]
                write_tsv(sample_dir/"FOTP.tsv", columns, _transition_rows(f_init, f_trans, 1))
                write_tsv(sample_dir/"SOTP.tsv", columns, _transition_rows(s_init, s_trans, 2))
            if peaks:
                _export(sample_dir/"nucleosome_distance.tsv", nuc, range(-max_distance, max_distance+1))
            for name,counter in named_nuc.items():
                _export(sample_dir/f'nucleosome_distance_{name}.tsv',counter,range(-max_distance,max_distance+1))
            write_json(sample_dir/"interpretation.json", {"sample": sample,
                'responsibility_source':('per-fragment joint crossfit posterior average' if joint_index is not None else 'frozen category posterior'),
                'continuous_length_likelihood':describe_continuous(feature_spec),
                'length_filter':{'minimum_inclusive':min_length,'maximum_exclusive':max_length},
                'fitted_eligible_fragments':int(histogram.sum()),'excluded_by_reconstruction_length':excluded_length,
                'fitted_eligible_mass':eligible_mass.tolist(),'reconstructed_mass':extra.mass.tolist(),
                'fitted_vocabulary_constraint':('Joint feature eligibility and original BED row alignment determine authoritative per-fragment weights; reconstruction bundle has only a placeholder count category.' if joint_index is not None else 'Only fragments represented by the frozen fitted encoder have source probabilities; unencodable fragments are not extrapolated.'),
                'available_features':{'sequence':fasta is not None,'bins':bool(bins),'arms':bool(arms),'nucleosome':bool(peaks or named_centers),'TE':bool(te_dir or region_sets),'TE_full':bool(te_dir)},
                'nucleosome_annotation_sha256':{str(p):sha256(p) for p in ([peaks] if peaks else [])+list(read_named(nucleosome_maps).values())},
                "warning": "Expected source allocations under the fitted model; not identified molecules. Weighted features may shrink toward source references."})
            if _completion_identity is not None:
                files={p.relative_to(sample_dir).as_posix():sha256(p) for p in sorted(sample_dir.rglob('*'))
                    if p.is_file() and p.name not in {'reconstruction_complete.json','.reconstruction_complete.tmp'}}
                write_json(sample_dir/'.reconstruction_complete.tmp',dict(identity=_completion_identity,
                    files=files,elapsed_seconds=time.perf_counter()-sample_started))
                (sample_dir/'.reconstruction_complete.tmp').replace(sample_dir/'reconstruction_complete.json')
    finally:
        if fasta: fasta.close()
    if _write_index:write_tsv(output/"sample_outputs.tsv", ["sample", "output_directory"], index_rows)
    return index_rows


def _reconstruction_job(options):
    from threadpoolctl import threadpool_limits
    # One process opens each FASTA/annotation once for its assigned libraries.
    with threadpool_limits(limits=1):
        return _separate_serial(**options)


def separate(*args,workers=1,resume=False,**kwargs):
    """Deterministic sample-level process scheduling; statistical weights unchanged."""
    import inspect
    from .checkpoints import fingerprint
    from .version import MODEL_REVISION
    if workers<1:raise ValueError('separate workers must be positive')
    bound=inspect.signature(_separate_serial).bind(*args,**kwargs);bound.apply_defaults()
    options=dict(bound.arguments)
    for key in ['_sample_names','_write_index','_completion_identity']:options.pop(key)
    if options['min_length']<1 or options['max_length']<=options['min_length'] or options['max_length']>600:
        raise ValueError('require 1 <= min-length < max-length <= 600 (exclusive upper bound)')
    bundle=Path(options['bundle']);model_root=Path(options['model_directory']);out=Path(options['output'])
    manifest,counts,spec=load_bundle(bundle)
    model=json.loads((model_root/'model.json').read_text(encoding='utf-8'))
    for name,expected in model['bundle_hashes'].items():
        if sha256(bundle/name)!=expected:raise ValueError('feature bundle changed after model fitting')
    with np.load(model_root/'source_weights.npz',allow_pickle=False) as z:
        active={str(s) for s in z['samples']}
    selected=[(i,row) for i,row in enumerate(manifest) if row['sample'] in active]
    for _,row in selected:
        name=row['sample']
        if name in {'.','..'} or any(c in name for c in '/\\:'):
            raise ValueError('unsafe reconstruction sample name')
        if not (out/name).resolve().is_relative_to(out.resolve()):raise ValueError('sample path outside output')
    # Hash resource identity once in the parent; workers retain the original
    # reference validation as well. Parameter changes cannot reuse old outputs.
    resources={}
    def resource(path):
        if path:resources[str(Path(path).resolve())]=sha256(path)
    fa=options['fasta_path'] or spec.get('fasta')
    if fa:resource(str(fa)+'.fai')
    for name in ['peaks','feature_wps_peaks','bins','arms','blacklist','gap','vntr','rmds_bins','te_info']:
        resource(options[name])
    resource(spec.get('wps_path') if not options['feature_wps_peaks'] else None)
    for name in ['region_sets','nucleosome_maps']:
        for path in read_named(options[name]).values():resource(path)
    if options['te_dir']:
        td=Path(options['te_dir']);resource(options['te_info'] or td/'TE.info')
        for path in sorted(td.iterdir()):
            if path.is_file() and (path.name.endswith('.bed') or path.name.endswith('.bed.gz')):resource(path)
    normalized=json.loads(json.dumps(options,default=str))
    identity=fingerprint(MODEL_REVISION,normalized,resources,sha256(model_root/'model.json'),sha256(model_root/'source_weights.npz'),
        {name:sha256(bundle/name) for name in ['counts.npz','features.json','manifest.tsv']})
    run_file=out/'reconstruction_run.json'
    if run_file.exists():
        if json.loads(run_file.read_text(encoding='utf-8'))['identity']!=identity:
            raise ValueError('reconstruction inputs/settings differ; choose a new output directory')
    elif out.exists() and any(out.iterdir()):
        raise ValueError('existing reconstruction output has no matching run identity; use a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    write_json(run_file,dict(identity=identity,options=normalized,resources=resources))
    started=time.perf_counter();pending=[];timings=[]
    for i,row in selected:
        marker=out/row['sample']/'reconstruction_complete.json';complete=False
        if resume and marker.exists():
            saved=json.loads(marker.read_text(encoding='utf-8'))
            if saved.get('identity')==identity:
                if sha256(row['bed'])!=row['bed_sha256']:raise ValueError('BED changed after extraction')
                item=model.get('joint_fragment_weights',{}).get(row['sample'])
                if item:
                    path=(model_root/item['file']).resolve()
                    if not path.is_relative_to(model_root.resolve()) or sha256(path)!=item['file_sha256']:
                        raise ValueError('joint weight file changed')
                complete=bool(saved.get('files')) and all((marker.parent/name).is_file() and
                    sha256(marker.parent/name)==digest for name,digest in saved['files'].items())
        if complete:
            timings.append([row['sample'],'resumed',0.])
        else:pending.append((int(counts[i].sum()),row['sample']))
    # Longest-processing-time assignment balances depth while allowing each
    # process to reuse its own annotation indices across multiple samples.
    groups=[[] for _ in range(min(workers,len(pending)))];loads=[0]*len(groups)
    for depth,name in sorted(pending,key=lambda pair:(-pair[0],pair[1])):
        index=min(range(len(groups)),key=lambda j:loads[j]);groups[index].append(name);loads[index]+=depth
    jobs=[dict(options,_sample_names=names,_write_index=False,_completion_identity=identity) for names in groups]
    if len(jobs)==1:_reconstruction_job(jobs[0])
    elif jobs:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=len(jobs),mp_context=mp.get_context('spawn')) as pool:
            list(pool.map(_reconstruction_job,jobs))
    for _,name in pending:
        saved=json.loads((out/name/'reconstruction_complete.json').read_text(encoding='utf-8'))
        timings.append([name,'computed',saved['elapsed_seconds']])
    order={row['sample']:i for i,row in selected};timings.sort(key=lambda row:order[row[0]])
    write_tsv(out/'sample_outputs.tsv',['sample','output_directory'],
        ([row['sample'],str((out/row['sample']).resolve())] for _,row in selected))
    write_tsv(out/'reconstruction_timings.tsv',['sample','status','elapsed_seconds'],timings)
    write_json(out/'reconstruction_execution.json',dict(workers=workers,elapsed_seconds=time.perf_counter()-started,
        samples=len(selected),computed=len(pending),resumed=len(selected)-len(pending)))
