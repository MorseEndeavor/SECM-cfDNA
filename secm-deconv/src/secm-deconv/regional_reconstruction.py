"""Rebuild regional fragmentomics from already weighted BEDs; never refit origins."""
from __future__ import annotations
import atexit
import csv
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import tempfile
import warnings

import numpy as np

from .features import IndexedFasta, is_autosome
from .io import write_json, write_tsv, sha256
from .reconstruction import Resources, Reconstruction, SOURCES, canonical
from .version import __version__

_RESOURCE = None
_CONFIG = None

def _text(path):
    return gzip.open(path, 'rt', encoding='utf-8') if str(path).endswith('.gz') else open(path, encoding='utf-8')

def _sample_name(value):
    value=str(value)
    if not value or value in {'.','..'} or any(c in value for c in '<>:"/\\|?*\0'):
        raise ValueError(f'invalid sample name: {value!r}')
    return value

def _inputs(input_separated=None, bed=None, manifest=None, sample=None):
    if sum(x is not None for x in (input_separated,bed,manifest))!=1:
        raise ValueError('provide exactly one of input-separated, bed, or manifest')
    result=[]
    if bed:
        path=Path(bed).resolve()
        name=sample
        if not name:
            name=path.name.removesuffix('.gz').removesuffix('.bed')
        result=[(_sample_name(name),path)]
    elif manifest:
        path=Path(manifest).resolve()
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f,delimiter='\t')
            if not {'sample','weighted_bed'} <= set(reader.fieldnames or []):
                raise ValueError('manifest must contain sample and weighted_bed columns')
            for row in reader:
                p=Path(row['weighted_bed'])
                if not p.is_absolute():p=path.parent/p
                result.append((_sample_name(row['sample']),p.resolve()))
    else:
        root=Path(input_separated).resolve()
        if not root.is_dir():raise ValueError('input-separated must be an existing directory')
        if (root/'weighted_fragments.bed.gz').is_file():
            result=[(_sample_name(root.name),root/'weighted_fragments.bed.gz')]
        else:
            for p in sorted(root.iterdir()):
                if not p.is_dir():continue
                candidates=[p/'weighted_fragments.bed.gz',p/'weighted_fragments.bed']
                found=[x for x in candidates if x.is_file()]
                if len(found)>1:raise ValueError(f'ambiguous BED inputs for {p.name}')
                if found:result.append((_sample_name(p.name),found[0]))
                elif (p/'interpretation.json').exists():
                    raise ValueError(f'{p.name}: separation metadata exists but weighted BED is missing')
    if not result:raise ValueError('no weighted BED inputs found')
    if len({s for s,_ in result})!=len(result):raise ValueError('duplicate sample names in inputs')
    for s,p in result:
        if not p.is_file():raise FileNotFoundError(f'{s}: weighted BED not found: {p}')
    return result

def _validate_partition(index,name,autosomes_only):
    grouped={}
    for chrom,a,b in index.rows:
        if autosomes_only and not is_autosome(chrom):
            raise ValueError(f'{name}: non-autosomal interval {chrom}; remove it or use include-non-autosomes')
        grouped.setdefault(canonical(chrom),[]).append((a,b))
    for chrom,values in grouped.items():
        ordered=sorted(values)
        if values!=ordered:raise ValueError(f'{name}: intervals must be coordinate-sorted within {chrom}')
        if any(b[0]<a[1] for a,b in zip(ordered,ordered[1:])):
            raise ValueError(f'{name}: overlapping/duplicate intervals on {chrom}')

def _close_resources():
    global _RESOURCE
    if _RESOURCE is not None and _RESOURCE.fasta is not None:_RESOURCE.fasta.close()
    _RESOURCE=None

def _init(config):
    global _RESOURCE,_CONFIG
    _CONFIG=config
    fasta=IndexedFasta(config['fasta']) if config['fasta'] else None
    try:
        _RESOURCE=Resources(fasta,config['autosomes_only'],config['bins'],config['arms'],
            (config['blacklist'],config['gap'],config['vntr']),
            gc_correction=config['gc_correction'],merge_bins=config['merge_bins'],
            rmds_bins=config['rmds_bins'],rmds_enabled='rMDS' in config['features'],
            regional_only=True,rmds_min_length=config['rmds_min_length'],
            rmds_max_length=config['rmds_max_length'],rmds_ends=config['rmds_ends'],
            gc_method=config['gc_method'])
        for name,index in [('bins',_RESOURCE.bins),('arms',_RESOURCE.arms),('rmds-bins',_RESOURCE.rmds_bins)]:
            _validate_partition(index,name,config['autosomes_only'])
        for name,path,index in [('bins',config['bins'],_RESOURCE.bins),('arms',config['arms'],_RESOURCE.arms),('rmds-bins',config['rmds_bins'],_RESOURCE.rmds_bins)]:
            if path and not index.rows:raise ValueError(f'{name}: no eligible reference intervals')
        if fasta:
            for chrom,a,b in _RESOURCE.rmds_bins.rows:
                matches=[x for x in fasta.index if canonical(x)==canonical(chrom)]
                if len(matches)!=1 or b>fasta.index[matches[0]][0]:
                    raise ValueError(f'rmds-bins missing/ambiguous/outside FASTA: {chrom}:{a}-{b}')
    except Exception:
        if fasta:fasta.close()
        _RESOURCE=None
        raise
    atexit.register(_close_resources)

def _weights(fields,columns,path,line):
    n=len(fields)
    indices=[n-3,n-2,n-1] if columns is None else [v-1 for v in columns]
    if n<9 or min(indices)<3 or max(indices)>=n:
        raise ValueError(f'{path}:{line}: require original BED6 plus three source weights')
    p=np.asarray([float(fields[i]) for i in indices],dtype=float)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any() or abs(p.sum()-1)>1e-6:
        raise ValueError(f'{path}:{line}: source weights must be finite in [0,1] and sum to one')
    return p,indices

def _records(path,columns,qc,digest):
    with _text(path) as f:
        for line_no,line in enumerate(f,1):
            digest.update(line.encode('utf-8'))
            text=line.strip()
            if not text or text.startswith(('#','track ','browser ')):continue
            fields=text.split()
            if fields[0].lower() in {'chrom','chromosome'}:continue
            try:
                if len(fields)<9:raise ValueError('expected BED6 + three source weights')
                a,b=int(fields[1]),int(fields[2])
                if a<0 or b<=a:raise ValueError('require 0 <= start < end')
                p,indices=_weights(fields,columns,path,line_no)
            except (ValueError,IndexError) as exc:
                raise ValueError(f'{path}:{line_no}: {exc}') from exc
            qc['input_fragments']+=1
            yield fields,a,b,p,indices

def _views(directory,sources):
    """Convenience source tables, retaining the original scripts' column layout."""
    def records(name):
        with (directory/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
    if (directory/'FSC_FSR.tsv').exists():
        rows=records('FSC_FSR.tsv')
        for source in sources:
            v=[r for r in rows if r['source']==source]
            write_tsv(directory/f'{source}.FSC.tsv',
                ['region','short-raw','intermediate-raw','long-raw','total-raw','short-zscore','intermediate-zscore','long-zscore','total-zscore'],
                [[r[k] for k in ['region','short','intermediate','long','total','short_z','intermediate_z','long_z','total_z']] for r in v])
            write_tsv(directory/f'{source}.FSR.tsv',
                ['region','short-fragment-ratio','intermediate-fragment-ratio','long-fragment-ratio','short-ratio-zscore','intermediate-ratio-zscore','long-ratio-zscore','total-fragment'],
                [[r[k] for k in ['region','short_ratio','intermediate_ratio','long_ratio','short_ratio_z','intermediate_ratio_z','long_ratio_z','total']] for r in v])
    if (directory/'FSD.tsv').exists():
        rows=records('FSD.tsv')
        for source in sources:
            grouped={}
            for r in rows:grouped.setdefault(r['region'],[]).append(r)
            write_tsv(directory/f'{source}.FSD.tsv',['region',*[f'{i}-{i+4}' for i in range(50,450,5)]],
                [[name,*[r[source+'_frequency'] for r in sorted(v,key=lambda r:int(r['length_low']))]] for name,v in grouped.items()])
    if (directory/'rMDS.tsv').exists():
        rows=records('rMDS.tsv')
        for source in sources:
            write_tsv(directory/f'{source}.rMDS.tsv',['region','rMDS_raw','rMDS_z'],
                [[r['region'],r['normalized_entropy'],r['zscore']] for r in rows if r['source']==source])

def _one(item):
    name,path=item;config=_CONFIG;resource=_RESOURCE
    output=Path(config['output']);destination=output/name
    if destination.exists():raise ValueError(f'output sample already exists; choose a new output: {destination}')
    work=Path(tempfile.mkdtemp(prefix='.'+name+'.work-',dir=output))
    before=path.stat();digest=hashlib.sha256();qc=dict(input_fragments=0,excluded_non_autosomes=0,excluded_length=0)
    rec=Reconstruction(resource);aliases={}
    if resource.fasta:
        for chrom in resource.fasta.index:aliases.setdefault(canonical(chrom),[]).append(chrom)
    try:
        for fields,a,b,p,indices in _records(path,config['weight_columns'],qc,digest):
            if config['autosomes_only'] and not is_autosome(fields[0]):
                qc['excluded_non_autosomes']+=1;continue
            if not config['min_length']<=b-a<config['max_length']:
                qc['excluded_length']+=1;continue
            gc_column=config['gc_column']
            if gc_column and (gc_column>len(fields) or gc_column-1 in indices):
                if config['gc_correction']=='loess':raise ValueError('GC column is missing or points to a posterior weight')
                gc_column=None
            if resource.fasta:
                matches=aliases.get(canonical(fields[0]),[])
                if len(matches)!=1:raise ValueError(f'{name}: missing/ambiguous FASTA contig {fields[0]}')
                fields=list(fields);fields[0]=matches[0]
                if b>resource.fasta.index[fields[0]][0]:
                    raise ValueError(f'{name}: fragment extends outside FASTA: {fields[0]}:{a}-{b}')
            rec.consume_regions(fields,a,b,p,gc_column)
        after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise ValueError(f'{name}: weighted BED changed during reconstruction')
        if rec.qc['reconstructed_fragments']==0:raise ValueError(f'{name}: no fragments after length/chromosome filters')
        rec.export(work);_views(work,config['export_sources'])
        j=json.loads((work/'reconstruction_qc.json').read_text(encoding='utf-8'))
        j.update(input=qc,input_path=str(path),input_size=before.st_size,input_mtime_ns=before.st_mtime_ns,
            decoded_input_text_sha256=digest.hexdigest(),software_version=__version__,regional_reconstruction_schema_version=1,
            length_filter={'minimum_inclusive':config['min_length'],'maximum_exclusive':config['max_length']},
            requested_features=config['features'],weight_columns=config['weight_columns'] or 'last three: maternal, embryo, unknown',
            input_contract='Existing fragment weights reused without refitting or hard thresholding',
            rMDS_estimand='Entropy of source-weighted endpoint composition, not posterior mean of a latent-source entropy',
            fasta=({'path':str(resource.fasta.path),'fai_sha256':sha256(str(resource.fasta.path)+'.fai'),'size':resource.fasta.path.stat().st_size,'mtime_ns':resource.fasta.path.stat().st_mtime_ns} if resource.fasta else None))
        write_json(work/'reconstruction_qc.json',j)
        work.rename(destination)
        result={'sample':name,'weighted_bed':str(path),'output_directory':str(destination),
                'input_fragments':qc['input_fragments'],'retained_fragments':rec.qc['reconstructed_fragments'],
                'embryo_mass':float(rec.mass[2]),'embryo_kish':j['source_kish_effective_fragments']['embryo']}
        return result
    except Exception:
        if work.exists():
            if work.parent.resolve()!=output or not work.name.startswith('.'+name+'.work-'):
                raise RuntimeError('refusing cleanup outside the allocated reconstruction directory')
            shutil.rmtree(work)
        raise

def reconstruct_regional(output, *, input_separated=None,bed=None,manifest=None,sample=None,
        features='FSC,FSR,FSD,rMDS',bins=None,rmds_bins=None,arms=None,fasta=None,
        blacklist=None,gap=None,vntr=None,min_length=1,max_length=600,gc_column=4,
        gc_correction='off',gc_method='legacy_two_step',merge_bins=5,rmds_min_length=50,
        rmds_max_length=450,rmds_ends='both',weight_columns=None,
        export_sources='observed,embryo',include_non_autosomes=False,workers=1):
    names=[x.strip() for x in features.split(',') if x.strip()] if isinstance(features,str) else list(features)
    if not names or not set(names)<={'FSC','FSR','FSD','rMDS'}:raise ValueError('features must be FSC,FSR,FSD,rMDS')
    sources=export_sources.split(',') if isinstance(export_sources,str) else list(export_sources)
    if not sources or not set(sources)<=set(SOURCES):raise ValueError('invalid export-sources')
    if not 1<=min_length<max_length<=600:
        raise ValueError('regional rebuild requires 1 <= min-length < max-length <= 600 (exclusive)')
    if workers<1:raise ValueError('workers must be positive')
    if gc_column is not None and gc_column<1:raise ValueError('gc-column must be positive')
    if weight_columns is not None:
        if len(weight_columns)!=3 or len(set(weight_columns))!=3 or min(weight_columns)<4:
            raise ValueError('weight-columns must contain three distinct one-based columns after coordinates')
    need_bins=bool(set(names)&{'FSC','FSR'});need_rmds='rMDS' in names;need_arms='FSD' in names
    if need_bins and not bins:raise ValueError('FSC/FSR requires --bins')
    if need_arms and not arms:raise ValueError('FSD requires --arms')
    if need_rmds and (not fasta or not (rmds_bins or bins)):raise ValueError('rMDS requires --fasta and --rmds-bins (or --bins fallback)')
    inputs=_inputs(input_separated,bed,manifest,sample);output=Path(output).resolve()
    for name,path in inputs:
        if output/name==path.parent or (output/name).exists():
            raise ValueError('choose a new output directory; input sample folders and existing results are never overwritten')
    def resolved(p):return str(Path(p).resolve()) if p else None
    config=dict(output=str(output),features=names,bins=resolved(bins) if need_bins else None,
        arms=resolved(arms) if need_arms else None,rmds_bins=resolved(rmds_bins or bins) if need_rmds else None,
        fasta=resolved(fasta) if need_rmds else None,blacklist=resolved(blacklist),gap=resolved(gap),vntr=resolved(vntr),
        min_length=min_length,max_length=max_length,gc_column=gc_column,gc_correction=gc_correction,
        gc_method=gc_method,merge_bins=merge_bins,rmds_min_length=rmds_min_length,rmds_max_length=rmds_max_length,
        rmds_ends=rmds_ends,weight_columns=weight_columns,export_sources=sources,autosomes_only=not include_non_autosomes)
    # Validate all annotations before opening output files or launching workers.
    _init(config);_close_resources()
    output.mkdir(parents=True,exist_ok=True)
    if workers==1:
        _init(config)
        try:results=[_one(item) for item in inputs]
        finally:_close_resources()
    else:
        with ProcessPoolExecutor(max_workers=workers,initializer=_init,initargs=(config,)) as pool:
            results=list(pool.map(_one,inputs))
    write_tsv(output/'sample_outputs.tsv',['sample','weighted_bed','output_directory','input_fragments',
        'retained_fragments','embryo_mass','embryo_kish'],[[r[k] for k in ['sample','weighted_bed','output_directory',
        'input_fragments','retained_fragments','embryo_mass','embryo_kish']] for r in results])
    write_json(output/'regional_reconstruction.json',dict(software_version=__version__,settings=config,
        samples=len(results),workers=workers,references_reused=True,source_probabilities_refit=False,
        interpretation='Source-weighted regional features; cannot validate biological source purity'))
    return results

