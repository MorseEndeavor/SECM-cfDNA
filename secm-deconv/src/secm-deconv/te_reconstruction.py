"""Posterior-weighted counterparts of compTEfrag and calcTE* scripts."""
from pathlib import Path
import gzip
import numpy as np
from .features import reverse_complement, is_autosome
from .io import write_tsv, write_json, sha256
from .reconstruction import canonical, words, SOURCES


def reconstruct_te(input_separated, output, te_dir, fasta_path, te_info=None,
                   min_length=1, max_length=600, te_genome_length=2875254618,
                   te_overlap_mode='pairs', weight_columns=None, include_non_autosomes=False):
    """Only rebuild TE features from frozen posterior-weighted BEDs."""
    import hashlib
    import shutil
    import tempfile
    from .regional_reconstruction import _inputs, _records
    from .features import IndexedFasta
    if not 1 <= min_length < max_length <= 600:
        raise ValueError('require 1 <= min-length < max-length <= 600')
    if weight_columns is not None and (len(weight_columns) != 3 or len(set(weight_columns)) != 3):
        raise ValueError('weight-columns requires three distinct 1-based columns')
    input_root = Path(input_separated)
    if (input_root/'weighted_fragments.bed').is_file() and not (input_root/'weighted_fragments.bed.gz').is_file():
        items = _inputs(bed=input_root/'weighted_fragments.bed', sample=input_root.name)
    else:
        items = _inputs(input_separated=input_separated)
    output = Path(output)
    for name, _ in items:
        if (output/name/'TE').exists():
            raise ValueError(f'TE output already exists: {output/name/"TE"}; choose a new output directory')
    reference = TEReference(te_dir, te_info, te_genome_length, te_overlap_mode,
                            not include_non_autosomes)
    fasta = IndexedFasta(fasta_path)
    aliases = {}
    for chrom in fasta.index:
        aliases.setdefault(canonical(chrom), []).append(chrom)
    output.mkdir(parents=True, exist_ok=True)
    try:
        for name, bed in items:
            destination = output/name
            destination.mkdir(exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix='.te-work-', dir=destination))
            before = bed.stat()
            digest = hashlib.sha256()
            qc = dict(input_fragments=0, excluded_length=0, excluded_non_autosomes=0,
                      reconstructed_fragments=0)
            rec = TEReconstruction(reference, fasta)
            try:
                for fields, a, b, p, _ in _records(bed, weight_columns, qc, digest):
                    if not include_non_autosomes and not is_autosome(fields[0]):
                        qc['excluded_non_autosomes'] += 1
                        continue
                    if not min_length <= b-a < max_length:
                        qc['excluded_length'] += 1
                        continue
                    candidates = aliases.get(canonical(fields[0]), [])
                    if len(candidates) != 1 or b > fasta.index[candidates[0]][0]:
                        raise ValueError(f'{name}: missing/ambiguous FASTA contig or fragment outside FASTA: {fields[0]}:{a}-{b}')
                    fields = list(fields)
                    fields[0] = candidates[0]
                    rec.consume(fields, a, b, p)
                    qc['reconstructed_fragments'] += 1
                after = bed.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError(f'{name}: weighted BED changed during reconstruction')
                if not qc['reconstructed_fragments']:
                    raise ValueError(f'{name}: no eligible fragments')
                rec.export(work)
                write_json(work/'TE'/'input_qc.json', dict(qc, input_path=str(bed.resolve()),
                    decoded_input_text_sha256=digest.hexdigest(),
                    length_filter={'minimum_inclusive':min_length,'maximum_exclusive':max_length},
                    weight_columns=weight_columns or 'last three: maternal, embryo, unknown',
                    fasta_path=str(Path(fasta_path).resolve()),fai_sha256=sha256(str(fasta_path)+'.fai'),
                    contract='Existing posterior weights reused; no refitting and no other feature reconstruction'))
                (work/'TE').rename(destination/'TE')
            finally:
                shutil.rmtree(work)
    finally:
        fasta.close()


class TEReference:
    """Compact interval arrays, loaded once and reused across all samples."""
    def __init__(self, directory, info=None, genome_length=2875254618,
                 overlap_mode='pairs', autosomes_only=True):
        if overlap_mode not in {'pairs', 'unique'}:
            raise ValueError('TE overlap mode must be pairs or unique')
        if not np.isfinite(genome_length) or genome_length <= 0:
            raise ValueError('TE genome length must be positive')
        root = Path(directory)
        info = Path(info) if info else root/'TE.info'
        self.genome_length = genome_length
        self.mode = overlap_mode
        self.families = {}
        self.provenance = {'info': {'path': str(info.resolve()), 'sha256': sha256(info)}}
        with info.open(encoding='utf-8-sig') as handle:
            for line in handle:
                if not line.strip() or line.lstrip().startswith('#'):
                    continue
                fields = line.split()
                if len(fields) < 3:
                    raise ValueError('TE.info requires family, interval count, total length')
                name = fields[0]
                if any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for c in name) or name in {'.', '..'}:
                    raise ValueError('unsafe TE family name')
                if name in self.families:
                    raise ValueError(f'duplicate TE family: {name}')
                length = int(fields[2])
                if length <= 0:
                    raise ValueError(f'{name}: TE.info length must be positive')
                paths = [p for p in (root/(name+'.bed.gz'), root/(name+'.bed')) if p.is_file()]
                if len(paths) != 1:
                    raise ValueError(f'{name}: require exactly one family.bed or family.bed.gz')
                path = paths[0]
                grouped = {}
                count = 0
                opener = gzip.open if path.suffix == '.gz' else open
                with opener(path, 'rt', encoding='utf-8') as bed:
                    for line_no, row in enumerate(bed, 1):
                        if not row.strip() or row.startswith(('#', 'track ', 'browser ')):
                            continue
                        cols = row.split()
                        try:
                            a, b = int(cols[1]), int(cols[2])
                            if a < 0 or b <= a:
                                raise ValueError('invalid interval')
                        except (ValueError, IndexError) as exc:
                            raise ValueError(f'{path}:{line_no}: invalid BED interval') from exc
                        count += 1
                        if autosomes_only and not is_autosome(cols[0]):
                            continue
                        grouped.setdefault(canonical(cols[0]), []).append((a, b))
                index = {}
                for chrom, entries in grouped.items():
                    array = np.asarray(sorted(entries), dtype=np.int64)
                    index[chrom] = (array[:, 0].copy(), array[:, 1].copy(),
                                    np.maximum.accumulate(array[:, 1]))
                self.families[name] = (length, index)
                self.provenance[name] = {'path': str(path.resolve()), 'sha256': sha256(path),
                                         'intervals_in_file': count, 'normalization_length': length}
        if not self.families:
            raise ValueError('TE.info contains no families')

    def hits(self, chrom, start, end):
        for name, (_, index) in self.families.items():
            item = index.get(canonical(chrom))
            if item is None:
                continue
            starts, ends, prefix = item
            hi = np.searchsorted(starts, end, side='left')
            lo = np.searchsorted(prefix, start, side='right')
            overlap = np.minimum(ends[lo:hi], end)-np.maximum(starts[lo:hi], start)
            n = int(np.count_nonzero(2*overlap >= end-start))
            if n:
                yield name, (1 if self.mode == 'unique' else n)


class TEReconstruction:
    def __init__(self, reference, fasta):
        self.reference, self.fasta = reference, fasta
        self.total = np.zeros(4)
        self.length = {name: np.zeros((600, 4)) for name in reference.families}
        self.motifs = {name: np.zeros((256, 2, 4)) for name in reference.families}
        self.motif_mass = {name: np.zeros(4) for name in reference.families}
        self.vocabulary = words(4)
        self.lookup = {m: i for i, m in enumerate(self.vocabulary)}

    def consume(self, fields, start, end, probabilities):
        weight = np.asarray((1., *probabilities))
        self.total += weight
        hits = list(self.reference.hits(fields[0], start, end))
        for name, n in hits:
            self.length[name][end-start] += n*weight
        if not hits or self.fasta is None or len(fields) < 6 or fields[5] not in {'+', '-'}:
            return
        motifs = (self.fasta.fetch(fields[0], start, start+4),
                  reverse_complement(self.fasta.fetch(fields[0], end-4, end) or ''))
        for name, n in hits:
            # Original compEM5 uses ALL valid-strand records in its denominator,
            # even when a terminal 4-mer contains N or crosses a reference boundary.
            self.motif_mass[name] += n*weight
            for side, motif in enumerate(motifs):
                if motif in self.lookup:
                    self.motifs[name][self.lookup[motif], side] += n*weight

    def export(self, directory):
        directory = Path(directory)/'TE'
        directory.mkdir(exist_ok=True)
        summary = []
        for name, (te_length, _) in self.reference.families.items():
            counts = self.length[name]
            for src, source in enumerate(SOURCES):
                prefix = directory/source
                (prefix/'Length').mkdir(parents=True, exist_ok=True)
                total = counts[:, src].sum()
                short = counts[:151, src].sum()
                short50 = counts[50:151, src].sum()
                rsd = total/te_length/(self.total[src]/self.reference.genome_length) if self.total[src] else np.nan
                write_tsv(prefix/'Length'/f'{source}.{name}.length.txt', ['length', 'count'],
                          [[i, int(counts[i, src]) if src == 0 else counts[i, src]]
                           for i in np.flatnonzero(counts[:, 0])])
                entropy = ccca = np.nan
                valid_mass = 0.
                if self.fasta is not None:
                    (prefix/'EM5').mkdir(exist_ok=True)
                    m = self.motifs[name][:, :, src]
                    den = self.motif_mass[name][src]
                    frequency = m/(den if den else np.nan)
                    combined = m.sum(axis=1)/(2*den if den else np.nan)
                    write_tsv(prefix/'EM5'/f'{source}.{name}.EM5_stats.txt',
                              ['motif','count_start','freq_start','count_end','freq_end','total_count','total_freq'],
                              [[key,m[i,0],frequency[i,0],m[i,1],frequency[i,1],m[i].sum(),combined[i]] for i,key in enumerate(self.vocabulary)])
                    valid_mass = m.sum()
                    if valid_mass > 0:
                        p = m.sum(axis=1)/valid_mass
                        entropy = -np.sum(p[p>0]*np.log2(p[p>0]))/8
                    ccca = combined[self.lookup['CCCA']]
                summary.append([name,source,total,short,short/total if total else np.nan,
                                short50,short50/total if total else np.nan,te_length,self.total[src],rsd,
                                valid_mass,entropy,ccca])
        header = ['family','source','total_fragments','short_le150_fragments','short_le150_ratio',
                  'short_50_150_fragments','short_50_150_ratio','TE_length','sample_total_fragments',
                  'RSD','valid_motif_endpoint_mass','MDS','CCCA_freq']
        write_tsv(directory/'summary.tsv', header, summary)
        for source in SOURCES:
            write_tsv(directory/source/'summary.tsv', header, [r for r in summary if r[1] == source])
        write_json(directory/'provenance.json', {'references':self.reference.provenance,
            'overlap_mode':self.reference.mode,'overlap_rule':'individual interval overlap >= 50% fragment length',
            'genome_length':self.reference.genome_length,'sequence_available':self.fasta is not None,
            'analysis_length':'1 <= length < 600, additionally limited by separate min/max and fitted encoder',
            'RSD_denominator':'all eligible reconstructed fragments, weighted by the same source posterior',
            'MDS':'Shannon entropy of renormalized pooled valid 4-mers / log2(256)',
            'empty_values':'undefined ratios, entropy and motif frequencies are NaN',
            'warning':'Posterior expected features, not observed source-labelled molecules; pairs may double-count overlaps.'})
