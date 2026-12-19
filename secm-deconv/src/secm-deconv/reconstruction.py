"""Streaming, probability-weighted counterparts of the fragmentomics scripts."""
from __future__ import annotations

import bisect
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

from .features import bed_fragments, reverse_complement, is_autosome
from .io import write_tsv, write_json, sha256

SOURCES = ('observed', 'maternal', 'embryo', 'unknown')
BASES = 'ACGT'
BACKGROUND = dict(zip(BASES, (0.2951856, 0.2039184, 0.2047607, 0.2961353)))


def canonical(chrom):
    return chrom[3:] if chrom.startswith('chr') else chrom


def words(k):
    return [''.join(x) for x in itertools.product(BASES, repeat=k)]


def divide(x, y):
    return np.divide(x, y, out=np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), np.nan), where=np.asarray(y)>0)


class Regions:
    """Interval index supporting overlapping annotations and BED chromosome aliases."""
    def __init__(self, path=None, autosomes_only=False):
        self.rows=[]; grouped=defaultdict(list)
        if path:
            for fields,start,end in bed_fragments(path):
                if autosomes_only and not is_autosome(fields[0]): continue
                i=len(self.rows)
                self.rows.append((fields[0], start, end))
                grouped[canonical(fields[0])].append((start,end,i))
        self.index={}
        for chrom, values in grouped.items():
            values.sort()
            self.index[chrom]=(values, [v[0] for v in values], np.maximum.accumulate([v[1] for v in values]))

    def overlap(self, chrom, start, end):
        item=self.index.get(canonical(chrom))
        if item is None: return
        values, starts, max_end=item
        j=bisect.bisect_left(starts,end)-1
        while j>=0 and max_end[j]>start:
            a,b,i=values[j]
            if b>start: yield i, max(0,min(b,end)-max(a,start))
            j-=1

    def point(self, chrom, position):
        return [i for i,_ in self.overlap(chrom,position,position+1)]


def read_named(values):
    result={}
    for value in values or []:
        if '=' not in value: raise ValueError('named annotations must use NAME=PATH')
        name,path=value.split('=',1)
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
            raise ValueError('annotation NAME must contain only letters, digits, underscore or hyphen')
        if name in result: raise ValueError(f'duplicate annotation name: {name}')
        result[name]=path
    return result


def genome_dinucleotides(fasta, autosomes_only):
    """One vectorized genome pass per command, never once per sample."""
    counts=np.zeros(16,dtype=np.int64)
    lut=np.full(256,4,dtype=np.uint8)
    for i,b in enumerate(b'ACGT'): lut[b]=i
    for chrom,(size,*_) in fasta.index.items():
        if autosomes_only and not is_autosome(chrom): continue
        for start in range(0,size,1024*1024):
            stop=min(size,start+1024*1024+1)
            seq=fasta.fetch(chrom,start,stop)
            if not seq or len(seq)<2: continue
            x=lut[np.frombuffer(seq.encode('ascii'),dtype=np.uint8)]
            valid=(x[:-1]<4)&(x[1:]<4)
            counts+=np.bincount(x[:-1][valid]*4+x[1:][valid],minlength=16)
    return dict(zip(words(2),divide(counts,counts.sum())))


class Resources:
    def __init__(self, fasta, autosomes_only=True, bins=None, arms=None, exclude=(),
                 region_sets=(), gc_correction='off', merge_bins=5,
                 dinuc_length=167, dinuc_extend=50, breakpoint_radius=15,
                 rmds_bins=None, rmds_enabled=None, regional_only=False,
                 rmds_min_length=50, rmds_max_length=450, rmds_ends='both',
                 gc_method='legacy_two_step'):
        if merge_bins<1 or dinuc_length<1 or dinuc_extend<0 or breakpoint_radius<0:
            raise ValueError('invalid reconstruction window/bin parameters')
        if gc_correction not in {'off','loess'}: raise ValueError('invalid GC correction')
        if not 4 <= rmds_min_length <= rmds_max_length:
            raise ValueError('require 4 <= rmds-min-length <= rmds-max-length (inclusive)')
        if rmds_ends not in {'both','strand'}: raise ValueError('invalid rMDS end policy')
        if gc_method not in {'legacy_two_step','direct'}: raise ValueError('invalid GC method')
        self.regional_only=regional_only
        self.gc_method=gc_method
        self.rmds_min_length=rmds_min_length; self.rmds_max_length=rmds_max_length
        self.rmds_ends=rmds_ends
        self.loess=None
        if gc_correction=='loess':
            try: from skmisc.loess import loess
            except ImportError as exc: raise ValueError('GC LOESS correction requires scikit-misc; install the fragmentomics extra') from exc
            self.loess=loess
        self.fasta=fasta
        self.bins=Regions(bins,autosomes_only); self.arms=Regions(arms,autosomes_only)
        self.rmds_bins=Regions((rmds_bins or bins) if rmds_enabled is not False else None,autosomes_only)
        self.exclusions=[Regions(p) for p in exclude if p]
        self.te={name:Regions(p) for name,p in read_named(region_sets).items()}
        self.merge_bins=merge_bins
        self.dinuc_length=dinuc_length; self.dinuc_extend=dinuc_extend
        self.radius=breakpoint_radius
        self.dinuc_background=genome_dinucleotides(fasta,autosomes_only) if fasta and not regional_only else {}
        paths=[p for p in [bins,arms,rmds_bins,*exclude,*read_named(region_sets).values()] if p]
        self.provenance={str(p):sha256(p) for p in paths}


class Reconstruction:
    def __init__(self, resources):
        self.r=resources; self.counts=defaultdict(lambda:np.zeros(4))
        self.bin_counts=np.zeros((len(resources.bins.rows),4,4)) # total, short, intermediate, long
        self.gc_sum=np.zeros((len(resources.bins.rows),4)); self.gc_weight=self.gc_sum.copy()
        self.bin_motifs=defaultdict(lambda:np.zeros(4)); self.fsd=defaultdict(lambda:np.zeros(4))
        self.te_counts=defaultdict(lambda:np.zeros(4))
        self.mass=np.zeros(4); self.mass2=np.zeros(4)
        self.qc=defaultdict(int)

    def add(self, family, key, w): self.counts[(family,key)]+=w

    def consume(self, fields, start, end, source_weight, gc_column=None):
        chrom=fields[0]; length=end-start; w=np.array((1,*source_weight))
        self.mass+=w; self.mass2+=w*w
        self.qc['reconstructed_fragments']+=1
        r=self.r; center=(start+end)//2; strand=fields[5] if len(fields)>5 else None
        fasta=r.fasta
        def seq(a,b,reverse=False):
            value=fasta.fetch(chrom,a,b) if fasta else None
            return reverse_complement(value) if value and reverse else value
        def valid(value): return value is not None and all(b in BASES for b in value)
        em=[seq(start,start+4),seq(end-4,end,True)] if length>=4 else [None,None]
        if fasta:
            for name,values in [('EM5',em),('BPM',[seq(start-3,start+3),seq(end-3,end+3,True)]),
                                ('PREM',[seq(start-4,start),seq(end,end+4,True)])]:
                for side,value in zip(('left','right'),values):
                    if valid(value): self.add(name+'_'+side,value,w)
            bp=[seq(start-r.radius,start+r.radius+1),seq(end-r.radius,end+r.radius+1,True)]
            # Match compBP: both endpoint windows must be fully valid.
            if all(valid(v) for v in bp):
                for value in bp:
                    for pos,base in enumerate(value,-r.radius): self.add('BP',(pos,base),w)
            if length==r.dinuc_length and strand in {'+','-'}:
                value=seq(start-r.dinuc_extend,end+r.dinuc_extend,strand=='-')
                if value:
                    for pos in range(len(value)-1):
                        word=value[pos:pos+2]
                        if valid(word): self.add('Dinuc',(pos+1,word),w)
        self._consume_regions(fields,start,end,w,em,gc_column)

    def consume_regions(self, fields, start, end, source_weight, gc_column=4):
        """Only regional features; no genome scan or unrelated sequence statistics."""
        w=np.asarray((1,*source_weight),dtype=float)
        self.mass+=w; self.mass2+=w*w
        self.qc['reconstructed_fragments']+=1
        em=[None,None]
        if self.r.fasta and self.r.rmds_bins.rows and self.r.rmds_min_length <= end-start <= self.r.rmds_max_length:
            em=[self.r.fasta.fetch(fields[0],start,start+4),
                self.r.fasta.fetch(fields[0],end-4,end)]
            if em[1]: em[1]=reverse_complement(em[1])
        self._consume_regions(fields,start,end,w,em,gc_column)

    def _consume_regions(self, fields, start, end, w, em, gc_column):
        chrom=fields[0]; length=end-start; center=(start+end)//2; r=self.r
        strand=fields[5] if len(fields)>5 else None
        def valid(value): return value is not None and len(value)==4 and all(b in BASES for b in value)
        excluded=any(any(index.overlap(chrom,start,end)) for index in r.exclusions)
        if excluded: self.qc['excluded_from_bins']+=1
        hits=r.bins.point(chrom,center) if not excluded else []
        gc=None
        if gc_column and len(fields)>=gc_column:
            try:
                candidate=float(fields[gc_column-1])
                if 0<=candidate<=1: gc=candidate
            except ValueError: pass
        for i in hits:
            self.bin_counts[i,0]+=w
            cat=1 if 30<=length<=150 else 2 if 151<=length<=280 else 3 if 281<=length else None
            if cat: self.bin_counts[i,cat]+=w
            if gc is not None: self.gc_sum[i]+=gc*w; self.gc_weight[i]+=w
        if hits: self.qc['FSC_FSR_assigned_fragments']+=1
        if r.rmds_min_length <= length <= r.rmds_max_length and not excluded:
            motifs=em if r.rmds_ends=='both' else [em[0] if strand=='+' else em[1] if strand=='-' else None]
            rhits=r.rmds_bins.point(chrom,center)
            if rhits: self.qc['rMDS_assigned_fragments']+=1
            for i in rhits:
                for motif in motifs:
                    if valid(motif): self.bin_motifs[(i,motif)]+=w
        if 50<=length<450:
            ahits=r.arms.point(chrom,center)
            if ahits: self.qc['FSD_assigned_fragments']+=1
            for i in ahits: self.fsd[(i,(length-50)//5)]+=w
        for name,regions in r.te.items():
            # Union overlaps prevents double counting duplicated/adjacent annotations.
            intervals=[]
            for i,_ in regions.overlap(chrom,start,end):
                _,a,b=regions.rows[i]; intervals.append((max(a,start),min(b,end)))
            covered=0; stop=-1
            for a,b in sorted(intervals):
                covered+=max(0,b-max(a,stop));stop=max(stop,b)
            if covered>=length*.5:
                self.te_counts[(name,'length',length)]+=w
                for value in em:
                    if valid(value): self.te_counts[(name,'EM5',value)]+=w

    def export(self, path):
        path=Path(path); r=self.r
        columns=['feature',*[s+'_count' for s in SOURCES],*[s+'_frequency' for s in SOURCES]]
        for family,k in ([('EM5',4),('BPM',6),('PREM',4)] if r.fasta and not r.regional_only else []):
            for side in ['left','right']:
                vals=[self.counts[(family+'_'+side,key)] for key in words(k)]
                den=sum(vals,np.zeros(4))
                write_tsv(path/(family+'_'+side+'.tsv'),columns,[[key,*v,*divide(v,den)] for key,v in zip(words(k),vals)])
            if family=='PREM':
                vals=[self.counts[(family+'_left',key)]+self.counts[(family+'_right',key)] for key in words(k)]
                den=sum(vals,np.zeros(4));write_tsv(path/'PREM.tsv',columns,[[key,*v,*divide(v,den)] for key,v in zip(words(k),vals)])
        for family,positions,vocabulary,bg in [
            ('BP',range(-r.radius,r.radius+1),list(BASES),BACKGROUND),
            ('Dinuc',range(1,r.dinuc_length+2*r.dinuc_extend),words(2),r.dinuc_background)]:
            rows=[]
            if r.fasta and not r.regional_only:
                for pos in positions:
                    den=sum((self.counts[(family,(pos,key))] for key in vocabulary),np.zeros(4))
                    for key in vocabulary:
                        v=self.counts[(family,(pos,key))]; freq=divide(v,den)
                        rows.append([pos,key,*v,*freq,*divide(freq,bg[key])])
                write_tsv(path/(family+'.tsv'),['position','sequence',*[s+'_count' for s in SOURCES],
                          *[s+'_frequency' for s in SOURCES],*[s+'_oe' for s in SOURCES]],rows)
        if r.arms.rows:
            rows=[]
            for i,(chrom,a,b) in enumerate(r.arms.rows):
                den=sum((self.fsd[(i,j)] for j in range(80)),np.zeros(4))
                for j in range(80):
                    v=self.fsd[(i,j)];rows.append([f'{chrom}:{a}-{b}',50+j*5,54+j*5,*v,*divide(v,den)])
            write_tsv(path/'FSD.tsv',['region','length_low','length_high',*columns[1:]],rows)
        if r.bins.rows: self.export_bins(path)
        if r.rmds_bins.rows and r.fasta: self.export_rmds(path)
        for name in r.te:
            for family,keys in [('length',sorted(k for n,f,k in self.te_counts if n==name and f=='length')),
                                ('EM5',words(4))]:
                vals=[self.te_counts[(name,family,k)] for k in keys];den=sum(vals,np.zeros(4))
                write_tsv(path/f'TE_{name}_{family}.tsv',columns,[[key,*v,*divide(v,den)] for key,v in zip(keys,vals)])
        write_json(path/'reconstruction_qc.json',{'counts':dict(self.qc),'source_mass':dict(zip(SOURCES,self.mass.tolist())),
                   'source_kish_effective_fragments':dict(zip(SOURCES,np.divide(self.mass**2,self.mass2,out=np.zeros(4),where=self.mass2>0).tolist())),
                   'resources':r.provenance,'GC_correction':'loess' if r.loess else 'off',
                   'FSD_index':'(length-50)//5, corrected from original script',
                   'missing':{'FASTA':r.fasta is None,'bins':not r.bins.rows,'rmds_bins':not r.rmds_bins.rows,'arms':not r.arms.rows,'TE':not r.te},
                   'rMDS_definition':{'ends':r.rmds_ends,'minimum_inclusive':r.rmds_min_length,'maximum_inclusive':r.rmds_max_length,'zero_across_bin_sd':'NaN'},
                   'GC_method':r.gc_method,
                   'normalization':'Each source has its own valid weighted denominator; absent mass yields NaN.',
                   'uncertainty':'Plug-in expected allocations; no reconstruction credible intervals are implied.'})

    def export_bins(self,path):
        r=self.r; raw=self.bin_counts; corrected=raw.copy(); gc=divide(self.gc_sum,self.gc_weight)
        if r.loess:
            for src in range(4):
                valid=np.isfinite(gc[:,src])&(raw[:,0,src]>0)
                if not valid.any() and raw[:,0,src].sum()==0: continue
                if valid.sum()<5 or len(np.unique(gc[valid,src]))<4:
                    raise ValueError('insufficient populated bins/GC variation for requested LOESS correction')
                for cat in range(4):
                    y=raw[valid,cat,src]; x=gc[valid,src]
                    fit=r.loess(x,y,span=.75);fit.fit()
                    if r.gc_method=='legacy_two_step':
                        grid=np.arange(np.min(x),np.max(x),.001)
                        if len(grid)<4: raise ValueError('insufficient GC range for original two-step LOESS')
                        trend=np.asarray(fit.predict(grid,stderror=True).values)
                        second=r.loess(grid,trend);second.fit()
                        pred=np.asarray(second.predict(x,stderror=True).values)
                    else:
                        pred=np.asarray(fit.predict(x).values)
                    if not np.isfinite(pred).all(): raise ValueError('LOESS produced nonfinite predictions')
                    corrected[:,cat,src]=0
                    corrected[valid,cat,src]=np.maximum(0,y-pred+np.median(y))
        groups=[]; by=defaultdict(list)
        for i,(chrom,a,b) in enumerate(r.bins.rows): by[chrom].append(i)
        for chrom,ids in by.items():
            ids.sort(key=lambda i:r.bins.rows[i][1])
            for j in range(0,len(ids),r.merge_bins):
                members=ids[j:j+r.merge_bins]
                groups.append((f'{chrom}:{r.bins.rows[members[0]][1]}-{r.bins.rows[members[-1]][2]}',members))
        merged=np.array([corrected[ids].sum(axis=0) for _,ids in groups])
        ratios=divide(merged[:,1:,:],merged[:,0:1,:])
        def zscore(x):
            valid=np.isfinite(x);out=np.full(x.shape,np.nan)
            if valid.any():
                sd=x[valid].std();out[valid]=(x[valid]-x[valid].mean())/sd if sd>0 else 0
            return out
        rows=[]
        for src,name in enumerate(SOURCES):
            rz=np.stack([zscore(ratios[:,c,src]) for c in range(3)],axis=1)
            cz=np.stack([zscore(merged[:,c,src]) for c in range(4)],axis=1)
            for j,(region,_) in enumerate(groups):
                rows.append([region,name,*merged[j,:,src],*ratios[j,:,src],*rz[j],*cz[j]])
        write_tsv(path/'FSC_FSR.tsv',['region','source','total','short','intermediate','long',
                  'short_ratio','intermediate_ratio','long_ratio','short_ratio_z','intermediate_ratio_z','long_ratio_z',
                  'total_z','short_z','intermediate_z','long_z'],rows)
    def export_rmds(self,path):
        r=self.r
        rows=[]
        for src,name in enumerate(SOURCES):
            ent=[];mass=[]
            for i in range(len(r.rmds_bins.rows)):
                v=np.array([self.bin_motifs.get((i,k),np.zeros(4))[src] for k in words(4)]);total=v.sum();mass.append(total)
                p=v[v>0]/total if total>0 else np.array([])
                ent.append(float(-(p*np.log(p)).sum()/np.log(256)) if total>0 else np.nan)
            arr=np.asarray(ent); zs=np.full(arr.shape,np.nan); good=np.isfinite(arr)
            if good.any() and arr[good].std()>0:
                zs[good]=(arr[good]-arr[good].mean())/arr[good].std()
            for i,(chrom,a,b) in enumerate(r.rmds_bins.rows): rows.append([f'{chrom}:{a}-{b}',name,mass[i],ent[i],zs[i]])
        if r.fasta:
            write_tsv(path/'rMDS.tsv',['region','source','motif_mass','normalized_entropy','zscore'],rows)
