"""Frozen symmetric sequence-only HGB encoder, portable JSON (no pickle)."""
from pathlib import Path
import json
import numpy as np
from scipy.special import expit


def triplets(sequence):
    """Input shape n,2,8; output 12 ordered categorical triplet columns."""
    a=np.asarray(sequence,dtype=int)
    out=[]
    for j in range(6):
        v=a[:,:,j]*16+a[:,:,j+1]*4+a[:,:,j+2]
        v[np.any(a[:,:,j:j+3]>3,axis=2)]=64
        out.extend([v[:,0],v[:,1]])
    return np.column_stack(out).astype(np.int16)


def sequences(fasta,records):
    from .features import reverse_complement
    table={c:j for j,c in enumerate('ACGT')}
    a=np.full((len(records),2,8),4,np.uint8)
    for i,(fields,start,end) in enumerate(records):
        pair=(fasta.fetch(fields[0],start-4,start+4),
              reverse_complement(fasta.fetch(fields[0],end-4,end+4) or ''))
        for side,q in enumerate(pair):
            if q and len(q)==8:a[i,side]=[table.get(c,4) for c in q]
    return a


class CutEncoder:
    def __init__(self,path,expected_hash=None):
        from .io import sha256
        if expected_hash and sha256(path)!=expected_hash:raise ValueError('cut encoder hash differs from frozen contract')
        self.model=json.loads(Path(path).read_text(encoding='utf-8'))
        if self.model.get('schema')!='symmetric_cut_hgb_json_v1':raise ValueError('unsupported cut encoder')
        self.trees=[]
        for tree in self.model['trees']:
            self.trees.append(({k:np.asarray(v) for k,v in tree['nodes'].items()},np.asarray(tree['raw_left_cat_bitsets'],dtype=np.uint32)))

    def _predict(self,x):
        x=np.asarray(x,dtype=int).copy()
        for j,values in enumerate(self.model['input_categories']):
            values=np.asarray(values);pos=np.searchsorted(values,x[:,j]);safe=np.minimum(pos,len(values)-1)
            good=(pos<len(values))&(values[safe]==x[:,j])
            if self.model['categorical_preprocessing']=='ordinal':x[:,j]=np.where(good,pos,-1)
            else:x[~good,j]=-1
        score=np.full(len(x),self.model['baseline'],float)
        for nodes,bitsets in self.trees:
            current=np.zeros(len(x),int)
            while True:
                live=np.flatnonzero(~nodes['is_leaf'][current].astype(bool))
                if not len(live):break
                pos=current[live];value=x[live,nodes['feature_idx'][pos].astype(int)]
                categorical=nodes['is_categorical'][pos].astype(bool)
                left=value<=nodes['num_threshold'][pos]
                if categorical.any():
                    vv=np.maximum(value[categorical],0);bs=nodes['bitset_idx'][pos[categorical]].astype(int)
                    left[categorical]=((bitsets[bs,vv//32]>>(vv%32))&1).astype(bool)
                left=np.where(value<0,nodes['missing_go_to_left'][pos].astype(bool),left)
                current[live]=np.where(left,nodes['left'][pos],nodes['right'][pos]).astype(int)
            score+=nodes['value'][current]
        return expit(score)

    def predict(self,x):
        x=np.asarray(x);swap=np.arange(12).reshape(6,2)[:,::-1].ravel()
        return (self._predict(x)+self._predict(x[:,swap]))/2


def train_cut_encoder(manifest_path,fasta_path,output,max_fragments=10000,seed=42):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    from .features import IndexedFasta,bed_fragments,is_autosome
    from .io import read_manifest,sha256,write_json
    if max_fragments<100:raise ValueError('max-fragments must be at least 100 per library')
    dest=Path(output)
    if dest.exists():raise ValueError('cut encoder output exists; choose a new file')
    rows=read_manifest(manifest_path)
    if any(r['role'] not in {'maternal_reference','embryo_reference'} for r in rows):
        raise ValueError('cut training manifest may contain reference samples only')
    if {r['role'] for r in rows}!={'maternal_reference','embryo_reference'}:raise ValueError('both sources required')
    fasta=IndexedFasta(fasta_path);rng=np.random.default_rng(seed);xx=[];yy=[];meta=[]
    try:
        for r in rows:
            reservoir=[];seen=0
            for fields,start,end in bed_fragments(r['bed']):
                if not is_autosome(fields[0]) or not 1<=end-start<600:continue
                seen+=1
                rec=(fields,start,end)
                if len(reservoir)<max_fragments:reservoir.append(rec)
                else:
                    j=int(rng.integers(seen))
                    if j<max_fragments:reservoir[j]=rec
            a=sequences(fasta,reservoir);valid=(a<4).all(axis=(1,2));x=triplets(a[valid])
            if len(x)<100:raise ValueError(f"{r['sample']}: fewer than 100 valid sequence fragments")
            xx.append(x);yy.extend([int(r['role']=='maternal_reference')]*len(x))
            meta.append(dict(sample=r['sample'],patient=r['patient'],role=r['role'],stage=r['stage'],n=len(x),bed_sha256=sha256(r['bed'])))
    finally:fasta.close()
    x=np.concatenate(xx);y=np.array(yy);weight=[]
    for r in meta:
        donors={s['patient'] for s in meta if s['role']==r['role']}
        nlibs=sum(s['role']==r['role'] and s['patient']==r['patient'] for s in meta)
        weight.extend([.5/len(donors)/nlibs/r['n']]*r['n'])
    weight=np.array(weight)*len(x);perm=np.arange(12).reshape(6,2)[:,::-1].ravel()
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=300,
        learning_rate=.08,l2_regularization=2,early_stopping=False,random_state=42,categorical_features=np.ones(12,bool))
    with threadpool_limits(limits=4):model.fit(np.r_[x,x[:,perm]],np.tile(y,2),sample_weight=np.tile(weight,2)/2)
    trees=[]
    for item in model._predictors:
        tree=item[0]
        trees.append(dict(nodes={k:tree.nodes[k].tolist() for k in tree.nodes.dtype.names},
                          raw_left_cat_bitsets=tree.raw_left_cat_bitsets.tolist()))
    payload=dict(schema='symmetric_cut_hgb_json_v1',baseline=float(model._baseline_prediction[0,0]),trees=trees,
        categorical_preprocessing='ordinal' if getattr(model,'_preprocessor',None) is not None else 'raw',
        input_categories=[np.unique(np.r_[x[:,j],x[:,perm[j]]]).tolist() for j in range(12)],
        training=meta,training_patients=sorted({r['patient'] for r in rows}),
        embryo_stages=sorted({r['stage'] for r in rows if r['role']=='embryo_reference'}),
        fasta_fai_sha256=sha256(str(fasta_path)+'.fai'),seed=seed,
        features='both ends -4..+3; right reverse complemented; six overlapping 3-mers per end; sequence ONLY',
        warning='Independent encoder-training donors required. Score is not a molecular source posterior. No claim of preserving previous full-feature HGB AUROC.')
    dest.parent.mkdir(parents=True,exist_ok=True);write_json(dest,payload)
    portable=CutEncoder(dest)
    probe=np.r_[x[:2000],rng.integers(0,64,size=(1000,12))]
    with threadpool_limits(limits=4):reference=(model.predict_proba(probe)[:,1]+model.predict_proba(probe[:,perm])[:,1])/2
    error=float(np.max(abs(portable.predict(probe)-reference)))
    if error>1e-10:raise ValueError(f'portable cut scorer does not match sklearn: {error}')
    payload['portable_prediction_max_error']=error;write_json(dest,payload)
    return payload
