"""Joint 15-feature symmetric HGB with portable JSON inference (no pickle)."""
import numpy as np
from scipy.special import expit

PERM=np.r_[np.arange(3),3+np.arange(12).reshape(6,2)[:,::-1].ravel()]


class JointScorer:
    def __init__(self,payload,backend='auto'):
        if backend not in {'auto','native','python'}:raise ValueError('tree backend must be auto, native or python')
        if payload['schema']!='joint_hgb_15_v1':raise ValueError('unsupported joint scorer')
        self.p=payload
        self.trees=[({k:np.asarray(v) for k,v in t['nodes'].items()},np.asarray(t['bits'],np.uint32)) for t in payload['trees']]
        self.backend='python';self.fallback_reason=None
        if backend!='python':
            try:
                self._init_native()
                # Verify the compiled adapter before using private sklearn APIs.
                rng=np.random.default_rng(812)
                probe=np.column_stack([rng.integers(1,600,128),rng.integers(0,6,128),
                    rng.integers(0,3,128),rng.integers(0,65,(128,12))]).astype(float)
                probe[::11,3:]=np.nan
                prepared=self._prepare(probe)
                if not np.array_equal(self._raw_native(prepared),self._raw_python(prepared)):
                    raise ValueError('compiled tree adapter did not reproduce portable scores exactly')
                self.backend='native'
            except (ImportError,AttributeError,TypeError,ValueError,KeyError,IndexError) as error:
                self.fallback_reason=f'{type(error).__name__}: {error}'
                if backend=='native':raise ValueError('native tree backend unavailable: '+self.fallback_reason) from error

    def _prepare(self,x):
        x=np.asarray(x,float).copy()
        if x.ndim!=2 or x.shape[1]!=15:raise ValueError('joint scorer expects an N x 15 matrix')
        for key,values in self.p['categories'].items():
            j=int(key);values=np.asarray(values);ix=np.searchsorted(values,x[:,j]);safe=np.minimum(ix,len(values)-1)
            good=(ix<len(values))&(values[safe]==x[:,j])
            x[:,j]=np.where(good,ix if self.p['ordinal'] else x[:,j],np.nan)
        return np.ascontiguousarray(x[:,self.p['input_order']])

    def _init_native(self):
        from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
        from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
        self.native=[]
        for record in self.p['trees']:
            if set(record['nodes'])!=set(PREDICTOR_RECORD_DTYPE.names):
                raise ValueError('unsupported sklearn tree record schema')
            nodes=np.empty(len(record['nodes']['value']),dtype=PREDICTOR_RECORD_DTYPE)
            for name in nodes.dtype.names:nodes[name]=record['nodes'][name]
            bits=np.asarray(record['bits'],np.uint32).reshape(-1,8)
            branch=~nodes['is_leaf'].astype(bool);position=np.arange(len(nodes))[branch]
            if not len(nodes) or not np.isfinite(nodes['value']).all():raise ValueError('invalid tree values')
            if ((nodes['feature_idx'][branch]<0)|(nodes['feature_idx'][branch]>=15)).any():raise ValueError('invalid tree feature index')
            if ((nodes['left'][branch]<=position)|(nodes['right'][branch]<=position)|
                (nodes['left'][branch]>=len(nodes))|(nodes['right'][branch]>=len(nodes))).any():raise ValueError('invalid tree child index')
            cat=branch&nodes['is_categorical'].astype(bool)
            if (nodes['bitset_idx'][cat]>=len(bits)).any():raise ValueError('invalid categorical bitset index')
            self.native.append(TreePredictor(nodes,np.empty((0,8),np.uint32),bits))
        self.known_bits=np.zeros((12,8),np.uint32);self.feature_map=np.zeros(15,np.uint32)
        for row,(key,values) in enumerate(self.p['categories'].items()):
            j=self.p['input_order'].index(int(key));self.feature_map[j]=row
            categories=range(len(values)) if self.p['ordinal'] else values
            for value in categories:
                value=int(value)
                if not 0<=value<256:raise ValueError('categorical value outside bitset range')
                self.known_bits[row,value//32]|=np.uint32(1)<<np.uint32(value%32)

    def _raw_native(self,x):
        score=np.full(len(x),self.p['baseline'])
        for tree in self.native:
            score+=tree.predict(x,self.known_bits,self.feature_map,1)
        return score

    def _raw_python(self,x):
        score=np.full(len(x),self.p['baseline'])
        for nodes,bits in self.trees:
            current=np.zeros(len(x),int)
            while True:
                active=np.flatnonzero(~nodes['is_leaf'][current].astype(bool))
                if not len(active):break
                pos=current[active];v=x[active,nodes['feature_idx'][pos].astype(int)]
                left=v<=nodes['num_threshold'][pos];cat=nodes['is_categorical'][pos].astype(bool)
                if cat.any():
                    c=np.maximum(np.nan_to_num(v[cat],nan=0).astype(int),0)
                    which=nodes['bitset_idx'][pos[cat]].astype(int)
                    left[cat]=((bits[which,c//32]>>(c%32))&1).astype(bool)
                left=np.where(np.isnan(v),nodes['missing_go_to_left'][pos].astype(bool),left)
                current[active]=np.where(left,nodes['left'][pos],nodes['right'][pos]).astype(int)
            score+=nodes['value'][current]
        return score

    def _predict(self,x):
        prepared=self._prepare(x)
        return expit(self._raw_native(prepared) if self.backend=='native' else self._raw_python(prepared))

    def predict(self,x):
        x=np.asarray(x)
        if not len(x):return np.empty(0,float)
        # Same per-tree reduction and symmetry; one traversal batch instead of two.
        score=self._predict(np.concatenate([x,x[:,PERM]]))
        return (score[:len(x)]+score[len(x):])/2


def fit_joint(x,y,weights,seed=42):
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    x=np.asarray(x,np.float32);y=np.asarray(y);w=np.asarray(weights,float)
    xx=np.r_[x,x[:,PERM]];ww=np.tile(w,2)/2
    mask=np.r_[np.zeros(3,bool),np.ones(12,bool)]
    estimator=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=300,
        learning_rate=.08,l2_regularization=2,early_stopping=False,random_state=seed,categorical_features=mask)
    with threadpool_limits(limits=4):estimator.fit(xx,np.tile(y,2),sample_weight=ww)
    ordinal=getattr(estimator,'_preprocessor',None) is not None
    payload=dict(schema='joint_hgb_15_v1',baseline=float(estimator._baseline_prediction[0,0]),
        sklearn_version=sklearn.__version__,numpy_version=np.__version__,
        hyperparameters=dict(max_iter=100,max_leaf_nodes=15,min_samples_leaf=300,learning_rate=.08,l2_regularization=2,early_stopping=False,random_state=seed),
        ordinal=ordinal,input_order=(list(range(3,15))+list(range(3)) if ordinal else list(range(15))),
        categories={str(j):np.unique(xx[:,j]).tolist() for j in range(3,15)},trees=[],
        feature_names=['exact_length','GC_category','WPS_edge_hits']+[f'triplet{j}_end{s}' for j in range(6) for s in range(2)])
    for item in estimator._predictors:
        t=item[0];payload['trees'].append(dict(nodes={k:t.nodes[k].tolist() for k in t.nodes.dtype.names},bits=t.raw_left_cat_bitsets.tolist()))
    scorer=JointScorer(payload)
    probe=x[:min(1000,len(x))].copy()
    probe=np.r_[probe,probe.copy()];probe[len(probe)//2:,3:]=64
    with threadpool_limits(limits=4):original=(estimator.predict_proba(probe)[:,1]+estimator.predict_proba(probe[:,PERM])[:,1])/2
    error=float(np.max(abs(scorer.predict(probe)-original)))
    if error>1e-10:raise ValueError(f'portable joint scorer mismatch: {error}')
    payload['portable_max_error']=error
    return payload
