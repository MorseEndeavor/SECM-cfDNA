"""Reference-only, low-dimensional Gaussian log-spectrum batch calibration.

This is an empirical-Bayes approximation, not a full multinomial batch posterior.
Source-stage intercepts and sum-zero batch contrasts prevent source composition
from defining the shared offset. Unobserved batches retain prior uncertainty.
"""
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.linalg import helmert
from scipy.special import softmax
from .batch_model import BatchProfileResult, _profiles_by_batch
from .model import hierarchical_reference_draws, total_variation


def technical_basis(labels):
    """Smooth ordered length/GC axes; categorical WPS contrasts. No motif tilt."""
    parts = [str(label).split('|') for label in labels]
    columns, names = [], []
    score_axis = all(str(label).startswith('JOINT_SCORE') for label in labels)
    for axis, name, degree in [(0, 'joint_score' if score_axis else 'length', 3), (1, 'gc', 2), (2, 'wps', 2)]:
        values = [p[axis] if len(p) > axis else '' for p in parts]
        if axis and not all(v.startswith('GC' if axis == 1 else 'WPS') for v in values):
            continue
        levels = list(dict.fromkeys(values))
        if len(levels) < 2:
            continue
        ranks = np.array([levels.index(v) for v in values])
        if axis == 2:
            for j in range(1, len(levels)):
                columns.append((ranks == j).astype(float)); names.append(f'{name}_{j}')
        else:
            x = 2*ranks/(len(levels)-1)-1
            for j in range(1, min(degree, len(levels)-1)+1):
                columns.append(x**j); names.append(f'{name}_degree{j}')
    if not columns:
        return np.empty((len(labels), 0)), []
    x = np.column_stack(columns); x -= x.mean(axis=0)
    # Retain independent columns with a stable, axis-preserving Gram-Schmidt.
    keep, kept_names = [], []
    for col, name in zip(x.T, names):
        for old in keep:
            col = col-old*np.mean(old*col)
        scale = np.sqrt(np.mean(col**2))
        if scale > 1e-8:
            keep.append(col/scale); kept_names.append(name)
    return np.column_stack(keep), kept_names


@dataclass
class SharedBatchCalibration:
    basis: np.ndarray
    axes: list
    sources: list
    batches: list
    coefficients: np.ndarray
    covariance: np.ndarray
    batch_contrast: np.ndarray
    shared_sd: float
    specific_sd: float
    residual_sd: float
    reference_rows: list

    def offsets(self, source, batch, draws, seed):
        rng = np.random.default_rng(seed)
        d = self.basis.shape[1]
        if not d:
            return np.zeros((draws, 0)), np.zeros((draws, 0)), 'no_technical_axes'
        if batch not in self.batches:
            shared = rng.normal(0, self.shared_sd, (draws, d))
            specific = rng.normal(0, self.specific_sd, (draws, d))
            return shared, specific, 'shared_unseen_batch_prior_predictive'
        s = self.sources.index(source); b = self.batches.index(batch)
        ns, nb = len(self.sources), len(self.batches)-1
        z = np.zeros(len(self.coefficients)); z[ns:ns+nb] = self.batch_contrast[b]
        shared_mean = z @ self.coefficients
        if self.specific_sd > 0:
            zi = np.zeros_like(z)
            zi[ns+nb+s*nb:ns+nb+(s+1)*nb] = self.batch_contrast[b]
        else:
            zi = np.zeros_like(z)
        # Same latent shared realization is reused for every source in a group.
        var_shared = max(float(z @ self.covariance @ z), 0)
        shared = shared_mean+rng.normal(size=(draws, d))*np.sqrt(var_shared)
        cov_cross = float(z @ self.covariance @ zi)
        var_specific = max(float(zi @ self.covariance @ zi), 0)
        specific_mean = zi @ self.coefficients
        source_seed = int.from_bytes(hashlib.sha256(f'{seed}:{source}'.encode()).digest()[:8], 'little')
        noise = np.random.default_rng(source_seed).normal(size=(draws, d))
        if var_shared > 1e-15:
            specific = specific_mean+(shared-shared_mean)*(cov_cross/var_shared)
            specific += noise*np.sqrt(max(var_specific-cov_cross**2/var_shared, 0))
        else:
            specific = specific_mean+noise*np.sqrt(var_specific)
        seen = any(r['source'] == source and r['batch'] == batch for r in self.reference_rows)
        mode = 'shared_observed_source_batch' if seen else 'shared_transferred_from_other_source'
        return shared, specific, mode

    def profile(self, source, batch, counts, donors, batches, *, draws, prior_strength,
                equal_library_weight, seed, offset_seed):
        # Remove posterior-mean reference-batch tilts before donor profile drawing.
        adjusted = []
        for row, reference_batch in zip(np.asarray(counts, float), batches):
            # Use means, not random offsets, to de-batch the reference bank.
            if str(reference_batch) in self.batches:
                s = self.sources.index(source); b = self.batches.index(str(reference_batch))
                ns, nb = len(self.sources), len(self.batches)-1
                z = np.zeros(len(self.coefficients)); z[ns:ns+nb] = self.batch_contrast[b]
                if self.specific_sd > 0:
                    z[ns+nb+s*nb:ns+nb+(s+1)*nb] = self.batch_contrast[b]
                tilt = self.basis @ (z @ self.coefficients)
            else:
                tilt = np.zeros(len(row))
            p = (row+prior_strength/len(row))/(row.sum()+prior_strength)
            adjusted.append(softmax(np.log(p)-tilt)*row.sum())
        baseline = hierarchical_reference_draws(np.asarray(adjusted), donors, draws,
                    prior_strength, equal_library_weight, seed)
        sh, sp, mode = self.offsets(source, str(batch), draws, offset_seed)
        profiles = softmax(np.log(baseline)+(sh+sp) @ self.basis.T, axis=1)
        local = [i for i,b in enumerate(batches) if str(b) == str(batch)]
        same_donors = len({str(donors[i]) for i in local})
        bp = _profiles_by_batch(counts, donors, batches)
        max_tv = max((total_variation(x,y) for i,x in enumerate(bp.values())
                      for y in list(bp.values())[i+1:]), default=0.)
        result = BatchProfileResult(profiles, baseline, str(batch), mode, tuple(sorted(bp)),
                    len(local), same_donors, 1/self.shared_sd**2, 0., float('nan'),
                    total_variation(baseline.mean(0), profiles.mean(0)), max_tv)
        diag = dict(source=source, batch=str(batch), mode=mode,
                    shared_rms=float(np.sqrt(np.mean(sh**2))) if sh.size else 0.,
                    specific_rms=float(np.sqrt(np.mean(sp**2))) if sp.size else 0.,
                    technical_axes=len(self.axes), reference_libraries=len(self.reference_rows),
                    residual_sd=self.residual_sd, local_donors=same_donors)
        return result, diag


def fit_shared_calibration(counts, manifest, labels, *, excluded_patient=None,
                           shared_sd=.15, specific_sd=0., noise_floor=.15):
    if not np.isfinite([shared_sd,specific_sd,noise_floor]).all() or shared_sd <= 0 or specific_sd < 0 or noise_floor <= 0:
        raise ValueError('shared/noise SD must be positive; specific SD must be nonnegative')
    basis, axes = technical_basis(labels)
    pooled = {}
    for row, meta in zip(counts, manifest):
        if meta['role'] not in {'maternal_reference','embryo_reference'} or meta['patient'] == excluded_patient:
            continue
        source = 'maternal' if meta['role']=='maternal_reference' else 'embryo:'+meta['stage']
        key = (source, str(meta['batch']), meta['patient'])
        pooled[key] = pooled.get(key, 0)+np.asarray(row,float)
    if not pooled:
        raise ValueError('no independent references for shared batch calibration')
    rows = [dict(source=k[0],batch=k[1],patient=k[2]) for k in pooled]
    sources=sorted({r['source'] for r in rows}); batches=sorted({r['batch'] for r in rows})
    ns,nb=len(sources),len(batches)-1
    contrast=helmert(len(batches),full=False).T if nb else np.empty((1,0))
    size=ns+nb+(ns*nb if specific_sd>0 else 0)
    x=np.zeros((len(rows),size)); y=[]
    for i,(r,c) in enumerate(zip(rows,pooled.values())):
        s=sources.index(r['source']); b=batches.index(r['batch'])
        x[i,s]=1; x[i,ns:ns+nb]=contrast[b]
        if specific_sd>0: x[i,ns+nb+s*nb:ns+nb+(s+1)*nb]=contrast[b]
        p=(c+.5)/(c.sum()+.5*len(c)); logp=np.log(p); logp-=logp.mean()
        y.append(logp @ basis/len(c))
    y=np.asarray(y)
    # Equal donor-source-batch evidence; source-stage intercepts are unpenalized.
    centered=y-np.vstack([y[[j for j,r in enumerate(rows) if r['source']==ri['source']]].mean(0) for ri in rows])
    residual_sd=max(noise_floor,float(np.sqrt(np.mean(centered**2)))) if y.size else noise_floor
    precision=np.zeros(size); precision[ns:ns+nb]=1/shared_sd**2
    if specific_sd>0: precision[ns+nb:]=1/specific_sd**2
    h=x.T@x/residual_sd**2+np.diag(precision)
    covariance=np.linalg.inv(h)
    coefficients=covariance@x.T@y/residual_sd**2
    return SharedBatchCalibration(basis,axes,sources,batches,coefficients,covariance,
                                 contrast,shared_sd,specific_sd,residual_sd,rows)
