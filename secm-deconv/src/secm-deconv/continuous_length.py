"""Reference-only regularization on exact-length joint source probabilities.

Targets and reconstructed spectra are never filtered. This is a deterministic
pushforward of existing reference posterior draws, not an extra posterior fit.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def is_continuous(spec):
    return spec.feature_profile.startswith('continuous_length_')


def smooth_profiles(profiles, spec, n_donors=1):
    if not is_continuous(spec):
        return profiles
    values=np.asarray(profiles,dtype=float)
    if values.ndim not in (1,2) or values.shape[-1]!=len(spec.labels):
        raise ValueError('continuous reference dimensions differ from feature specification')
    if not np.isfinite(values).all() or (values<0).any() or (values.sum(axis=-1)<=0).any():
        raise ValueError('continuous reference probabilities must be finite nonnegative and nonempty')
    if not np.isfinite(n_donors) or n_donors<1:
        raise ValueError('continuous reference requires at least one donor')
    if spec.length_bandwidth_bp==0 and spec.length_conditional_shrinkage==0:
        if not np.allclose(values.sum(axis=-1),1,rtol=1e-8,atol=1e-12):
            raise ValueError('disabled regularization requires normalized reference probabilities, not counts')
        # Strict identity: do not normalize again, add a floor, interpolate,
        # pool length spectra, or alter reference Dirichlet posterior draws.
        return profiles
    stride=(len(spec.gc_edges)-1)*(3 if spec.wps_path else 1)
    if spec.cut_encoder_path:stride*=spec.cut_score_bins+1
    cube=values.reshape(-1,599,stride).copy()
    cube/=cube.sum(axis=(1,2),keepdims=True)
    mass=cube.sum(axis=1,keepdims=True)
    smooth=(gaussian_filter1d(cube,sigma=spec.length_bandwidth_bp,axis=1,mode='reflect',truncate=5.)
            if spec.length_bandwidth_bp>0 else cube.copy())
    if spec.length_conditional_shrinkage==0:
        smooth=np.maximum(smooth,np.finfo(float).tiny)
        smooth/=smooth.sum(axis=(1,2),keepdims=True)
        return smooth.reshape(values.shape)
    pooled=smooth.sum(axis=2,keepdims=True)
    pooled=(pooled+1e-6/599)/(1+1e-6)
    # One source donor unit is the default conditional pseudo-evidence, divided
    # by the number of represented source donors. P(z|source) is preserved.
    pseudo=spec.length_conditional_shrinkage/float(n_donors)
    conditional=(smooth+pseudo*pooled)/(mass+pseudo) if pseudo else np.divide(
        smooth,mass,out=np.zeros_like(smooth),where=mass>0)
    # Fixed tiny floor avoids zero densities, including conditional zero support.
    conditional=(conditional+1e-12/599)
    conditional/=conditional.sum(axis=1,keepdims=True)
    joint=conditional*mass
    joint+=np.finfo(float).tiny
    joint/=joint.sum(axis=(1,2),keepdims=True)
    return joint.reshape(values.shape)


def describe(spec):
    if not is_continuous(spec):return None
    return dict(mode='exact_length_v0113',bandwidth_bp=spec.length_bandwidth_bp,
        gaussian_smoothing_enabled=spec.length_bandwidth_bp>0,
        conditional_shrinkage_enabled=spec.length_conditional_shrinkage>0,
        conditional_shrinkage_donor_units=spec.length_conditional_shrinkage,
        length_min_inclusive=1,length_max_exclusive=600,
        observed_counts='integer exact-length x GC x WPS; no smoothing',
        reference_profiles=('unchanged reference posterior draws; basic Dirichlet prior retained' if
            spec.length_bandwidth_bp==0 and spec.length_conditional_shrinkage==0 else
            'optional Gaussian length smoothing and/or conditional shrinkage; explicitly configured'),
        posterior='same transformed reference draws used by infer_group and saved source_weights',
        reconstruction='exact integer length sums of posterior weights; no output smoothing',
        cut_sequence_likelihood=bool(spec.cut_encoder_path),
        cut_sequence_states=(spec.cut_score_bins+1 if spec.cut_encoder_path else 0),
        cut_encoder_sha256=spec.cut_encoder_sha256,
        warning=('No forced length smoothing. Sparse probabilities can fluctuate; validate labelled spike-ins.' if
            spec.length_bandwidth_bp==0 else
            'Kernel can attenuate genuine periodicity. Not a validated biological correction; evaluate labelled spike-ins.'))
