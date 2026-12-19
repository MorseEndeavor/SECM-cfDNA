from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp, xlogy


@dataclass
class PosteriorResult:
    grid: np.ndarray
    mass: np.ndarray
    mean: float
    median: float
    interval: tuple[float, float]
    maternal_feature_probability: np.ndarray
    maternal_profile_mean: np.ndarray
    embryo_profile_mean: np.ndarray
    posterior_predictive_mean: np.ndarray
    reference_draw_ess: float
    reference_fraction_sd: float
    log_evidence: float
    composition_grid: np.ndarray
    composition_mass: np.ndarray
    embryo_mean: float
    embryo_median: float
    embryo_interval: tuple[float, float]
    unknown_mean: float
    unknown_median: float
    unknown_interval: tuple[float, float]
    embryo_feature_probability: np.ndarray
    unknown_feature_probability: np.ndarray
    unknown_profile_mean: np.ndarray
    reference_embryo_fraction_sd: float
    reference_unknown_fraction_sd: float


def dirichlet_parameters(reference_counts, prior_strength=1.0, equal_library_weight=False):
    """Posterior parameters for a shared categorical source profile."""
    counts = np.asarray(reference_counts, dtype=float)
    if counts.ndim != 2 or len(counts) == 0 or (counts < 0).any():
        raise ValueError("reference_counts must be a non-empty nonnegative matrix")
    if np.any(counts.sum(axis=1) <= 0):
        raise ValueError("every reference library must contain at least one eligible fragment")
    if prior_strength <= 0 or not np.isfinite(prior_strength):
        raise ValueError("prior_strength must be positive")
    if equal_library_weight:
        profiles = counts / counts.sum(axis=1, keepdims=True)
        effective_depth = float(np.median(counts.sum(axis=1)))
        pooled = profiles.sum(axis=0) * effective_depth
    else:
        pooled = counts.sum(axis=0)
    return pooled + prior_strength / counts.shape[1]


def hierarchical_reference_draws(reference_counts, donor_labels, draws=256,
                                  prior_strength=1.0, equal_library_weight=False,
                                  seed=42):
    """Draw target-source profiles from an empirical donor hierarchy."""
    counts = np.asarray(reference_counts, dtype=float)
    labels = np.asarray(donor_labels, dtype=str)
    if counts.ndim != 2 or len(counts) == 0 or len(labels) != len(counts):
        raise ValueError("one donor label is required per reference library")
    if draws < 1:
        raise ValueError("draws must be positive")
    donors = list(dict.fromkeys(labels.tolist()))
    alphas = [dirichlet_parameters(counts[labels == donor], prior_strength,
                                   equal_library_weight) for donor in donors]
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, len(donors), size=draws)
    profiles = np.empty((draws, counts.shape[1]), dtype=float)
    for donor_index, alpha in enumerate(alphas):
        positions = np.flatnonzero(selected == donor_index)
        if len(positions):
            profiles[positions] = rng.dirichlet(alpha, len(positions))
    profiles = np.maximum(profiles, np.finfo(float).tiny)
    return profiles / profiles.sum(axis=1, keepdims=True)


def _log_multinomial_kernel(counts, probabilities, likelihood_scale=1.0):
    return likelihood_scale * np.sum(xlogy(counts, probabilities), axis=-1)


def _log_dm_kernel(counts, probabilities, concentration):
    alpha = np.maximum(concentration * probabilities, np.finfo(float).tiny)
    return np.sum(gammaln(counts + alpha) - gammaln(alpha), axis=-1)


def _weighted_quantile(values, mass, probability):
    order = np.argsort(values)
    return float(np.interp(probability, np.cumsum(mass[order]), values[order]))


def _summary(values, mass):
    mean = float(values @ mass)
    return (mean, _weighted_quantile(values, mass, 0.5),
            (_weighted_quantile(values, mass, 0.025),
             _weighted_quantile(values, mass, 0.975)))


def _composition_grid(grid_points, unknown_enabled, simplex_resolution):
    if not unknown_enabled:
        maternal = (np.arange(grid_points)+0.5)/grid_points
        return np.column_stack((maternal, 1-maternal, np.zeros_like(maternal)))
    if simplex_resolution < 10:
        raise ValueError("simplex_resolution must be at least 10")
    points = []
    denominator = simplex_resolution+1.5
    for maternal_index in range(simplex_resolution+1):
        for unknown_index in range(simplex_resolution+1-maternal_index):
            maternal = (maternal_index+0.5)/denominator
            unknown = (unknown_index+0.5)/denominator
            embryo = (simplex_resolution-maternal_index-unknown_index+0.5)/denominator
            points.append((maternal, embryo, unknown))
    return np.asarray(points)


def _normalize_draws(draws, expected, name):
    values = np.asarray(draws, dtype=float)
    if values.shape != expected:
        raise ValueError(f"{name} profile draws must have shape {expected}")
    if np.any(values < 0) or not np.allclose(values.sum(axis=1), 1):
        raise ValueError(f"{name} profile draws must be nonnegative and sum to one")
    values = np.maximum(values, np.finfo(float).tiny)
    return values/values.sum(axis=1, keepdims=True)


def infer_group(target_counts, spike_fractions, maternal_alpha, embryo_alpha, *,
                reference_draws=256, grid_points=2001, prior_a=1.0, prior_b=1.0,
                likelihood="multinomial", effective_n=None, dm_concentration=1000.0,
                seed=42, maternal_profile_draws=None, embryo_profile_draws=None,
                reference_coupling="cut", unknown_alpha=None,
                unknown_profile_draws=None, prior_unknown=1.0,
                simplex_resolution=100, chunk_size=256, workers=1, engine="optimized"):
    """Infer a two- or three-source composition and feature responsibilities.

    With an unknown reference, the base composition (M,E,U) has a Dirichlet
    prior. A physical maternal spike-in s gives total fractions
    (s+(1-s)M, (1-s)E, (1-s)U).
    """
    target_counts = np.asarray(target_counts, dtype=float)
    spike_fractions = np.asarray(spike_fractions, dtype=float)
    maternal_alpha = np.asarray(maternal_alpha, dtype=float)
    embryo_alpha = np.asarray(embryo_alpha, dtype=float)
    unknown_enabled = unknown_alpha is not None
    if unknown_enabled:
        unknown_alpha = np.asarray(unknown_alpha, dtype=float)
    n_features = len(maternal_alpha)
    if (target_counts.ndim != 2 or target_counts.shape[1] != n_features or
            len(embryo_alpha) != n_features or
            (unknown_enabled and len(unknown_alpha) != n_features)):
        raise ValueError("target and reference dimensions differ")
    if len(target_counts) != len(spike_fractions) or not np.all((spike_fractions >= 0) & (spike_fractions < 1)):
        raise ValueError("one spike fraction in [0,1) is required per target")
    if reference_draws < 32 or grid_points < 201 or min(prior_a, prior_b, prior_unknown) <= 0:
        raise ValueError("reference_draws>=32, grid_points>=201 and positive composition priors required")
    if likelihood not in {"multinomial", "dirichlet_multinomial"}:
        raise ValueError("unsupported likelihood")
    if reference_coupling not in {"cut", "joint"}:
        raise ValueError("reference_coupling must be cut or joint")
    if likelihood == "dirichlet_multinomial" and dm_concentration <= 0:
        raise ValueError("dm_concentration must be positive")
    if effective_n is not None and (effective_n <= 0 or not np.isfinite(effective_n)):
        raise ValueError("effective_n must be positive")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    if workers < 1 or int(workers) != workers:
        raise ValueError("workers must be a positive integer")
    if engine not in {"optimized", "legacy"}:
        raise ValueError("engine must be optimized or legacy")

    rng = np.random.default_rng(seed)
    expected = (reference_draws, n_features)
    if (maternal_profile_draws is None) != (embryo_profile_draws is None):
        raise ValueError("maternal and embryo profile draws must be supplied together")
    if unknown_enabled and unknown_profile_draws is None and maternal_profile_draws is not None:
        raise ValueError("unknown profile draws are required with supplied known-source draws")
    if not unknown_enabled and unknown_profile_draws is not None:
        raise ValueError("unknown_alpha is required with unknown profile draws")
    if maternal_profile_draws is None:
        maternal = rng.dirichlet(maternal_alpha, reference_draws)
        embryo = rng.dirichlet(embryo_alpha, reference_draws)
        unknown = rng.dirichlet(unknown_alpha, reference_draws) if unknown_enabled else None
    else:
        maternal, embryo = maternal_profile_draws, embryo_profile_draws
        unknown = unknown_profile_draws if unknown_enabled else None
    maternal = _normalize_draws(maternal, expected, "maternal")
    embryo = _normalize_draws(embryo, expected, "embryo")
    if unknown_enabled:
        unknown = _normalize_draws(unknown, expected, "unknown")

    composition = _composition_grid(grid_points, unknown_enabled, simplex_resolution)
    n_points = len(composition)
    log_prior = ((prior_a-1)*np.log(composition[:, 0]) +
                 (prior_b-1)*np.log(composition[:, 1]))
    if unknown_enabled:
        log_prior += (prior_unknown-1)*np.log(composition[:, 2])
    log_joint = np.empty((reference_draws, n_points), dtype=float)
    totals = target_counts.sum(axis=1)

    if engine == "legacy":
        for draw in range(reference_draws):
            log_likelihood = np.zeros(n_points)
            for sample_index, counts in enumerate(target_counts):
                spike = spike_fractions[sample_index]
                fractions = (1-spike)*composition.copy()
                fractions[:, 0] += spike
                for first in range(0, n_points, chunk_size):
                    last = min(first+chunk_size, n_points)
                    local = fractions[first:last]
                    q = local[:, 0, None]*maternal[draw] + local[:, 1, None]*embryo[draw]
                    if unknown_enabled:
                        q += local[:, 2, None]*unknown[draw]
                    if likelihood == "multinomial":
                        scale = min(1.0, effective_n/totals[sample_index]) if effective_n is not None else 1.0
                        log_likelihood[first:last] += _log_multinomial_kernel(counts, q, scale)
                    else:
                        log_likelihood[first:last] += _log_dm_kernel(counts, q, dm_concentration)
            log_joint[draw] = log_likelihood+log_prior

    else:
        from .fast_grid import grid_log_likelihood
        log_joint = grid_log_likelihood(
            target_counts, spike_fractions, composition, maternal, embryo, unknown,
            likelihood, effective_n, dm_concentration, chunk_size, workers)
        log_joint += log_prior

    normalization = logsumexp(log_joint)
    if reference_coupling == "cut":
        conditional_norm = logsumexp(log_joint, axis=1, keepdims=True)
        joint_mass = np.exp(log_joint-conditional_norm)/reference_draws
    else:
        joint_mass = np.exp(log_joint-normalization)
    joint_mass /= joint_mass.sum()
    composition_mass = joint_mass.sum(axis=0)
    composition_mass /= composition_mass.sum()
    maternal_mean, maternal_median, maternal_interval = _summary(composition[:, 0], composition_mass)
    embryo_mean, embryo_median, embryo_interval = _summary(composition[:, 1], composition_mass)
    unknown_mean, unknown_median, unknown_interval = _summary(composition[:, 2], composition_mass)
    maternal_grid, inverse = np.unique(composition[:, 0], return_inverse=True)
    maternal_mass = np.bincount(inverse, weights=composition_mass, minlength=len(maternal_grid))
    maternal_mass /= maternal_mass.sum()
    draw_mass = joint_mass.sum(axis=1)
    reference_draw_ess = float(1/np.sum(draw_mass**2))
    conditional_mass = np.divide(joint_mass, draw_mass[:, None], out=np.zeros_like(joint_mass),
                                 where=draw_mass[:, None] > 0)
    draw_means = conditional_mass@composition
    means = np.array([maternal_mean, embryo_mean, unknown_mean])
    reference_sds = np.sqrt(np.sum(draw_mass[:, None]*(draw_means-means)**2, axis=0))

    shape = target_counts.shape
    maternal_probability = np.zeros(shape)
    embryo_probability = np.zeros(shape)
    unknown_probability = np.zeros(shape)
    predictive = np.zeros(shape)
    if engine == "legacy":
        for draw in range(reference_draws):
            for first in range(0, n_points, chunk_size):
                last = min(first+chunk_size, n_points)
                base = composition[first:last]
                posterior_weight = joint_mass[draw, first:last]
                if posterior_weight.sum() < 1e-15:
                    continue
                for sample_index in range(len(target_counts)):
                    spike = spike_fractions[sample_index]
                    fractions = (1-spike)*base.copy()
                    fractions[:, 0] += spike
                    m_part = fractions[:, 0, None]*maternal[draw]
                    e_part = fractions[:, 1, None]*embryo[draw]
                    u_part = (fractions[:, 2, None]*unknown[draw] if unknown_enabled
                              else np.zeros_like(m_part))
                    q = m_part+e_part+u_part
                    weight = posterior_weight[:, None]
                    maternal_probability[sample_index] += np.sum(weight*m_part/q, axis=0)
                    embryo_probability[sample_index] += np.sum(weight*e_part/q, axis=0)
                    unknown_probability[sample_index] += np.sum(weight*u_part/q, axis=0)
                    predictive[sample_index] += np.sum(weight*q, axis=0)

    else:
        from .fast_grid import grid_allocations
        maternal_probability, embryo_probability, unknown_probability, predictive = grid_allocations(
            spike_fractions, composition, joint_mass, maternal, embryo, unknown,
            chunk_size, workers)

    maternal_profile = np.tile(draw_mass@maternal, (len(target_counts), 1))
    embryo_profile = np.tile(draw_mass@embryo, (len(target_counts), 1))
    unknown_vector = draw_mass@unknown if unknown_enabled else np.zeros(n_features)
    unknown_profile = np.tile(unknown_vector, (len(target_counts), 1))
    source_sum = maternal_probability+embryo_probability+unknown_probability
    maternal_probability /= source_sum
    embryo_probability /= source_sum
    unknown_probability /= source_sum

    return PosteriorResult(
        grid=maternal_grid, mass=maternal_mass, mean=maternal_mean,
        median=maternal_median, interval=maternal_interval,
        maternal_feature_probability=np.clip(maternal_probability, 0, 1),
        maternal_profile_mean=maternal_profile, embryo_profile_mean=embryo_profile,
        posterior_predictive_mean=predictive, reference_draw_ess=reference_draw_ess,
        reference_fraction_sd=float(reference_sds[0]),
        log_evidence=float(normalization-np.log(reference_draws)-np.log(n_points)),
        composition_grid=composition, composition_mass=composition_mass,
        embryo_mean=embryo_mean, embryo_median=embryo_median,
        embryo_interval=embryo_interval, unknown_mean=unknown_mean,
        unknown_median=unknown_median, unknown_interval=unknown_interval,
        embryo_feature_probability=np.clip(embryo_probability, 0, 1),
        unknown_feature_probability=np.clip(unknown_probability, 0, 1),
        unknown_profile_mean=unknown_profile,
        reference_embryo_fraction_sd=float(reference_sds[1]),
        reference_unknown_fraction_sd=float(reference_sds[2]))


def js_divergence(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    midpoint = (p+q)/2
    p_ratio = np.divide(p, midpoint, out=np.ones_like(p), where=midpoint > 0)
    q_ratio = np.divide(q, midpoint, out=np.ones_like(q), where=midpoint > 0)
    return float(0.5*np.sum(xlogy(p, p_ratio)) + 0.5*np.sum(xlogy(q, q_ratio)))


def total_variation(p, q):
    return float(0.5*np.abs(np.asarray(p)-np.asarray(q)).sum())
