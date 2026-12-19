from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import total_variation


@dataclass
class BatchProfileResult:
    """Posterior draws and diagnostics for one source in one target batch."""

    profile_draws: np.ndarray
    global_profile_draws: np.ndarray
    target_batch: str
    mode: str
    observed_batches: tuple[str, ...]
    same_batch_libraries: int
    same_batch_donors: int
    batch_prior_strength: float
    batch_effective_n: float
    shrinkage_weight: float
    global_to_target_tv: float
    max_between_batch_tv: float


def _profiles_by_batch(counts, donors, batches):
    """Return donor-balanced profiles for each batch.

    Replicate libraries from one donor are first pooled. Donors and batches then
    receive equal weight, so sequencing depth and replicate count cannot define
    the population profile.
    """
    counts = np.asarray(counts, float)
    donors = np.asarray(donors, str)
    batches = np.asarray(batches, str)
    if counts.ndim != 2 or not len(counts) or len(donors) != len(counts) or len(batches) != len(counts):
        raise ValueError("counts, donor labels and batch labels must have matching non-empty rows")
    if np.any(counts < 0) or np.any(counts.sum(axis=1) <= 0):
        raise ValueError("reference libraries must have positive nonnegative counts")
    answer = {}
    for batch in dict.fromkeys(batches.tolist()):
        positions = np.flatnonzero(batches == batch)
        donor_profiles = []
        for donor in dict.fromkeys(donors[positions].tolist()):
            pooled = counts[positions[donors[positions] == donor]].sum(axis=0)
            donor_profiles.append(pooled/pooled.sum())
        answer[batch] = np.mean(donor_profiles, axis=0)
    return answer


def estimate_batch_prior_strength(batch_profiles, fallback=100.0,
                                  lower=2.0, upper=1e6):
    """Empirical-Bayes Dirichlet concentration from between-batch dispersion."""
    profiles = np.asarray(list(batch_profiles.values()), float)
    if len(profiles) < 2:
        return float(fallback)
    center = profiles.mean(axis=0)
    dispersion = float(np.mean(np.sum((profiles-center)**2, axis=1)))
    numerator = max(float(1-np.sum(center**2)), np.finfo(float).eps)
    if dispersion <= np.finfo(float).eps:
        return float(upper)
    estimate = numerator/dispersion-1
    return float(np.clip(estimate, lower, upper))


def hierarchical_batch_reference_draws(
        population_counts, population_donors, population_batches,
        target_batch, *, local_counts=None, local_donors=None,
        local_batches=None, draws=256, prior_strength=1.0,
        batch_prior_strength="auto", batch_effective_n=1000.0,
        global_strength=1000.0, seed=42):
    """Draw a source profile through global -> batch hierarchy.

    The global profile is learned with equal batch and donor weights. A target
    batch profile has prior ``Dirichlet(kappa * global_profile)`` and is updated
    by a capped donor-balanced pseudo-count from eligible target-batch reference
    libraries. For an unseen batch the prior predictive distribution is used,
    which widens uncertainty instead of silently substituting another batch.
    """
    population_counts = np.asarray(population_counts, float)
    if draws < 1:
        raise ValueError("draws must be positive")
    if (not np.all(np.isfinite([prior_strength, batch_effective_n, global_strength])) or
            prior_strength <= 0 or batch_effective_n <= 0 or global_strength <= 0):
        raise ValueError("batch hierarchy strengths must be positive")
    population_profiles = _profiles_by_batch(
        population_counts, population_donors, population_batches)
    observed_batches = tuple(sorted(population_profiles))
    global_mean = np.mean(list(population_profiles.values()), axis=0)
    global_mean = np.maximum(global_mean, np.finfo(float).tiny)
    global_mean /= global_mean.sum()
    if batch_prior_strength == "auto":
        kappa = estimate_batch_prior_strength(population_profiles)
    else:
        kappa = float(batch_prior_strength)
        if not np.isfinite(kappa) or kappa <= 0:
            raise ValueError("batch_prior_strength must be 'auto' or positive")

    rng = np.random.default_rng(seed)
    n_features = population_counts.shape[1]
    global_alpha = global_strength*global_mean + prior_strength/n_features
    global_draws = rng.dirichlet(global_alpha, draws)

    if local_counts is None:
        local_counts = population_counts
        local_donors = population_donors
        local_batches = population_batches
    local_counts = np.asarray(local_counts, float)
    local_donors = np.asarray(local_donors, str)
    local_batches = np.asarray(local_batches, str)
    same = np.flatnonzero(local_batches == str(target_batch))
    if len(same):
        local_profile = _profiles_by_batch(
            local_counts[same], local_donors[same], local_batches[same])[str(target_batch)]
        evidence = float(batch_effective_n)
        alphas = kappa*global_draws + evidence*local_profile[None, :]
        mode = ("observed_batch" if len(observed_batches) >= 2
                else "single_batch_pooled")
        same_donors = len(set(local_donors[same].tolist()))
    else:
        evidence = 0.0
        alphas = kappa*global_draws
        mode = "unseen_batch_prior_predictive"
        same_donors = 0
    profile_draws = np.vstack([rng.dirichlet(alpha) for alpha in alphas])
    target_mean = profile_draws.mean(axis=0)
    batch_values = list(population_profiles.values())
    max_tv = max((total_variation(left, right)
                  for i, left in enumerate(batch_values)
                  for right in batch_values[i+1:]), default=0.0)
    return BatchProfileResult(
        profile_draws=profile_draws,
        global_profile_draws=global_draws,
        target_batch=str(target_batch),
        mode=mode,
        observed_batches=observed_batches,
        same_batch_libraries=int(len(same)),
        same_batch_donors=int(same_donors),
        batch_prior_strength=float(kappa),
        batch_effective_n=evidence,
        shrinkage_weight=float(evidence/(evidence+kappa)),
        global_to_target_tv=total_variation(global_draws.mean(axis=0), target_mean),
        max_between_batch_tv=float(max_tv))


def summarize_batch_profile(base_id, source, result):
    return [
        base_id, source, result.target_batch, result.mode,
        ",".join(result.observed_batches), len(result.observed_batches),
        result.same_batch_libraries, result.same_batch_donors,
        result.batch_prior_strength, result.batch_effective_n,
        result.shrinkage_weight, result.global_to_target_tv,
        result.max_between_batch_tv]
