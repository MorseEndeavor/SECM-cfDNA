from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .batch_model import (_profiles_by_batch, estimate_batch_prior_strength)
from .model import hierarchical_reference_draws, total_variation
from .io import load_bundle, sha256, write_json, write_tsv


@dataclass
class DecontaminationResult:
    embryo_profile_draws: np.ndarray
    contamination_draws: np.ndarray
    embryo_ids: list[int]
    posterior_predictive_tv: np.ndarray
    effective_counts: np.ndarray
    prior_means: np.ndarray
    prior_strengths: np.ndarray
    contamination_ess: np.ndarray
    batch_model: str = "off"
    target_batch: str = ""
    batch_mode: str = "off"
    batch_prior_strength: float = np.nan
    batch_shrinkage_weight: float = np.nan
    same_batch_libraries: int = 0
    observed_batches: tuple[str, ...] = ()
    global_to_target_tv: float = np.nan
    max_between_batch_tv: float = np.nan


def _effective_sample_size(values):
    values = np.asarray(values, float)
    centered = values-values.mean()
    variance = float(centered@centered/len(values))
    if variance <= 0:
        return float(len(values))
    correlations = []
    for lag in range(1, min(len(values)//2, 1000)):
        correlation = float(centered[:-lag]@centered[lag:] /
                            ((len(values)-lag)*variance))
        if correlation <= 0:
            break
        correlations.append(correlation)
    return float(min(len(values), len(values)/(1+2*sum(correlations))))


def _prior_parameters(row, default_mean, default_strength):
    raw_mean = row.get("contamination_prior_mean", "")
    raw_strength = row.get("contamination_prior_strength", "")
    mean = default_mean if raw_mean in {None, ""} else float(raw_mean)
    strength = default_strength if raw_strength in {None, ""} else float(raw_strength)
    if not np.isfinite(mean) or not 0 < mean < 1:
        raise ValueError(f"{row['sample']}: contamination_prior_mean must be in (0,1)")
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError(f"{row['sample']}: contamination_prior_strength must be positive")
    return mean*strength, (1-mean)*strength


def _tempered_counts(counts, effective_n, rng):
    counts = np.asarray(counts, dtype=float)
    result = np.empty_like(counts, dtype=np.int64)
    depths = np.empty(len(counts), dtype=np.int64)
    for i, row in enumerate(counts):
        depth = int(row.sum())
        target = depth if effective_n is None else int(min(depth, round(effective_n)))
        target = max(target, 1)
        result[i] = rng.multinomial(target, row/row.sum())
        depths[i] = target
    return result, depths


def decontaminate_embryo_references(reference_counts, reference_manifest,
                                    embryo_ids, *, draws=256,
                                    prior_strength=1.0,
                                    effective_n=10000,
                                    burn_in=100, thin=1, seed=42,
                                    default_prior_mean=0.05,
                                    default_prior_strength=2.0,
                                    equal_library_weight=False,
                                    batch_model="off", target_batch=None,
                                    batch_prior_strength="auto",
                                    batch_effective_n=1000.0,
                                    batch_global_strength=1000.0):
    """Infer latent stage-embryo profiles and maternal contamination.

    Embryo references must all belong to the same stage. Each reference uses a
    paired maternal profile when available and otherwise a population profile.
    Target-patient exclusion is performed by the caller before this function.
    """
    embryo_ids = list(embryo_ids)
    if not embryo_ids:
        raise ValueError("at least one embryo reference is required")
    if draws < 32 or burn_in < 0 or thin < 1:
        raise ValueError("draws>=32, burn_in>=0 and thin>=1 required")
    if effective_n is not None and (not np.isfinite(effective_n) or effective_n <= 0):
        raise ValueError("decontamination effective_n must be positive")
    if batch_model not in {"off", "hierarchical"}:
        raise ValueError("batch_model must be off or hierarchical")
    if (not np.all(np.isfinite([batch_effective_n, batch_global_strength])) or
            batch_effective_n <= 0 or batch_global_strength <= 0):
        raise ValueError("batch hierarchy strengths must be positive")
    stages = {reference_manifest[i]["stage"] for i in embryo_ids}
    if len(stages) != 1:
        raise ValueError("embryo decontamination must be stage-specific")
    maternal_ids = [i for i, row in enumerate(reference_manifest)
                    if row["role"] == "maternal_reference"]
    if not maternal_ids:
        raise ValueError("embryo decontamination requires maternal references")
    n_features = reference_counts.shape[1]
    rng = np.random.default_rng(seed)
    local_counts, depths = _tempered_counts(reference_counts[embryo_ids], effective_n, rng)

    total_iterations = burn_in+draws*thin
    maternal_profiles = []
    for local, embryo_id in enumerate(embryo_ids):
        patient = reference_manifest[embryo_id]["patient"]
        paired = [i for i in maternal_ids if reference_manifest[i]["patient"] == patient]
        selected = paired or maternal_ids
        labels = [reference_manifest[i]["patient"] for i in selected]
        maternal_profiles.append(hierarchical_reference_draws(
            reference_counts[selected], labels, total_iterations,
            prior_strength, equal_library_weight,
            seed+1009*(local+1)))
    maternal_profiles = np.stack(maternal_profiles, axis=1)  # iteration x library x feature

    prior_ab = np.asarray([
        _prior_parameters(reference_manifest[i], default_prior_mean,
                          default_prior_strength) for i in embryo_ids])
    rho = prior_ab[:, 0]/prior_ab.sum(axis=1)
    # Initialize from the least-contaminated prior-weighted libraries.
    weights = np.maximum(1-rho, 1e-6)
    embryo_profile = (weights[:, None]*
                       (local_counts/local_counts.sum(axis=1, keepdims=True))).sum(axis=0)
    embryo_profile = np.maximum(embryo_profile, np.finfo(float).tiny)
    embryo_profile /= embryo_profile.sum()
    embryo_alpha0 = np.full(n_features, prior_strength/n_features)

    library_batches = np.asarray(
        [reference_manifest[i]["batch"] for i in embryo_ids], dtype=str)
    observed_batches = tuple(sorted(set(library_batches.tolist())))
    hierarchical_active = batch_model == "hierarchical" and len(observed_batches) >= 2
    batch_profiles = {}
    kappa = np.nan
    if hierarchical_active:
        raw_profiles = _profiles_by_batch(
            local_counts,
            [reference_manifest[i]["patient"] for i in embryo_ids],
            library_batches)
        kappa = (estimate_batch_prior_strength(raw_profiles)
                 if batch_prior_strength == "auto" else float(batch_prior_strength))
        if not np.isfinite(kappa) or kappa <= 0:
            raise ValueError("batch_prior_strength must be 'auto' or positive")
        batch_profiles = {batch: profile.copy() for batch, profile in raw_profiles.items()}
    target_batch = "" if target_batch is None else str(target_batch)
    same_batch_libraries = int(np.sum(library_batches == target_batch)) if target_batch else 0
    batch_mode = ("off" if batch_model == "off" else
                  "single_batch_pooled" if not hierarchical_active else
                  "observed_batch" if same_batch_libraries else
                  "global_audit" if not target_batch else
                  "unseen_batch_prior_predictive")

    stored_profiles = np.empty((draws, n_features), dtype=float)
    stored_global_profiles = np.empty((draws, n_features), dtype=float)
    stored_rho = np.empty((draws, len(embryo_ids)), dtype=float)
    stored = 0
    predictive_profile_sum = {batch: np.zeros(n_features) for batch in observed_batches}
    for iteration in range(total_iterations):
        embryo_allocations = np.zeros((len(embryo_ids), n_features), dtype=np.int64)
        for j in range(len(embryo_ids)):
            maternal = maternal_profiles[iteration, j]
            local_embryo = (batch_profiles[library_batches[j]]
                             if hierarchical_active else embryo_profile)
            q = rho[j]*maternal+(1-rho[j])*local_embryo
            responsibility = np.divide(rho[j]*maternal, q,
                                       out=np.zeros_like(q), where=q > 0)
            maternal_counts = rng.binomial(local_counts[j], np.clip(responsibility, 0, 1))
            embryo_allocations[j] = local_counts[j]-maternal_counts
            maternal_total = int(maternal_counts.sum())
            embryo_total = int(embryo_allocations[j].sum())
            rho[j] = rng.beta(prior_ab[j, 0]+maternal_total,
                              prior_ab[j, 1]+embryo_total)
        if hierarchical_active:
            allocation_profiles = {}
            for batch in observed_batches:
                pooled = embryo_allocations[library_batches == batch].sum(axis=0)
                if pooled.sum() <= 0:
                    allocation_profiles[batch] = batch_profiles[batch]
                else:
                    allocation_profiles[batch] = pooled/pooled.sum()
            global_center = np.mean(list(allocation_profiles.values()), axis=0)
            embryo_profile = rng.dirichlet(
                embryo_alpha0+batch_global_strength*global_center)
            for batch in observed_batches:
                batch_profiles[batch] = rng.dirichlet(
                    kappa*embryo_profile +
                    batch_effective_n*allocation_profiles[batch])
        else:
            embryo_profile = rng.dirichlet(
                embryo_alpha0+embryo_allocations.sum(axis=0))
        if iteration >= burn_in and (iteration-burn_in) % thin == 0:
            if hierarchical_active and target_batch:
                stored_profiles[stored] = (batch_profiles[target_batch]
                    if target_batch in batch_profiles else
                    rng.dirichlet(kappa*embryo_profile))
            else:
                stored_profiles[stored] = embryo_profile
            stored_global_profiles[stored] = embryo_profile
            stored_rho[stored] = rho
            if hierarchical_active:
                for batch in observed_batches:
                    predictive_profile_sum[batch] += batch_profiles[batch]
            stored += 1

    mean_embryo = stored_profiles.mean(axis=0)
    mean_rho = stored_rho.mean(axis=0)
    predictive_tv = np.empty(len(embryo_ids))
    for j in range(len(embryo_ids)):
        mean_maternal = maternal_profiles[burn_in:, j].mean(axis=0)
        if hierarchical_active:
            mean_local_embryo = predictive_profile_sum[library_batches[j]]/draws
        else:
            mean_local_embryo = mean_embryo
        predicted = mean_rho[j]*mean_maternal+(1-mean_rho[j])*mean_local_embryo
        observed = reference_counts[embryo_ids[j]]/reference_counts[embryo_ids[j]].sum()
        predictive_tv[j] = total_variation(observed, predicted)
    mean_batch_profiles = ({batch: values/draws
                            for batch, values in predictive_profile_sum.items()}
                           if hierarchical_active else {})
    batch_values = list(mean_batch_profiles.values())
    max_batch_tv = max((total_variation(left, right)
                        for i, left in enumerate(batch_values)
                        for right in batch_values[i+1:]), default=0.0)
    return DecontaminationResult(
        embryo_profile_draws=stored_profiles,
        contamination_draws=stored_rho,
        embryo_ids=embryo_ids,
        posterior_predictive_tv=predictive_tv,
        effective_counts=depths,
        prior_means=prior_ab[:, 0]/prior_ab.sum(axis=1),
        prior_strengths=prior_ab.sum(axis=1),
        contamination_ess=np.asarray([
            _effective_sample_size(stored_rho[:, j])
            for j in range(stored_rho.shape[1])]),
        batch_model=batch_model, target_batch=target_batch,
        batch_mode=batch_mode, batch_prior_strength=float(kappa),
        batch_shrinkage_weight=(float(batch_effective_n/(batch_effective_n+kappa))
                                if hierarchical_active and same_batch_libraries
                                else 0.0 if batch_model == "hierarchical" else np.nan),
        same_batch_libraries=same_batch_libraries,
        observed_batches=observed_batches,
        global_to_target_tv=total_variation(
            stored_global_profiles.mean(axis=0), stored_profiles.mean(axis=0)),
        max_between_batch_tv=float(max_batch_tv))


def summarize_decontamination(result, reference_manifest, target_base_id):
    rows = []
    for local, reference_id in enumerate(result.embryo_ids):
        values = result.contamination_draws[:, local]
        row = reference_manifest[reference_id]
        rows.append([
            target_base_id, row["sample"], row["stage"], row["patient"], row["batch"],
            float(values.mean()), float(np.median(values)),
            float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975)),
            int(result.effective_counts[local]),
            float(result.posterior_predictive_tv[local]),
            float(result.contamination_ess[local]),
            float(result.prior_means[local]),
            float(result.prior_strengths[local])])
    return rows


def audit_reference_bundle(bundle, output, *, draws=256, prior_strength=1.0,
                           effective_n=10000, burn_in=100, thin=1, seed=42,
                           default_prior_mean=0.05,
                           default_prior_strength=2.0,
                           equal_library_weight=False,
                           batch_model="hierarchical",
                           batch_prior_strength="auto",
                           batch_effective_n=1000.0,
                           batch_global_strength=1000.0):
    """Estimate contamination for all embryo references, stage by stage."""
    if (Path(bundle)/'joint_raw.json').exists() or (Path(bundle)/'joint_transform.json').exists():
        raise ValueError('joint audit requires audit-references --bundle reference_features --model trained_reference; root counts are reconstruction totals')
    manifest, counts, _ = load_bundle(bundle)
    stages = sorted({row["stage"] for row in manifest
                     if row["role"] == "embryo_reference"})
    if not stages:
        raise ValueError("no embryo_reference libraries")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, arrays = [], {}
    for stage in stages:
        ids = [i for i, row in enumerate(manifest)
               if row["role"] == "embryo_reference" and row["stage"] == stage]
        result = decontaminate_embryo_references(
            counts, manifest, ids, draws=draws, prior_strength=prior_strength,
            effective_n=effective_n, burn_in=burn_in, thin=thin,
            seed=seed+sum(map(ord, stage)), default_prior_mean=default_prior_mean,
            default_prior_strength=default_prior_strength,
            equal_library_weight=equal_library_weight,
            batch_model=batch_model,
            batch_prior_strength=batch_prior_strength,
            batch_effective_n=batch_effective_n,
            batch_global_strength=batch_global_strength)
        rows.extend(summarize_decontamination(result, manifest, "GLOBAL_AUDIT"))
        safe_stage = "".join(character if character.isalnum() else "_" for character in stage)
        arrays[f"embryo_profile_draws__{safe_stage}"] = result.embryo_profile_draws
        arrays[f"contamination_draws__{safe_stage}"] = result.contamination_draws
        arrays[f"reference_samples__{safe_stage}"] = np.asarray(
            [manifest[i]["sample"] for i in ids])
    fields = ["target_base_id", "reference_sample", "stage", "patient", "batch",
              "contamination_mean", "contamination_median", "ci_low", "ci_high",
              "effective_fragments", "posterior_predictive_tv", "contamination_ess",
              "prior_mean", "prior_strength"]
    write_tsv(output/"embryo_reference_contamination.tsv", fields, rows)
    np.savez_compressed(output/"decontaminated_embryo_profiles.npz", **arrays)
    metadata = {
        "model_type": "secm_reference_decontamination_audit",
        "bundle": str(Path(bundle).resolve()),
        "settings": {"draws": draws, "prior_strength": prior_strength,
                     "effective_n": effective_n, "burn_in": burn_in,
                     "thin": thin, "seed": seed,
                     "default_prior_mean": default_prior_mean,
                     "default_prior_strength": default_prior_strength,
                     "equal_library_weight": equal_library_weight,
                     "batch_model": batch_model,
                     "batch_prior_strength": batch_prior_strength,
                     "batch_effective_n": batch_effective_n,
                     "batch_global_strength": batch_global_strength},
        "stages": stages,
        "bundle_hashes": {name: sha256(Path(bundle)/name)
                          for name in ["counts.npz", "manifest.tsv", "features.json"]},
        "interpretation": (
            "Reference-only audit. These global profiles are diagnostic; target inference "
            "re-estimates profiles after excluding the target patient.")}
    write_json(output/"reference_decontamination_model.json", metadata)
    return rows
