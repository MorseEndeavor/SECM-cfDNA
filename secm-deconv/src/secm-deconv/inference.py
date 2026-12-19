from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from .batch_model import (hierarchical_batch_reference_draws,
                          summarize_batch_profile)
from .shared_batch import fit_shared_calibration
from .features import FeatureSpec
from .features import validate_cut_manifest
from .continuous_length import is_continuous, smooth_profiles, describe as describe_continuous
from .io import load_bundle, write_json, write_tsv, sha256
from .checkpoints import CheckpointStore, fingerprint
from .model import (PosteriorResult, dirichlet_parameters, hierarchical_reference_draws,
                    infer_group, js_divergence, total_variation)
from .reference_model import load_reference_model, train_reference_model
from .reference_decontamination import (DecontaminationResult, decontaminate_embryo_references,
                                        summarize_decontamination)


def _indices(manifest, role, stage=None, patient=None, batch=None):
    answer = []
    for i, row in enumerate(manifest):
        if row["role"] != role:
            continue
        if stage is not None and row["stage"] != stage:
            continue
        if patient is not None and row["patient"] != patient:
            continue
        if batch is not None and row["batch"] != batch:
            continue
        answer.append(i)
    return answer


def maternal_reference_ids(manifest, target, matching):
    strategy = {"patient": "paired", "all": "population"}.get(matching, matching)
    if strategy not in {"auto", "paired", "batch", "population"}:
        raise ValueError("maternal reference strategy must be auto, paired, batch, or population")
    paired = _indices(manifest, "maternal_reference", patient=target["patient"])
    batch = _indices(manifest, "maternal_reference", batch=target["batch"])
    population = _indices(manifest, "maternal_reference")
    if strategy == "paired":
        return paired, "paired"
    if strategy == "batch":
        return batch, "batch_population"
    if strategy == "population":
        return population, "population"
    if paired:
        return paired, "paired"
    if batch:
        return batch, "batch_population"
    return population, "population"


def _stable_seed(seed, *values):
    payload = "\x1f".join([str(seed), *map(str, values)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _validate_unknown_mode(mode, blank_ids):
    if mode not in {"off", "auto", "reference", "residual"}:
        raise ValueError("unknown_component must be off, auto, reference, or residual")
    if mode == "reference" and not blank_ids:
        raise ValueError("unknown-component=reference requires at least one blank_reference library")


def _known_mixture_residual(counts, maternal, embryo, residual_z):
    """Positive category excess after the best two-source multinomial fit."""
    counts = np.asarray(counts, float)
    active = counts > 0
    def objective(fraction):
        q = fraction*maternal[active]+(1-fraction)*embryo[active]
        return -float(np.sum(counts[active]*np.log(np.maximum(q, np.finfo(float).tiny))))
    fitted = float(minimize_scalar(objective, bounds=(0, 1), method="bounded").x)
    predicted = counts.sum()*(fitted*maternal+(1-fitted)*embryo)
    excess = np.maximum(counts-predicted-residual_z*np.sqrt(predicted+1), 0)
    return excess, fitted


def _residual_reference_bank(manifest, counts, reference_manifest, reference_counts,
                             matching, prior_strength, equal_library_weight,
                             residual_z, residual_min_fraction,
                             maternal_profile_provider=None,
                             embryo_profile_provider=None, progress=None,
                             profile_transform=None):
    """Learn candidate unknown profiles from one least-spiked library per base.

    The bank is later filtered leave-one-patient-out for each inferred group.
    """
    grouped = defaultdict(list)
    for i, row in enumerate(manifest):
        if row["role"] == "mixed":
            grouped[row["base_id"]].append(i)
    bank = []
    for number, (base_id, ids) in enumerate(sorted(grouped.items()), 1):
        if progress is not None and (number == 1 or number % 25 == 0):
            progress(f"Residual preparation {number}/{len(grouped)}")
        i = min(ids, key=lambda j: float(manifest[j]["spike_fraction"]))
        target = manifest[i]
        m_ids, _ = maternal_reference_ids(reference_manifest, target, matching)
        e_ids = [j for j in _indices(reference_manifest, "embryo_reference", stage=target["stage"])
                 if reference_manifest[j]["patient"] != target["patient"]]
        if not m_ids or not e_ids:
            continue
        maternal = (maternal_profile_provider(target, m_ids)
                    if maternal_profile_provider is not None else
                    dirichlet_parameters(reference_counts[m_ids], prior_strength,
                                         equal_library_weight))
        embryo = (embryo_profile_provider(target, e_ids)
                   if embryo_profile_provider is not None else
                   dirichlet_parameters(reference_counts[e_ids], prior_strength,
                                        equal_library_weight))
        maternal /= maternal.sum()
        embryo /= embryo.sum()
        if profile_transform is not None:
            maternal=profile_transform(maternal,m_ids)
            embryo=profile_transform(embryo,e_ids)
        excess, fitted = _known_mixture_residual(counts[i], maternal, embryo, residual_z)
        excess_fraction = float(excess.sum()/counts[i].sum())
        if excess_fraction < residual_min_fraction:
            continue
        bank.append({"base_id": base_id, "patient": target["patient"],
                     "sample": target["sample"], "stage": target["stage"],
                     "batch": target["batch"],
                     "counts": excess, "excess_fraction": excess_fraction,
                     "known_maternal_fit": fitted})
    return bank


def _infer_targets(bundle, output, manifest, counts, spec,
                   reference_manifest, reference_counts, *, matching="auto",
                   reference_draws=256, grid_points=2001, prior_a=1.0,
                   prior_b=1.0, prior_unknown=1.0, prior_strength=1.0,
                   likelihood="multinomial", effective_n=None,
                   dm_concentration=1000.0, equal_library_weight=False,
                   seed=42, reference_coupling="cut", reference_model=None,
                   unknown_component="auto", simplex_resolution=100,
                   residual_min_groups=3, residual_z=3.0,
                   residual_min_fraction=0.002,
                   reference_decontamination="off",
                   decontamination_effective_n=10000,
                   decontamination_burn_in=100,
                   decontamination_thin=1,
                   default_contamination_prior_mean=0.05,
                   default_contamination_prior_strength=2.0,
                   batch_model="hierarchical",
                   batch_prior_strength="auto",
                   batch_effective_n=1000.0,
                   batch_global_strength=1000.0, workers=1, engine="optimized",
                   grid_chunk_size=256, resume=False, shared_batch_sd=.15,
                   source_batch_sd=0., batch_noise_floor=.15):
    started = time.perf_counter()
    if workers < 1 or engine not in {"optimized", "legacy"} or grid_chunk_size < 1:
        raise ValueError("positive workers/grid_chunk_size and optimized/legacy engine required")
    feature_spec = FeatureSpec.from_dict(spec)
    validate_cut_manifest(feature_spec,manifest)
    validate_cut_manifest(feature_spec,reference_manifest)
    if is_continuous(feature_spec) and reference_decontamination != "off":
        raise ValueError("experimental continuous length requires --reference-decontamination off; contamination Gibbs model has not been adapted")
    def regularize(values, ref_ids):
        donors={reference_manifest[j]["patient"] or reference_manifest[j]["sample"] for j in ref_ids}
        return smooth_profiles(values,feature_spec,max(1,len(donors)))
    targets = [i for i, row in enumerate(manifest) if row["role"] == "mixed"]
    if not targets:
        raise ValueError("no mixed samples")
    groups = defaultdict(list)
    for i in targets:
        groups[manifest[i]["base_id"]].append(i)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summaries, posterior_columns, posterior_values = [], [], []
    composition_blocks = []
    checkpoints = CheckpointStore(output/".inference_cache", resume=resume)
    reference_identity_key = fingerprint(reference_manifest, reference_counts)
    timings = []
    def progress(message):
        print(f"[secm-deconv] {message}", file=sys.stderr, flush=True)
    progress(f"{len(groups)} groups; engine={engine}; workers={workers}; resume={resume}")
    weights_samples, maternal_weights, embryo_weights, unknown_weights = [], [], [], []
    blank_ids = _indices(reference_manifest, "blank_reference")
    _validate_unknown_mode(unknown_component, blank_ids)
    if residual_min_groups < 2 or residual_z < 0 or residual_min_fraction <= 0:
        raise ValueError("residual_min_groups>=2, residual_z>=0 and residual_min_fraction>0 required")
    if reference_decontamination not in {"off", "estimate"}:
        raise ValueError("reference_decontamination must be off or estimate")
    if batch_model not in {"off", "hierarchical", "shared"}:
        raise ValueError("batch_model must be off, hierarchical or shared")
    if batch_model == "shared" and reference_decontamination != "off":
        raise ValueError("shared batch model requires reference-decontamination=off; compare decontamination with legacy hierarchy")
    if batch_prior_strength != "auto":
        batch_prior_strength = float(batch_prior_strength)
        if not np.isfinite(batch_prior_strength) or batch_prior_strength <= 0:
            raise ValueError("batch_prior_strength must be 'auto' or positive")
    if (not np.all(np.isfinite([batch_effective_n, batch_global_strength])) or
            batch_effective_n <= 0 or batch_global_strength <= 0):
        raise ValueError("batch hierarchy strengths must be positive")
    shared_calibrations = {}
    shared_rows = []
    def shared_profiles(target, source, ref_ids, draws=None):
        patient = target["patient"]
        if patient not in shared_calibrations:
            shared_calibrations[patient] = fit_shared_calibration(
                reference_counts, reference_manifest, feature_spec.labels,
                excluded_patient=patient, shared_sd=shared_batch_sd,
                specific_sd=source_batch_sd, noise_floor=batch_noise_floor)
        calibration = shared_calibrations[patient]
        return calibration.profile(source, target["batch"], reference_counts[ref_ids],
            [reference_manifest[i]["patient"] for i in ref_ids],
            [reference_manifest[i]["batch"] for i in ref_ids],
            draws=reference_draws if draws is None else draws,
            prior_strength=prior_strength, equal_library_weight=equal_library_weight,
            seed=_stable_seed(seed, target["base_id"], source, "shared_baseline"),
            offset_seed=_stable_seed(seed, target["base_id"], "shared_offset"))
    decontamination_cache = {}
    def get_decontamination(stage, embryo_ids, target_batch=""):
        cache_key = (stage, tuple(embryo_ids), target_batch, batch_model,
                     batch_prior_strength, batch_effective_n, batch_global_strength)
        if cache_key not in decontamination_cache:
            decontamination_cache[cache_key] = checkpoints.compute(
                "decontamination", reference_identity_key, DecontaminationResult,
                decontaminate_embryo_references, reference_counts, reference_manifest, embryo_ids,
                draws=reference_draws, prior_strength=prior_strength,
                effective_n=decontamination_effective_n,
                burn_in=decontamination_burn_in, thin=decontamination_thin,
                seed=_stable_seed(seed, stage,
                                  *(reference_manifest[i]["sample"] for i in embryo_ids),
                                  "decontamination"),
                default_prior_mean=default_contamination_prior_mean,
                default_prior_strength=default_contamination_prior_strength,
                equal_library_weight=equal_library_weight,
                batch_model=batch_model, target_batch=target_batch,
                batch_prior_strength=batch_prior_strength,
                batch_effective_n=batch_effective_n,
                batch_global_strength=batch_global_strength)
        return decontamination_cache[cache_key]
    residual_requested = unknown_component == "residual" or (
        unknown_component == "auto" and not blank_ids)
    maternal_profile_provider = None
    embryo_profile_provider = None
    if residual_requested and batch_model == "hierarchical":
        maternal_population_ids = _indices(reference_manifest, "maternal_reference")
        def maternal_profile_provider(target, ids):
            return hierarchical_batch_reference_draws(
                reference_counts[maternal_population_ids],
                [reference_manifest[i]["patient"] for i in maternal_population_ids],
                [reference_manifest[i]["batch"] for i in maternal_population_ids],
                target["batch"], local_counts=reference_counts[ids],
                local_donors=[reference_manifest[i]["patient"] for i in ids],
                local_batches=[reference_manifest[i]["batch"] for i in ids],
                draws=max(32, min(reference_draws, 128)),
                prior_strength=prior_strength,
                batch_prior_strength=batch_prior_strength,
                batch_effective_n=batch_effective_n,
                global_strength=batch_global_strength,
                seed=_stable_seed(seed, target["base_id"], "residual_maternal_batch")
            ).profile_draws.mean(axis=0)
        if reference_decontamination == "estimate":
            embryo_profile_provider = lambda target, ids: get_decontamination(
                target["stage"], ids, target["batch"]).embryo_profile_draws.mean(axis=0)
        else:
            def embryo_profile_provider(target, ids):
                return hierarchical_batch_reference_draws(
                    reference_counts[ids],
                    [reference_manifest[i]["patient"] for i in ids],
                    [reference_manifest[i]["batch"] for i in ids],
                    target["batch"], draws=max(32, min(reference_draws, 128)),
                    prior_strength=prior_strength,
                    batch_prior_strength=batch_prior_strength,
                    batch_effective_n=batch_effective_n,
                    global_strength=batch_global_strength,
                    seed=_stable_seed(seed, target["base_id"], "residual_embryo_batch")
                ).profile_draws.mean(axis=0)
    elif residual_requested and reference_decontamination == "estimate":
        embryo_profile_provider = lambda target, ids: get_decontamination(
            target["stage"], ids, target["batch"]).embryo_profile_draws.mean(axis=0)
    if residual_requested and batch_model == "shared":
        maternal_profile_provider = lambda target, ids: shared_profiles(
            target, "maternal", ids, max(32, min(reference_draws, 128)))[0].profile_draws.mean(0)
        embryo_profile_provider = lambda target, ids: shared_profiles(
            target, "embryo:"+target["stage"], ids, max(32, min(reference_draws, 128)))[0].profile_draws.mean(0)
    progress("Preparing reference profiles and cross-fitted residual bank...")
    residual_started = time.perf_counter()
    residual_bank = (_residual_reference_bank(
        manifest, counts, reference_manifest, reference_counts, matching,
        prior_strength, equal_library_weight, residual_z, residual_min_fraction,
        maternal_profile_provider, embryo_profile_provider, progress=progress,
        profile_transform=regularize if is_continuous(feature_spec) else None)
        if residual_requested else [])
    residual_seconds = time.perf_counter()-residual_started
    progress(f"Reference/residual preparation completed in {residual_seconds:.1f}s")
    blank_profile = reference_counts[blank_ids].sum(axis=0) if blank_ids else None
    if blank_profile is not None:
        blank_profile = blank_profile/blank_profile.sum()
    decontamination_rows = []
    batch_rows = []
    provenance = {
        "bundle": str(Path(bundle).resolve()),
        "feature_profile": feature_spec.feature_profile,
        "wps_reference_status": feature_spec.wps_reference_status,
        "settings": {
            "maternal_reference_strategy": matching,
            "reference_draws": reference_draws,
            "grid_points": grid_points,
            "simplex_resolution": simplex_resolution,
            "prior_a": prior_a,
            "prior_b": prior_b,
            "prior_unknown": prior_unknown,
            "prior_strength": prior_strength,
            "unknown_component": unknown_component,
            "residual_min_groups": residual_min_groups,
            "residual_z": residual_z,
            "residual_min_fraction": residual_min_fraction,
            "residual_candidate_profiles": len(residual_bank),
            "reference_decontamination": reference_decontamination,
            "decontamination_effective_n": decontamination_effective_n,
            "decontamination_burn_in": decontamination_burn_in,
            "decontamination_thin": decontamination_thin,
            "default_contamination_prior_mean": default_contamination_prior_mean,
            "default_contamination_prior_strength": default_contamination_prior_strength,
            "batch_model": batch_model,
            "batch_prior_strength": batch_prior_strength,
            "batch_effective_n": batch_effective_n,
            "batch_global_strength": batch_global_strength,
            "shared_batch_sd": shared_batch_sd, "source_batch_sd": source_batch_sd,
            "batch_noise_floor": batch_noise_floor,
            "likelihood": likelihood,
            "effective_n": effective_n,
            "dm_concentration": dm_concentration,
            "equal_library_weight": equal_library_weight,
            "reference_coupling": reference_coupling,
            "seed": seed},
        "groups": []}
    if is_continuous(feature_spec):
        provenance['continuous_length']=describe_continuous(feature_spec)
        progress(f"Exact length: sigma={feature_spec.length_bandwidth_bp:g} bp; conditional shrinkage={feature_spec.length_conditional_shrinkage:g}; {len(feature_spec.labels)} categories; optional reference-only regularization")
    if reference_model is not None:
        provenance["reference_model"] = reference_model

    for group_number, (base_id, ids) in enumerate(sorted(groups.items()), 1):
        group_started = time.perf_counter()
        hits_before = checkpoints.hits
        stages = {manifest[i]["stage"] for i in ids}
        patients = {manifest[i]["patient"] for i in ids}
        if len(stages) != 1 or len(patients) != 1:
            raise ValueError(f"base_id {base_id}: spike series must share stage and patient")
        if len(ids) > 1 and any(manifest[i].get("independent_library", "false") != "true" for i in ids):
            raise ValueError(
                f"base_id {base_id}: joint spike-in likelihood requires independent_library=true for every member; "
                "do not reuse the same base reads as independent observations")
        target = manifest[ids[0]]
        m_ids, maternal_mode = maternal_reference_ids(reference_manifest, target, matching)
        e_ids_all = _indices(reference_manifest, "embryo_reference", stage=target["stage"])
        e_ids = [j for j in e_ids_all if reference_manifest[j]["patient"] != target["patient"]]
        if not m_ids:
            raise ValueError(f"{base_id}: no maternal reference is available for strategy {matching}")
        if not e_ids:
            raise ValueError(f"{base_id}: no independently justified embryo reference for stage {target['stage']}")
        m_alpha = dirichlet_parameters(reference_counts[m_ids], prior_strength, equal_library_weight)
        e_alpha = dirichlet_parameters(reference_counts[e_ids], prior_strength, equal_library_weight)
        unknown_mode = "off"
        unknown_reference_names = []
        unknown_reference_patients = set()
        unknown_reference_batches = set()
        unknown_counts = None
        unknown_labels = None
        if blank_ids and unknown_component in {"auto", "reference"}:
            unknown_mode = "blank_reference"
            unknown_counts = reference_counts[blank_ids]
            unknown_labels = [reference_manifest[i]["patient"] or reference_manifest[i]["sample"]
                              for i in blank_ids]
            unknown_reference_names = [reference_manifest[i]["sample"] for i in blank_ids]
            unknown_reference_patients = set(unknown_labels)
            unknown_reference_batches = {reference_manifest[i]["batch"] for i in blank_ids}
        elif unknown_component in {"auto", "residual"}:
            candidates = [item for item in residual_bank
                          if item["patient"] != target["patient"] and item["base_id"] != base_id]
            candidate_patients = {item["patient"] for item in candidates}
            if len(candidate_patients) >= residual_min_groups:
                unknown_mode = "cross_fitted_residual"
                unknown_counts = np.vstack([item["counts"] for item in candidates])
                unknown_labels = [item["patient"] for item in candidates]
                unknown_reference_names = [item["sample"] for item in candidates]
                unknown_reference_patients = candidate_patients
                unknown_reference_batches = {item["batch"] for item in candidates}
            elif unknown_component == "residual":
                raise ValueError(
                    f"{base_id}: residual unknown component requires at least {residual_min_groups} "
                    f"other patients with usable residual profiles; found {len(candidate_patients)}")
        use_unknown = unknown_mode != "off"
        u_alpha = (dirichlet_parameters(unknown_counts, prior_strength, equal_library_weight)
                   if use_unknown else None)
        maternal_batch_result = None
        embryo_batch_result = None
        unknown_batch_result = None
        if batch_model == "shared":
            maternal_batch_result, diag = shared_profiles(target, "maternal", m_ids)
            shared_rows.append(dict(base_id=base_id, **diag))
            maternal_draws = maternal_batch_result.profile_draws
            batch_rows.append(summarize_batch_profile(base_id, "maternal", maternal_batch_result))
        elif batch_model == "hierarchical":
            maternal_population_ids = _indices(reference_manifest, "maternal_reference")
            maternal_batch_result = hierarchical_batch_reference_draws(
                reference_counts[maternal_population_ids],
                [reference_manifest[i]["patient"] for i in maternal_population_ids],
                [reference_manifest[i]["batch"] for i in maternal_population_ids],
                target["batch"], local_counts=reference_counts[m_ids],
                local_donors=[reference_manifest[i]["patient"] for i in m_ids],
                local_batches=[reference_manifest[i]["batch"] for i in m_ids],
                draws=reference_draws, prior_strength=prior_strength,
                batch_prior_strength=batch_prior_strength,
                batch_effective_n=batch_effective_n,
                global_strength=batch_global_strength,
                seed=_stable_seed(seed, base_id, target["stage"], "maternal_batch"))
            maternal_draws = maternal_batch_result.profile_draws
            batch_rows.append(summarize_batch_profile(
                base_id, "maternal", maternal_batch_result))
        else:
            maternal_draws = hierarchical_reference_draws(
                reference_counts[m_ids], [reference_manifest[i]["patient"] for i in m_ids],
                reference_draws, prior_strength, equal_library_weight,
                _stable_seed(seed, base_id, target["stage"], "maternal"))
        decontamination_result = None
        if reference_decontamination == "estimate":
            decontamination_result = get_decontamination(
                target["stage"], e_ids, target["batch"])
            embryo_draws = decontamination_result.embryo_profile_draws
            decontamination_rows.extend(summarize_decontamination(
                decontamination_result, reference_manifest, base_id))
            if batch_model == "hierarchical":
                batch_rows.append([
                    base_id, "embryo", target["batch"],
                    decontamination_result.batch_mode,
                    ",".join(decontamination_result.observed_batches),
                    len(decontamination_result.observed_batches),
                    decontamination_result.same_batch_libraries,
                    len({reference_manifest[i]["patient"] for i in e_ids
                         if reference_manifest[i]["batch"] == target["batch"]}),
                    decontamination_result.batch_prior_strength,
                    batch_effective_n if decontamination_result.same_batch_libraries else 0,
                    decontamination_result.batch_shrinkage_weight,
                    decontamination_result.global_to_target_tv,
                    decontamination_result.max_between_batch_tv])
        else:
            if batch_model == "shared":
                embryo_batch_result, diag = shared_profiles(target, "embryo:"+target["stage"], e_ids)
                shared_rows.append(dict(base_id=base_id, **diag))
                embryo_draws = embryo_batch_result.profile_draws
                batch_rows.append(summarize_batch_profile(base_id, "embryo", embryo_batch_result))
            elif batch_model == "hierarchical":
                embryo_batch_result = hierarchical_batch_reference_draws(
                    reference_counts[e_ids],
                    [reference_manifest[i]["patient"] for i in e_ids],
                    [reference_manifest[i]["batch"] for i in e_ids],
                    target["batch"], draws=reference_draws,
                    prior_strength=prior_strength,
                    batch_prior_strength=batch_prior_strength,
                    batch_effective_n=batch_effective_n,
                    global_strength=batch_global_strength,
                    seed=_stable_seed(seed, base_id, target["stage"], "embryo_batch"))
                embryo_draws = embryo_batch_result.profile_draws
                batch_rows.append(summarize_batch_profile(
                    base_id, "embryo", embryo_batch_result))
            else:
                embryo_draws = hierarchical_reference_draws(
                    reference_counts[e_ids], [reference_manifest[i]["patient"] for i in e_ids],
                    reference_draws, prior_strength, equal_library_weight,
                    _stable_seed(seed, base_id, target["stage"], "embryo"))
        unknown_draws = None
        if use_unknown:
            unknown_batches = ([reference_manifest[i]["batch"] for i in blank_ids]
                               if unknown_mode == "blank_reference" else
                               [item["batch"] for item in candidates])
            if batch_model == "hierarchical":
                unknown_batch_result = hierarchical_batch_reference_draws(
                    unknown_counts, unknown_labels, unknown_batches,
                    target["batch"], draws=reference_draws,
                    prior_strength=prior_strength,
                    batch_prior_strength=batch_prior_strength,
                    batch_effective_n=batch_effective_n,
                    global_strength=batch_global_strength,
                    seed=_stable_seed(seed, base_id, target["stage"], "unknown_batch"))
                unknown_draws = unknown_batch_result.profile_draws
                batch_rows.append(summarize_batch_profile(
                    base_id, "unknown", unknown_batch_result))
            else:
                unknown_draws = hierarchical_reference_draws(
                    unknown_counts, unknown_labels,
                    reference_draws, prior_strength, equal_library_weight,
                    _stable_seed(seed, base_id, target["stage"], "unknown"))
        if is_continuous(feature_spec):
            maternal_draws=regularize(maternal_draws,m_ids)
            embryo_draws=regularize(embryo_draws,e_ids)
            if unknown_draws is not None:
                u_donors=max(1,len(set(unknown_labels)))
                unknown_draws=smooth_profiles(unknown_draws,feature_spec,u_donors)
        spikes = np.array([float(manifest[i]["spike_fraction"]) for i in ids])
        posterior_started = time.perf_counter()
        result = checkpoints.compute(
            "posterior", base_id, PosteriorResult, infer_group,
            counts[ids], spikes, m_alpha, e_alpha,
            reference_draws=reference_draws, grid_points=grid_points,
            prior_a=prior_a, prior_b=prior_b, prior_unknown=prior_unknown,
            likelihood=likelihood, effective_n=effective_n,
            dm_concentration=dm_concentration,
            seed=_stable_seed(seed, base_id, target["stage"], "target"),
            maternal_profile_draws=maternal_draws,
            embryo_profile_draws=embryo_draws,
            unknown_alpha=u_alpha, unknown_profile_draws=unknown_draws,
            simplex_resolution=simplex_resolution,
            reference_coupling=reference_coupling, workers=workers, engine=engine,
            chunk_size=grid_chunk_size)
        posterior_seconds = time.perf_counter()-posterior_started

        embryo_reference_mean = embryo_draws.mean(axis=0)
        maternal_reference_mean = maternal_draws.mean(axis=0)
        unknown_reference_mean = unknown_draws.mean(axis=0) if use_unknown else None
        reference_js = js_divergence(maternal_reference_mean, embryo_reference_mean)
        maternal_unknown_js = (js_divergence(maternal_reference_mean, unknown_reference_mean)
                               if use_unknown else np.nan)
        embryo_unknown_js = (js_divergence(embryo_reference_mean, unknown_reference_mean)
                             if use_unknown else np.nan)
        flags = []
        if is_continuous(feature_spec):
            flags.append('exact_length_no_regularization' if feature_spec.length_bandwidth_bp==0 and
                feature_spec.length_conditional_shrinkage==0 else 'exact_length_optional_regularization')
            if feature_spec.length_bandwidth_bp>0:flags.append('periodicity_attenuation_risk')
        if batch_model == "shared":
            if any(r.mode == "shared_unseen_batch_prior_predictive" for r in [maternal_batch_result, embryo_batch_result]):
                flags.append("unseen_target_batch_prior_predictive")
            if any(r.mode == "shared_transferred_from_other_source" for r in [maternal_batch_result, embryo_batch_result]):
                flags.append("shared_batch_transfer_assumption")
            if use_unknown and unknown_mode == "cross_fitted_residual":
                flags.append("residual_unknown_diagnostic_only")
        if feature_spec.wps_path and feature_spec.wps_reference_status != "independent":
            flags.append("wps_reference_not_independent")
        if reference_js < 0.001:
            flags.append("weak_reference_separation")
        if use_unknown and min(maternal_unknown_js, embryo_unknown_js) < 0.001:
            flags.append("weak_unknown_reference_separation")
        if result.interval[1]-result.interval[0] > 0.3:
            flags.append("wide_maternal_interval")
        if use_unknown and result.unknown_interval[1]-result.unknown_interval[0] > 0.3:
            flags.append("wide_unknown_interval")
        if reference_coupling == "joint" and result.reference_draw_ess < max(10, reference_draws*0.05):
            flags.append("reference_monte_carlo_degeneracy")
        if max(result.reference_fraction_sd, result.reference_unknown_fraction_sd) > 0.1:
            flags.append("reference_profile_sensitive")
        maternal_patients = {reference_manifest[i]["patient"] for i in m_ids}
        if maternal_mode != "paired":
            flags.append("unpaired_maternal_population_reference")
        if maternal_mode != "paired" and len(maternal_patients) < 2:
            flags.append("maternal_between_patient_variation_unmeasured")
        if len({reference_manifest[i]["patient"] for i in e_ids}) < 2:
            flags.append("embryo_between_patient_variation_unmeasured")
        if use_unknown and len(unknown_reference_patients) < 2:
            flags.append("unknown_between_library_variation_unmeasured")
        selected_refs = m_ids+e_ids+(blank_ids if unknown_mode == "blank_reference" else [])
        if batch_model == "off":
            if any(reference_manifest[i]["batch"] != target["batch"] for i in selected_refs):
                flags.append("reference_batch_mismatch")
            if unknown_mode == "cross_fitted_residual" and any(
                    batch != target["batch"] for batch in unknown_reference_batches):
                flags.append("residual_reference_batch_mismatch")
        else:
            batch_results = [maternal_batch_result, embryo_batch_result,
                             unknown_batch_result]
            modes = [item.mode for item in batch_results if item is not None]
            donors = [item.same_batch_donors for item in batch_results if item is not None]
            observed_counts = [len(item.observed_batches) for item in batch_results
                               if item is not None]
            max_tvs = [item.max_between_batch_tv for item in batch_results
                       if item is not None]
            if decontamination_result is not None:
                modes.append(decontamination_result.batch_mode)
                donors.append(len({reference_manifest[i]["patient"] for i in e_ids
                                   if reference_manifest[i]["batch"] == target["batch"]}))
                observed_counts.append(len(decontamination_result.observed_batches))
                max_tvs.append(decontamination_result.max_between_batch_tv)
            if "unseen_batch_prior_predictive" in modes:
                flags.append("unseen_target_batch_prior_predictive")
            if any(mode in {"observed_batch", "single_batch_pooled"} and donor < 2
                   for mode, donor in zip(modes, donors)):
                flags.append("batch_effect_based_on_single_donor")
            if any(number < 2 for number in observed_counts):
                flags.append("between_batch_variation_unmeasured")
            if any(value > 0.1 for value in max_tvs):
                flags.append("large_reference_batch_effect")
        if len(e_ids) != len(e_ids_all):
            flags.append("same_patient_embryo_reference_excluded")
        if decontamination_result is not None:
            interval_widths = np.quantile(decontamination_result.contamination_draws, 0.975, axis=0)-np.quantile(
                decontamination_result.contamination_draws, 0.025, axis=0)
            if np.any(interval_widths > 0.3):
                flags.append("wide_reference_contamination_interval")
            if np.any(decontamination_result.posterior_predictive_tv > 0.1):
                flags.append("poor_decontaminated_reference_fit")
            if np.any(decontamination_result.contamination_ess < max(10, reference_draws*0.1)):
                flags.append("low_reference_contamination_ess")
        if unknown_component == "auto" and not use_unknown:
            flags.append("unknown_component_unavailable_insufficient_crossfit_profiles")

        for local, i in enumerate(ids):
            spike = spikes[local]
            total_maternal = spike+(1-spike)*result.mean
            total_maternal_low = spike+(1-spike)*result.interval[0]
            total_maternal_high = spike+(1-spike)*result.interval[1]
            total_embryo = (1-spike)*result.embryo_mean
            total_embryo_low = (1-spike)*result.embryo_interval[0]
            total_embryo_high = (1-spike)*result.embryo_interval[1]
            total_unknown = (1-spike)*result.unknown_mean
            total_unknown_low = (1-spike)*result.unknown_interval[0]
            total_unknown_high = (1-spike)*result.unknown_interval[1]
            observed = counts[i]/counts[i].sum()
            tv = total_variation(observed, result.posterior_predictive_mean[local])
            blank_js = js_divergence(observed, blank_profile) if blank_profile is not None else np.nan
            sample_flags = list(flags)
            if blank_profile is not None and not use_unknown:
                sample_flags.append("blank_component_diagnosed_not_modeled")
            if tv > 0.1:
                sample_flags.append("poor_posterior_mean_fit")
            if total_maternal > 0.8:
                sample_flags.append("high_maternal_fraction")
            summaries.append([
                manifest[i]["sample"], base_id, target["stage"], maternal_mode,
                unknown_mode, reference_decontamination, batch_model,
                (maternal_batch_result.mode if maternal_batch_result else "off"),
                (decontamination_result.batch_mode if decontamination_result is not None
                 else embryo_batch_result.mode if embryo_batch_result else "off"),
                (unknown_batch_result.mode if unknown_batch_result else "off"),
                (maternal_batch_result.shrinkage_weight if maternal_batch_result else np.nan),
                (decontamination_result.batch_shrinkage_weight
                 if decontamination_result is not None else
                 embryo_batch_result.shrinkage_weight if embryo_batch_result else np.nan),
                (unknown_batch_result.shrinkage_weight if unknown_batch_result else np.nan),
                len(maternal_patients),
                len(unknown_reference_names), int(counts[i].sum()), spike,
                result.mean, result.interval[0], result.median, result.interval[1],
                result.embryo_mean, result.embryo_interval[0], result.embryo_median,
                result.embryo_interval[1], result.unknown_mean, result.unknown_interval[0],
                result.unknown_median, result.unknown_interval[1],
                total_maternal, total_maternal_low, total_maternal_high,
                total_embryo, total_embryo_low, total_embryo_high,
                total_unknown, total_unknown_low, total_unknown_high,
                reference_js, maternal_unknown_js, embryo_unknown_js, blank_js, tv,
                result.reference_draw_ess, result.reference_fraction_sd,
                result.reference_embryo_fraction_sd, result.reference_unknown_fraction_sd,
                ";".join(sample_flags) or "none"])
            weights_samples.append(manifest[i]["sample"])
            maternal_weights.append(result.maternal_feature_probability[local])
            embryo_weights.append(result.embryo_feature_probability[local])
            unknown_weights.append(result.unknown_feature_probability[local])
            feature_rows = []
            for values in zip(
                    feature_spec.labels, counts[i],
                    result.maternal_feature_probability[local],
                    result.embryo_feature_probability[local],
                    result.unknown_feature_probability[local],
                    result.maternal_profile_mean[local],
                    result.embryo_profile_mean[local],
                    result.unknown_profile_mean[local],
                    result.posterior_predictive_mean[local]):
                label, n, pm, pe, pu, mp, ep, up, pred = values
                feature_rows.append([label, int(n), pm, pe, pu, n*pm, n*pe, n*pu,
                                     mp, ep, up, pred])
            write_tsv(output/f"sample_{i}.features.tsv", [
                "feature", "observed_count", "p_maternal", "p_embryo", "p_unknown",
                "maternal_expected", "embryo_expected", "unknown_expected",
                "posterior_maternal_profile", "posterior_embryo_profile",
                "posterior_unknown_profile", "posterior_predictive_probability"], feature_rows)
        posterior_columns.append(base_id)
        posterior_values.append((result.grid, result.mass))
        composition_blocks.append((base_id, result.composition_grid, result.composition_mass))
        provenance["groups"].append({
            "base_id": base_id,
            "targets": [manifest[i]["sample"] for i in ids],
            "maternal_reference_mode": maternal_mode,
            "maternal_references": [reference_manifest[i]["sample"] for i in m_ids],
            "embryo_references": [reference_manifest[i]["sample"] for i in e_ids],
            "embryo_reference_decontamination": reference_decontamination,
            "batch_model": batch_model,
            "target_batch": target["batch"],
            "unknown_reference_mode": unknown_mode,
            "unknown_references": unknown_reference_names,
            "unknown_reference_patients": sorted(unknown_reference_patients)})

        elapsed = time.perf_counter()-group_started
        timings.append([base_id, elapsed, posterior_seconds, checkpoints.hits-hits_before])
        progress(f"{group_number}/{len(groups)} {base_id}: {elapsed:.1f}s "
                 f"(posterior {posterior_seconds:.1f}s, cache hits {checkpoints.hits-hits_before})")

    summary_fields = [
        "sample", "base_id", "stage", "maternal_reference_mode", "unknown_reference_mode",
        "embryo_reference_decontamination", "batch_model",
        "maternal_batch_mode", "embryo_batch_mode", "unknown_batch_mode",
        "maternal_batch_data_weight", "embryo_batch_data_weight",
        "unknown_batch_data_weight",
        "maternal_reference_patients", "unknown_reference_libraries", "eligible_fragments",
        "known_spike_fraction", "base_maternal_mean", "base_ci_low",
        "base_median", "base_ci_high", "base_embryo_mean",
        "base_embryo_ci_low", "base_embryo_median", "base_embryo_ci_high",
        "base_unknown_mean", "base_unknown_ci_low", "base_unknown_median",
        "base_unknown_ci_high", "total_maternal_mean", "total_ci_low",
        "total_ci_high", "total_embryo_mean", "total_embryo_ci_low",
        "total_embryo_ci_high", "total_unknown_mean", "total_unknown_ci_low",
        "total_unknown_ci_high", "maternal_embryo_js", "maternal_unknown_js",
        "embryo_unknown_js", "blank_js", "posterior_predictive_tv",
        "reference_draw_ess", "reference_maternal_fraction_sd",
        "reference_embryo_fraction_sd", "reference_unknown_fraction_sd", "flags"]
    write_tsv(output/"maternal_summary.tsv", summary_fields, summaries)
    write_tsv(output/"embryo_reference_contamination.tsv", [
        "target_base_id", "reference_sample", "stage", "patient", "batch",
        "contamination_mean", "contamination_median", "ci_low", "ci_high",
        "effective_fragments", "posterior_predictive_tv", "contamination_ess",
        "prior_mean", "prior_strength"],
        decontamination_rows)
    write_tsv(output/"batch_effects.tsv", [
        "base_id", "source", "target_batch", "batch_mode", "observed_batches",
        "n_observed_batches", "same_batch_libraries", "same_batch_donors",
        "batch_prior_strength", "batch_effective_n", "batch_data_weight",
        "global_to_target_tv", "max_between_batch_tv"], batch_rows)
    write_tsv(output/"shared_batch_effects.tsv", [
        "base_id", "source", "batch", "mode", "shared_rms", "specific_rms",
        "technical_axes", "reference_libraries", "residual_sd", "local_donors"],
        ([r[k] for k in ["base_id", "source", "batch", "mode", "shared_rms", "specific_rms",
                         "technical_axes", "reference_libraries", "residual_sd", "local_donors"]]
         for r in shared_rows))
    # All groups use the same grid contract. Write maternal marginals in wide form.
    common_grid = posterior_values[0][0]
    if all(np.array_equal(grid, common_grid) for grid, _ in posterior_values):
        write_tsv(output/"base_fraction_posterior.tsv",
                  ["base_maternal_fraction"]+posterior_columns,
                  ([value]+[mass[j] for _, mass in posterior_values]
                   for j, value in enumerate(common_grid)))
    write_tsv(output/"base_composition_posterior.tsv",
              ["base_id", "base_maternal_fraction", "base_embryo_fraction",
               "base_unknown_fraction", "posterior_mass"],
              ([base_id, *point, mass] for base_id, grid, masses in composition_blocks
               for point, mass in zip(grid, masses)))
    np.savez_compressed(output/"source_weights.npz", samples=np.asarray(weights_samples),
                        maternal=np.vstack(maternal_weights), embryo=np.vstack(embryo_weights),
                        unknown=np.vstack(unknown_weights))
    provenance["bundle_hashes"] = {name: sha256(Path(bundle)/name)
                                    for name in ["counts.npz", "manifest.tsv", "features.json"]}
    provenance["interpretation"] = (
        "Posterior estimates are library-observable fragment fractions. Reference Dirichlet uncertainty is marginalized. "
        "The unknown/background profile is obtained from blank references or leave-one-patient-out positive residuals from "
        "other mixed libraries. It is an operational out-of-reference component, not an identified biological cell type. "
        "For population references, observed donor heterogeneity is propagated by equal-probability donor sampling. "
        "When enabled, the explicit global-to-batch Dirichlet hierarchy conditions each source profile on the target batch "
        "and shrinks sparse or unseen batches toward the cross-batch population profile. Under the Dirichlet-multinomial likelihood, "
        "fragment responsibilities are conditional-mean allocations rather than exact latent-label posteriors.")
    provenance["execution"] = {
        "engine": engine, "workers": workers, "grid_chunk_size": grid_chunk_size,
        "resume": resume, "checkpoint_hits": checkpoints.hits,
        "checkpoint_misses": checkpoints.misses,
        "reference_residual_seconds": residual_seconds,
        "elapsed_seconds": time.perf_counter()-started}
    write_tsv(output/"timings.tsv", ["base_id", "elapsed_seconds", "posterior_seconds", "checkpoint_hits"], timings)
    write_json(output/"model.json", provenance)
    return summaries


def fit_bundle(bundle, output, *, matching="auto", reference_draws=256,
               grid_points=2001, prior_a=1.0, prior_b=1.0, prior_unknown=1.0,
               prior_strength=1.0, likelihood="multinomial", effective_n=None,
               dm_concentration=1000.0, equal_library_weight=False, seed=42,
               reference_coupling="cut", unknown_component="auto",
               simplex_resolution=100, residual_min_groups=3,
               residual_z=3.0, residual_min_fraction=0.002,
               reference_decontamination="off",
               decontamination_effective_n=10000,
               decontamination_burn_in=100, decontamination_thin=1,
               default_contamination_prior_mean=0.05,
               default_contamination_prior_strength=2.0,
               batch_model="hierarchical", batch_prior_strength="auto",
               batch_effective_n=1000.0, batch_global_strength=1000.0, workers=1, engine="optimized",
                   grid_chunk_size=256, resume=False, shared_batch_sd=.15,
                   source_batch_sd=0., batch_noise_floor=.15):
    """Compatibility command that trains a reusable model and infers targets."""
    reference_directory = Path(output)/"reference_model"
    train_reference_model(bundle, reference_directory, prior_strength=prior_strength,
                          equal_library_weight=equal_library_weight)
    return infer_bundle(
        bundle, reference_directory, output, matching=matching,
        reference_draws=reference_draws, grid_points=grid_points,
        prior_a=prior_a, prior_b=prior_b, prior_unknown=prior_unknown,
        prior_strength=prior_strength, likelihood=likelihood, effective_n=effective_n,
        dm_concentration=dm_concentration, equal_library_weight=equal_library_weight,
        seed=seed, reference_coupling=reference_coupling,
        unknown_component=unknown_component, simplex_resolution=simplex_resolution,
        residual_min_groups=residual_min_groups, residual_z=residual_z,
        residual_min_fraction=residual_min_fraction,
        reference_decontamination=reference_decontamination,
        decontamination_effective_n=decontamination_effective_n,
        decontamination_burn_in=decontamination_burn_in,
        decontamination_thin=decontamination_thin,
        default_contamination_prior_mean=default_contamination_prior_mean,
        default_contamination_prior_strength=default_contamination_prior_strength,
        batch_model=batch_model, batch_prior_strength=batch_prior_strength,
        batch_effective_n=batch_effective_n,
        batch_global_strength=batch_global_strength, workers=workers, engine=engine,
        grid_chunk_size=grid_chunk_size, resume=resume, shared_batch_sd=shared_batch_sd,
        source_batch_sd=source_batch_sd, batch_noise_floor=batch_noise_floor)


def _infer_categorical_bundle(bundle, reference_model_directory, output, *, matching="auto",
                 reference_draws=256, grid_points=2001, prior_a=1.0,
                 prior_b=1.0, prior_unknown=1.0, prior_strength=None,
                 likelihood="multinomial", effective_n=None,
                 dm_concentration=1000.0, equal_library_weight=None, seed=42,
                 reference_coupling="cut", unknown_component="auto",
                 simplex_resolution=100, residual_min_groups=3,
                 residual_z=3.0, residual_min_fraction=0.002,
                 reference_decontamination="off",
                 decontamination_effective_n=10000,
                 decontamination_burn_in=100, decontamination_thin=1,
                 default_contamination_prior_mean=0.05,
                 default_contamination_prior_strength=2.0,
                 batch_model="hierarchical", batch_prior_strength="auto",
                 batch_effective_n=1000.0, batch_global_strength=1000.0, workers=1, engine="optimized",
                   grid_chunk_size=256, resume=False, shared_batch_sd=.15,
                   source_batch_sd=0., batch_noise_floor=.15):
    """Infer target libraries against a frozen reusable reference model."""
    if (Path(bundle)/'joint_raw.json').exists() or (Path(bundle)/'joint_transform.json').exists():
        raise ValueError('joint workflow requires train-reference, transform and infer; fit is categorical-only')
    manifest, counts, spec = load_bundle(bundle)
    model, reference_manifest, reference_counts, reference_spec = load_reference_model(reference_model_directory)
    target_spec = FeatureSpec.from_dict(spec)
    if target_spec.to_dict() != reference_spec.to_dict():
        raise ValueError("target bundle feature vocabulary differs from the reference model")
    defaults = model["training_settings"]
    if prior_strength is None:
        prior_strength = float(defaults["prior_strength"])
    if equal_library_weight is None:
        equal_library_weight = bool(defaults["equal_library_weight"])
    reference_identity = {
        "path": str(Path(reference_model_directory).resolve()),
        "reference_model_sha256": sha256(Path(reference_model_directory)/"reference_model.json"),
        "reference_bank_sha256": sha256(Path(reference_model_directory)/model["artifacts"]["reference_bank"]),
        "reference_model_version": model["reference_model_version"]}
    link_path = Path(bundle)/"reference_model_link.json"
    if link_path.exists():
        link = json.loads(link_path.read_text(encoding="utf-8"))
        for key in ["reference_model_sha256", "reference_bank_sha256"]:
            if link.get(key) != reference_identity[key]:
                raise ValueError("target bundle was encoded for a different reference model")
    return _infer_targets(
        bundle, output, manifest, counts, spec, reference_manifest, reference_counts,
        matching=matching, reference_draws=reference_draws, grid_points=grid_points,
        prior_a=prior_a, prior_b=prior_b, prior_unknown=prior_unknown,
        prior_strength=prior_strength, likelihood=likelihood, effective_n=effective_n,
        dm_concentration=dm_concentration, equal_library_weight=equal_library_weight,
        seed=seed, reference_coupling=reference_coupling,
        reference_model=reference_identity, unknown_component=unknown_component,
        simplex_resolution=simplex_resolution,
        residual_min_groups=residual_min_groups, residual_z=residual_z,
        residual_min_fraction=residual_min_fraction,
        reference_decontamination=reference_decontamination,
        decontamination_effective_n=decontamination_effective_n,
        decontamination_burn_in=decontamination_burn_in,
        decontamination_thin=decontamination_thin,
        default_contamination_prior_mean=default_contamination_prior_mean,
        default_contamination_prior_strength=default_contamination_prior_strength,
        batch_model=batch_model, batch_prior_strength=batch_prior_strength,
        batch_effective_n=batch_effective_n,
        batch_global_strength=batch_global_strength, workers=workers, engine=engine,
        grid_chunk_size=grid_chunk_size, resume=resume, shared_batch_sd=shared_batch_sd,
        source_batch_sd=source_batch_sd, batch_noise_floor=batch_noise_floor)


def infer_bundle(bundle, reference_model_directory, output, **settings):
    if (Path(reference_model_directory)/'joint_reference.json').exists():
        if not (Path(bundle)/'joint_transform.json').exists():
            raise ValueError('joint model requires transform output, not categorical or raw features')
        from .joint_workflow import infer_joint_bundle
        return infer_joint_bundle(bundle, reference_model_directory, output, **settings)
    if (Path(bundle)/'joint_transform.json').exists() or (Path(bundle)/'joint_raw.json').exists():
        raise ValueError('joint features cannot be fitted with a categorical reference')
    if settings.pop('task_workers',1)!=1:
        raise ValueError('task-workers currently schedules joint encoder tasks; use workers for categorical inference')
    return _infer_categorical_bundle(bundle, reference_model_directory, output, **settings)
