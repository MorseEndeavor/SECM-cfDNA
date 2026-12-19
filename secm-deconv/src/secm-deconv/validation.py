from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import load_bundle, write_json, write_tsv
from .model import dirichlet_parameters, hierarchical_reference_draws, infer_group


def reference_recovery(bundle, output, depths, fractions, replicates=20,
                       reference_draws=128, grid_points=2001, seed=42):
    if (Path(bundle)/'joint_raw.json').exists() or (Path(bundle)/'joint_transform.json').exists():
        raise ValueError('validate is a categorical helper; validate joint models using held-out BED spike-ins through transform/infer/separate')
    manifest, counts, _ = load_bundle(bundle)
    m_ids = [i for i, row in enumerate(manifest) if row["role"] == "maternal_reference"]
    stages = sorted({row["stage"] for row in manifest if row["role"] == "embryo_reference"})
    if not m_ids or not stages: raise ValueError("maternal and embryo references required")
    m_alpha = dirichlet_parameters(counts[m_ids])
    maternal = m_alpha/m_alpha.sum()
    rng = np.random.default_rng(seed)
    rows = []
    for stage_index, stage in enumerate(stages):
        e_ids = [i for i, row in enumerate(manifest) if row["role"] == "embryo_reference" and row["stage"] == stage]
        e_alpha = dirichlet_parameters(counts[e_ids])
        embryo = e_alpha/e_alpha.sum()
        for depth in depths:
            for truth in fractions:
                estimates, widths, coverages = [], [], []
                for replicate in range(replicates):
                    observed = rng.multinomial(depth, truth*maternal+(1-truth)*embryo)[None, :]
                    draw_seed = seed+stage_index*100000+replicate
                    maternal_draws = hierarchical_reference_draws(counts[m_ids],
                        [manifest[i]["patient"] for i in m_ids], reference_draws, seed=draw_seed+1)
                    embryo_draws = hierarchical_reference_draws(counts[e_ids],
                        [manifest[i]["patient"] for i in e_ids], reference_draws, seed=draw_seed+2)
                    result = infer_group(observed, [0], m_alpha, e_alpha,
                        reference_draws=reference_draws, grid_points=grid_points,
                        seed=draw_seed, maternal_profile_draws=maternal_draws,
                        embryo_profile_draws=embryo_draws)
                    estimates.append(result.mean)
                    widths.append(result.interval[1]-result.interval[0])
                    coverages.append(result.interval[0] <= truth <= result.interval[1])
                error = np.asarray(estimates)-truth
                rows.append([stage, depth, truth, replicates, np.mean(error),
                    np.sqrt(np.mean(error**2)), np.mean(widths), np.mean(coverages)])
    fields = ["stage", "simulated_fragments", "true_fraction", "replicates", "bias", "rmse",
              "mean_interval_width", "interval_coverage"]
    write_tsv(output, fields, rows)
    write_json(str(output)+".json", {"validation_type": "idealized_reference_recovery",
        "warning": "Simulation from fitted reference distributions validates computation and sampling error only. It does not validate biological reference transportability."})


def leave_one_patient_out(bundle, output, depth=100000, fractions=(0.1, 0.3, 0.5, 0.7, 0.9),
                          replicates=10, reference_draws=128, grid_points=1001, seed=42):
    """Simulate mixtures from held-out patient profiles and fit with remaining patients."""
    if (Path(bundle)/'joint_raw.json').exists() or (Path(bundle)/'joint_transform.json').exists():
        raise ValueError('validate-lopo is a categorical helper; joint validation must also exclude held-out donors from encoder training')
    manifest, counts, _ = load_bundle(bundle)
    maternal_patients = sorted({r["patient"] for r in manifest if r["role"] == "maternal_reference"})
    stages = sorted({r["stage"] for r in manifest if r["role"] == "embryo_reference"})
    rows, rng = [], np.random.default_rng(seed)
    scenario = 0
    for stage in stages:
        embryo_patients = sorted({r["patient"] for r in manifest
                                  if r["role"] == "embryo_reference" and r["stage"] == stage})
        if len(maternal_patients) < 2 or len(embryo_patients) < 2:
            continue
        for held_m in maternal_patients:
            held_m_ids = [i for i, r in enumerate(manifest)
                          if r["role"] == "maternal_reference" and r["patient"] == held_m]
            train_m_ids = [i for i, r in enumerate(manifest)
                           if r["role"] == "maternal_reference" and r["patient"] != held_m]
            held_m_profile = counts[held_m_ids].sum(axis=0)
            held_m_profile = held_m_profile / held_m_profile.sum()
            m_alpha = dirichlet_parameters(counts[train_m_ids])
            for held_e in embryo_patients:
                held_e_ids = [i for i, r in enumerate(manifest)
                              if r["role"] == "embryo_reference" and r["stage"] == stage and r["patient"] == held_e]
                train_e_ids = [i for i, r in enumerate(manifest)
                               if r["role"] == "embryo_reference" and r["stage"] == stage and r["patient"] != held_e]
                held_e_profile = counts[held_e_ids].sum(axis=0)
                held_e_profile = held_e_profile / held_e_profile.sum()
                e_alpha = dirichlet_parameters(counts[train_e_ids])
                for truth in fractions:
                    estimates, coverage = [], []
                    for replicate in range(replicates):
                        observed = rng.multinomial(depth, truth*held_m_profile+(1-truth)*held_e_profile)[None, :]
                        draw_seed = seed+scenario*1000+replicate
                        maternal_draws = hierarchical_reference_draws(counts[train_m_ids],
                            [manifest[i]["patient"] for i in train_m_ids], reference_draws, seed=draw_seed+1)
                        embryo_draws = hierarchical_reference_draws(counts[train_e_ids],
                            [manifest[i]["patient"] for i in train_e_ids], reference_draws, seed=draw_seed+2)
                        result = infer_group(observed, [0], m_alpha, e_alpha,
                            reference_draws=reference_draws, grid_points=grid_points,
                            seed=draw_seed, maternal_profile_draws=maternal_draws,
                            embryo_profile_draws=embryo_draws)
                        estimates.append(result.mean)
                        coverage.append(result.interval[0] <= truth <= result.interval[1])
                    error = np.asarray(estimates)-truth
                    rows.append([stage, held_m, held_e, depth, truth, replicates,
                                 float(np.mean(error)), float(np.mean(np.abs(error))),
                                 float(np.sqrt(np.mean(error**2))), float(np.mean(coverage))])
                    scenario += 1
    if not rows:
        raise ValueError("leave-one-patient-out validation requires at least two maternal and two embryo-reference patients per evaluated stage")
    write_tsv(output, ["stage", "held_out_maternal_patient", "held_out_embryo_patient",
        "simulated_fragments", "true_fraction", "replicates", "bias", "mae", "rmse", "interval_coverage"], rows)
    write_json(str(output)+".json", {"validation_type": "leave_one_patient_out_reference_transport",
        "warning": "This tests transport across observed reference patients; it is still simulation and does not replace physical mixtures or orthogonal labels."})
