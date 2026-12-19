import numpy as np
import pytest

from secm_deconv.io import save_bundle
from secm_deconv.model import dirichlet_parameters, hierarchical_reference_draws, infer_group
from secm_deconv.validation import leave_one_patient_out


def test_reference_uncertainty_marginalized_and_fraction_recovered():
    rng = np.random.default_rng(3)
    maternal = np.array([0.72, 0.18, 0.08, 0.02])
    embryo = np.array([0.03, 0.08, 0.19, 0.70])
    m_ref = np.vstack([rng.multinomial(5000, maternal) for _ in range(3)])
    e_ref = np.vstack([rng.multinomial(5000, embryo) for _ in range(3)])
    truth = 0.37
    target = rng.multinomial(50000, truth*maternal+(1-truth)*embryo)[None, :]
    result = infer_group(target, [0], dirichlet_parameters(m_ref), dirichlet_parameters(e_ref),
                         reference_draws=128, grid_points=2001, seed=9)
    assert abs(result.mean-truth) < 0.02
    assert result.interval[0] < truth < result.interval[1]
    assert abs(result.mass.sum()-1) < 1e-12
    assert np.allclose(target*result.maternal_feature_probability +
                       target*(1-result.maternal_feature_probability), target)
    assert result.reference_draw_ess > 1


def test_spike_relation_estimates_base_fraction():
    rng = np.random.default_rng(7)
    maternal = np.array([0.8, 0.15, 0.05])
    embryo = np.array([0.05, 0.15, 0.8])
    base, spikes = 0.2, np.array([0, 0.3, 0.6])
    targets = np.vstack([rng.multinomial(40000, (s+(1-s)*base)*maternal + (1-s)*(1-base)*embryo) for s in spikes])
    result = infer_group(targets, spikes, 10000*maternal+1/3, 10000*embryo+1/3,
                         reference_draws=96, grid_points=2001, seed=2)
    assert abs(result.mean-base) < 0.02


def test_identical_references_leave_beta_prior():
    alpha = np.array([2000., 3000., 5000.])
    counts = np.array([[2000, 3000, 5000]])
    result = infer_group(counts, [0], alpha, alpha, reference_draws=64,
                         grid_points=2001, prior_a=2, prior_b=5, seed=1)
    # Finite reference draws add tiny Monte Carlo information, but should not create identification.
    assert abs(result.mean-2/7) < 0.03
    assert result.interval[1]-result.interval[0] > 0.5


def test_dirichlet_multinomial_runs_and_is_normalized():
    result = infer_group(np.array([[40, 60]]), [0], np.array([90., 10.]), np.array([10., 90.]),
                         reference_draws=32, grid_points=401,
                         likelihood="dirichlet_multinomial", dm_concentration=50, seed=4)
    assert np.isfinite(result.mean)
    assert abs(result.mass.sum()-1) < 1e-12


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        infer_group(np.array([[1, 2]]), [1.0], np.ones(2), np.ones(2))
    with pytest.raises(ValueError):
        dirichlet_parameters(np.empty((0, 2)))


def test_leave_one_patient_out_validation(tmp_path):
    manifest = [
        {"sample":"M1", "role":"maternal_reference", "stage":"CC", "patient":"M1", "batch":"B"},
        {"sample":"M2", "role":"maternal_reference", "stage":"CC", "patient":"M2", "batch":"B"},
        {"sample":"E1", "role":"embryo_reference", "stage":"D5", "patient":"E1", "batch":"B"},
        {"sample":"E2", "role":"embryo_reference", "stage":"D5", "patient":"E2", "batch":"B"},
    ]
    counts = np.array([[900,100], [850,150], [100,900], [150,850]])
    bundle = tmp_path/"bundle"
    save_bundle(bundle, counts, manifest, {"labels":["a","b"]}, [])
    output = tmp_path/"lopo.tsv"
    leave_one_patient_out(bundle, output, depth=1000, fractions=[0.3], replicates=2,
                          reference_draws=32, grid_points=201, seed=4)
    assert output.exists()
    assert len(output.read_text().splitlines()) == 5


def test_population_reference_draws_weight_donors_not_depth():
    counts = np.array([[9, 1], [1000, 9000]])
    draws = hierarchical_reference_draws(counts, ["A", "B"], draws=4000, seed=8)
    # Equal donor sampling targets the midpoint of 0.9 and 0.1, despite 1000x depth imbalance.
    assert abs(draws[:, 0].mean()-0.5) < 0.04


def test_sparse_high_dimensional_reference_draws_do_not_underflow_to_zero():
    counts = np.zeros((2, 3500), dtype=int)
    counts[0, 0], counts[1, 1] = 1000, 1000
    draws = hierarchical_reference_draws(counts, ["A", "B"], draws=32, seed=11)
    assert np.all(draws > 0)
    np.testing.assert_allclose(draws.sum(axis=1), 1)


def test_cut_reference_coupling_keeps_external_draws_equally_weighted():
    maternal = np.vstack([np.tile([0.9, 0.1], (16, 1)), np.tile([0.6, 0.4], (16, 1))])
    embryo = np.tile([0.1, 0.9], (32, 1))
    counts = np.array([[8000, 2000]])
    cut = infer_group(counts, [0], np.ones(2), np.ones(2), reference_draws=32,
        grid_points=401, maternal_profile_draws=maternal, embryo_profile_draws=embryo,
        reference_coupling="cut")
    joint = infer_group(counts, [0], np.ones(2), np.ones(2), reference_draws=32,
        grid_points=401, maternal_profile_draws=maternal, embryo_profile_draws=embryo,
        reference_coupling="joint")
    assert abs(cut.reference_draw_ess-32) < 1e-10
    assert joint.reference_draw_ess < 20
    assert cut.reference_fraction_sd > 0.05


def test_three_source_composition_and_responsibilities_are_recovered():
    rng = np.random.default_rng(21)
    maternal = np.array([0.82, 0.08, 0.06, 0.04])
    embryo = np.array([0.04, 0.82, 0.08, 0.06])
    unknown = np.array([0.06, 0.05, 0.82, 0.07])
    truth = np.array([0.28, 0.52, 0.20])
    target = rng.multinomial(80000, truth[0]*maternal+truth[1]*embryo+truth[2]*unknown)[None, :]
    result = infer_group(
        target, [0], 20000*maternal+0.25, 20000*embryo+0.25,
        unknown_alpha=20000*unknown+0.25, reference_draws=64,
        grid_points=201, simplex_resolution=100, seed=5)
    assert abs(result.mean-truth[0]) < 0.03
    assert abs(result.embryo_mean-truth[1]) < 0.03
    assert abs(result.unknown_mean-truth[2]) < 0.03
    np.testing.assert_allclose(result.composition_grid.sum(axis=1), 1)
    np.testing.assert_allclose(result.composition_mass.sum(), 1)
    np.testing.assert_allclose(
        result.maternal_feature_probability+result.embryo_feature_probability+
        result.unknown_feature_probability, 1, atol=1e-12)


def test_three_source_spike_series_recovers_base_composition():
    rng = np.random.default_rng(22)
    maternal = np.array([0.9, 0.05, 0.05])
    embryo = np.array([0.05, 0.9, 0.05])
    unknown = np.array([0.05, 0.05, 0.9])
    base = np.array([0.15, 0.60, 0.25])
    spikes = np.array([0.0, 0.4])
    targets = []
    for spike in spikes:
        composition = np.array([spike+(1-spike)*base[0],
                                (1-spike)*base[1], (1-spike)*base[2]])
        targets.append(rng.multinomial(
            60000, composition[0]*maternal+composition[1]*embryo+composition[2]*unknown))
    result = infer_group(
        np.asarray(targets), spikes, 15000*maternal+1/3, 15000*embryo+1/3,
        unknown_alpha=15000*unknown+1/3, reference_draws=48,
        grid_points=201, simplex_resolution=100, seed=6)
    assert abs(result.mean-base[0]) < 0.03
    assert abs(result.unknown_mean-base[2]) < 0.03
