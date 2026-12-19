import numpy as np

from secm_deconv.batch_model import hierarchical_batch_reference_draws
from secm_deconv.model import infer_group


def test_hierarchical_batch_profiles_recover_batch_specific_mixture():
    rng = np.random.default_rng(4)
    maternal_profiles = {"B1": np.array([0.95, 0.05]),
                         "B2": np.array([0.55, 0.45])}
    embryo_profiles = {"B1": np.array([0.20, 0.80]),
                       "B2": np.array([0.05, 0.95])}
    m_counts, e_counts, donors, batches = [], [], [], []
    for batch in ["B1", "B2"]:
        for donor in range(3):
            m_counts.append(rng.multinomial(5000, maternal_profiles[batch]))
            e_counts.append(rng.multinomial(5000, embryo_profiles[batch]))
            donors.append(f"{batch}_P{donor}")
            batches.append(batch)
    m_counts, e_counts = np.asarray(m_counts), np.asarray(e_counts)
    m = hierarchical_batch_reference_draws(
        m_counts, donors, batches, "B2", draws=128,
        batch_prior_strength="auto", batch_effective_n=1000, seed=10)
    e = hierarchical_batch_reference_draws(
        e_counts, donors, batches, "B2", draws=128,
        batch_prior_strength="auto", batch_effective_n=1000, seed=11)
    truth = 0.4
    target_profile = truth*maternal_profiles["B2"]+(1-truth)*embryo_profiles["B2"]
    target = rng.multinomial(30000, target_profile)[None, :]
    result = infer_group(
        target, [0], m_counts.sum(axis=0)+0.5, e_counts.sum(axis=0)+0.5,
        reference_draws=128, grid_points=1001,
        maternal_profile_draws=m.profile_draws,
        embryo_profile_draws=e.profile_draws, seed=12)
    assert abs(result.mean-truth) < 0.05
    assert m.mode == e.mode == "observed_batch"
    assert m.same_batch_donors == e.same_batch_donors == 3
    assert m.global_to_target_tv > 0.1


def test_unseen_batch_uses_prior_predictive_and_is_more_uncertain():
    counts = np.array([[900, 100], [850, 150], [300, 700], [350, 650]])
    donors = ["P1", "P2", "P3", "P4"]
    batches = ["B1", "B1", "B2", "B2"]
    observed = hierarchical_batch_reference_draws(
        counts, donors, batches, "B1", draws=1000,
        batch_prior_strength=20, batch_effective_n=1000, seed=3)
    unseen = hierarchical_batch_reference_draws(
        counts, donors, batches, "B3", draws=1000,
        batch_prior_strength=20, batch_effective_n=1000, seed=3)
    assert unseen.mode == "unseen_batch_prior_predictive"
    assert unseen.same_batch_libraries == 0
    assert unseen.profile_draws[:, 0].std() > observed.profile_draws[:, 0].std()
    assert unseen.shrinkage_weight == 0
