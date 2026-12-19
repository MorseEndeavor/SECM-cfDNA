import numpy as np
from scipy.ndimage import gaussian_filter1d
from secm_deconv.features import FeatureSpec
from secm_deconv.cli import parser
import secm_deconv.continuous_length as cl


def test_default_reference_transform_is_bitwise_identity(monkeypatch):
    spec=FeatureSpec.create_continuous_gc()
    assert spec.length_bandwidth_bp==0 and spec.length_conditional_shrinkage==0
    p=np.random.default_rng(5).dirichlet(np.ones(len(spec.labels)),size=4)
    before=p.copy()
    def forbidden(*a,**kw):raise AssertionError('Gaussian smoothing must not be called')
    monkeypatch.setattr(cl,'gaussian_filter1d',forbidden)
    out=cl.smooth_profiles(p,spec,n_donors=4)
    assert out is p
    np.testing.assert_array_equal(out,before)
    meta=cl.describe(spec)
    assert meta['gaussian_smoothing_enabled'] is False
    assert meta['conditional_shrinkage_enabled'] is False


def test_gaussian_and_shrinkage_are_independent(monkeypatch):
    p=np.random.default_rng(7).dirichlet(np.ones(599*6))
    def forbidden(*a,**kw):raise AssertionError('Shrinkage-only must not call Gaussian')
    monkeypatch.setattr(cl,'gaussian_filter1d',forbidden)
    shrink=cl.smooth_profiles(p,FeatureSpec.create_continuous_gc(conditional_shrinkage=1))
    assert not np.allclose(shrink,p)
    np.testing.assert_allclose(shrink.sum(),1,atol=1e-12)
    monkeypatch.setattr(cl,'gaussian_filter1d',gaussian_filter1d)
    smooth=cl.smooth_profiles(p,FeatureSpec.create_continuous_gc(bandwidth_bp=1))
    expected=gaussian_filter1d(p.reshape(599,6),1,axis=0,mode='reflect',truncate=5.)
    expected/=expected.sum()
    np.testing.assert_allclose(smooth.reshape(599,6),expected,atol=1e-15)


def test_cli_defaults_are_exact_without_regularization():
    a=parser().parse_args(['extract','--manifest','x.tsv','--output','out'])
    assert a.feature_profile=='joint'
    assert a.length_bandwidth_bp==0 and a.length_conditional_shrinkage==0
