import numpy as np
import pytest
from scipy.special import softmax
from secm_deconv.shared_batch import fit_shared_calibration, technical_basis
from secm_deconv.model import infer_group

LABELS = ['L0','L1','L2','L3','L4','L5']

def bank():
    basis,_=technical_basis(LABELS)
    base={'maternal':np.array([.32,.25,.18,.12,.08,.05]),
          'embryo:D5':np.array([.04,.07,.12,.18,.26,.33])}
    rows,counts=[],[]
    for s,p in base.items():
        for b,effect in [('A',-.20),('B',.20)]:
            for j in range(6):
                rows.append(dict(role='maternal_reference' if s=='maternal' else 'embryo_reference',
                      stage='D5',batch=b,patient=f'{s}-{b}-{j}',sample=f'{s}-{b}-{j}'))
                counts.append(softmax(np.log(p)+effect*basis[:,0])*100000)
    return np.array(counts),rows,base,basis

def test_shared_offsets_are_identical_across_sources_and_recover_mixture():
    counts,rows,base,basis=bank()
    c=fit_shared_calibration(counts,rows,LABELS,shared_sd=.5,noise_floor=.05)
    sh1,sp1,_=c.offsets('maternal','B',128,21)
    sh2,sp2,_=c.offsets('embryo:D5','B',128,21)
    assert np.array_equal(sh1,sh2)
    assert not sp1.any() and not sp2.any()
    draws=[]
    for source in base:
        ids=[i for i,r in enumerate(rows) if ('maternal' if r['role']=='maternal_reference' else 'embryo:D5')==source]
        res,_=c.profile(source,'B',counts[ids],[rows[i]['patient'] for i in ids],
            [rows[i]['batch'] for i in ids],draws=128,prior_strength=1,
            equal_library_weight=True,seed=11,offset_seed=21)
        truth=softmax(np.log(base[source])+.2*basis[:,0])
        assert np.abs(res.profile_draws.mean(0)-truth).sum()<.04
        draws.append(res.profile_draws)
    truth=.4*softmax(np.log(base['maternal'])+.2*basis[:,0])+.6*softmax(np.log(base['embryo:D5'])+.2*basis[:,0])
    r=infer_group((truth*50000)[None,:],[0],counts[:12].sum(0)+1,counts[12:].sum(0)+1,
        maternal_profile_draws=draws[0],embryo_profile_draws=draws[1],reference_draws=128,grid_points=501)
    assert abs(r.mean-.4)<.025

def test_missing_source_batch_transfer_and_unseen_uncertainty():
    counts,rows,_,_=bank()
    keep=[i for i,r in enumerate(rows) if not (r['role']=='embryo_reference' and r['batch']=='B')]
    c=fit_shared_calibration(counts[keep],[rows[i] for i in keep],LABELS,shared_sd=.3)
    a,_,mode=c.offsets('embryo:D5','B',3000,7)
    z,_,unseen=c.offsets('embryo:D5','NEW',3000,7)
    assert mode=='shared_transferred_from_other_source'
    assert unseen=='shared_unseen_batch_prior_predictive'
    assert z.std()>a.std()

def test_patient_exclusion_and_strong_specific_shrinkage():
    counts,rows,_,_=bank()
    c=fit_shared_calibration(counts,rows,LABELS,excluded_patient=rows[0]['patient'],specific_sd=.02)
    assert all(r['patient']!=rows[0]['patient'] for r in c.reference_rows)
    _,sp,_=c.offsets('maternal','B',1000,5)
    assert np.sqrt(np.mean(sp**2))<.03

def test_invalid_priors_and_axis_contract():
    counts,rows,_,_=bank()
    with pytest.raises(ValueError):
        fit_shared_calibration(counts,rows,LABELS,shared_sd=0)
    basis,names=technical_basis([f'L{i}|GC{j}|WPS{k}' for i in range(8) for j in range(4) for k in range(3)])
    assert basis.shape[1]==7
    assert np.allclose(basis.T@basis/len(basis),np.eye(7))
