from pathlib import Path
import numpy as np
import pytest
from secm_deconv.features import FeatureSpec
from secm_deconv.io import save_bundle
from secm_deconv.inference import fit_bundle

def test_shared_end_to_end_and_resume(tmp_path):
    spec=FeatureSpec.create([1,100,200],0,False)
    rows=[]; counts=[]
    for role,p in [('maternal_reference',[.7,.2,.1]),('embryo_reference',[.1,.2,.7])]:
        for b in ['A','B']:
            for donor in range(2):
                name=f'{role}-{b}-{donor}'
                rows.append(dict(sample=name,bed='unused.bed',role=role,stage='D5',patient=name,batch=b,base_id=name,spike_fraction='0',independent_library='true'))
                counts.append(np.array(p)*10000)
    rows.append(dict(sample='target',bed='unused.bed',role='mixed',stage='D5',patient='heldout',batch='NEW',base_id='target',spike_fraction='0',independent_library='true'))
    counts.append(np.array([.34,.2,.46])*10000)
    bundle=tmp_path/'bundle'; output=tmp_path/'output'
    save_bundle(bundle,counts,rows,spec.to_dict(),[])
    kwargs=dict(reference_draws=32,grid_points=201,batch_model='shared',unknown_component='off',reference_decontamination='off',likelihood='dirichlet_multinomial',resume=True)
    fit_bundle(bundle,output,**kwargs)
    before=(output/'maternal_summary.tsv').read_bytes()
    fit_bundle(bundle,output,**kwargs)
    assert before==(output/'maternal_summary.tsv').read_bytes()
    assert 'shared_unseen_batch_prior_predictive' in before.decode()
    assert (output/'shared_batch_effects.tsv').exists()
    with pytest.raises(ValueError,match='requires reference-decontamination=off'):
        fit_bundle(bundle,tmp_path/'invalid',**(kwargs|{'reference_decontamination':'estimate'}))
