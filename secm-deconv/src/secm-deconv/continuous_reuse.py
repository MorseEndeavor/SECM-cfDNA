"""Clone exact-length references/bundles for bandwidth sensitivity without BED I/O."""
from pathlib import Path
import json
import shutil
from .features import FeatureSpec
from .continuous_length import is_continuous,describe
from .reference_model import load_reference_model
from .io import load_bundle,write_json,sha256


def retune_reference(model_directory,output,bandwidth_bp=None,conditional_shrinkage=None):
    source=Path(model_directory)
    model,_,_,spec=load_reference_model(source)
    if not is_continuous(spec):
        raise ValueError('old periodic reference counts cannot be converted to exact-length counts; re-extract BEDs')
    settings=spec.to_dict()
    if bandwidth_bp is not None:settings['length_bandwidth_bp']=bandwidth_bp
    if conditional_shrinkage is not None:settings['length_conditional_shrinkage']=conditional_shrinkage
    new_spec=FeatureSpec.from_dict(settings)
    output=Path(output)
    if output.exists():raise ValueError('retuned reference output already exists; use a new directory')
    output.mkdir(parents=True)
    for name in ['reference_bank.npz','reference_manifest.tsv']:
        shutil.copy2(source/name,output/name)
    model['feature_spec']=new_spec.to_dict()
    model['continuous_length']=describe(new_spec)
    model['derived_reference']=dict(parent_model=str(source.resolve()),
        parent_model_sha256=sha256(source/'reference_model.json'),
        reference_bank_unchanged_sha256=sha256(output/'reference_bank.npz'),
        change='only continuous likelihood bandwidth/shrinkage; exact integer statistics unchanged')
    write_json(output/'reference_model.json',model)


def rebind_bundle(bundle,model_directory,output):
    source=Path(bundle);model_dir=Path(model_directory)
    _,_,old_dict=load_bundle(source)
    model,_,_,spec=load_reference_model(model_dir)
    old_spec=FeatureSpec.from_dict(old_dict)
    if not (is_continuous(spec) and is_continuous(old_spec)):
        raise ValueError('rebind requires exact-length continuous profiles, not old periodic bundles')
    a=old_spec.to_dict();b=spec.to_dict()
    for key in ['length_bandwidth_bp','length_conditional_shrinkage']:
        a.pop(key);b.pop(key)
    if a!=b:raise ValueError('encoding contracts differ beyond continuous likelihood settings')
    bank_hash=sha256(model_dir/model['artifacts']['reference_bank'])
    link=source/'reference_model_link.json'
    if link.exists() and json.loads(link.read_text(encoding='utf-8')).get('reference_bank_sha256')!=bank_hash:
        raise ValueError('reference bank differs; rebind is only for unchanged-bank sensitivity')
    output=Path(output)
    if output.exists():raise ValueError('rebound bundle output already exists; use a new directory')
    output.mkdir(parents=True)
    for name in ['counts.npz','manifest.tsv','qc.tsv']:
        if (source/name).is_file():shutil.copy2(source/name,output/name)
    write_json(output/'features.json',spec.to_dict())
    write_json(output/'reference_model_link.json',dict(
        reference_model=str(model_dir.resolve()),
        reference_model_sha256=sha256(model_dir/'reference_model.json'),
        reference_bank_sha256=bank_hash))
    write_json(output/'continuous_rebind.json',dict(parent_bundle=str(source.resolve()),
        parent_features_sha256=sha256(source/'features.json'),
        unchanged_counts_sha256=sha256(output/'counts.npz'),BEDs_reread=False))
