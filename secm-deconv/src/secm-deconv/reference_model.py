from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import FeatureSpec, transform
from .features import validate_cut_manifest
from .continuous_length import describe as describe_continuous, is_continuous
from .io import load_bundle, sha256, write_json, write_tsv


REFERENCE_MODEL_VERSION = 2
SUPPORTED_REFERENCE_MODEL_VERSIONS = {1, 2}


def _train_categorical_reference_model(bundle, output, *, prior_strength=1.0,
                          equal_library_weight=False):
    """Freeze the feature vocabulary and reference sufficient statistics.

    The saved model contains donor-level counts rather than only pooled means,
    preserving the empirical donor hierarchy for later target inference.
    """
    manifest, counts, spec_dict = load_bundle(bundle)
    spec = FeatureSpec.from_dict(spec_dict)
    validate_cut_manifest(spec,manifest)
    reference_ids = [i for i, row in enumerate(manifest)
                     if row["role"] in {"maternal_reference", "embryo_reference",
                                        "blank_reference"}]
    maternal_ids = [i for i in reference_ids
                    if manifest[i]["role"] == "maternal_reference"]
    embryo_ids = [i for i in reference_ids
                  if manifest[i]["role"] == "embryo_reference"]
    if not maternal_ids:
        raise ValueError("reference training requires at least one maternal_reference")
    if not embryo_ids:
        raise ValueError("reference training requires at least one embryo_reference")
    stages = sorted({manifest[i]["stage"] for i in embryo_ids})
    if any(not stage for stage in stages):
        raise ValueError("every embryo reference requires a stage")
    if prior_strength <= 0 or not np.isfinite(prior_strength):
        raise ValueError("prior_strength must be positive")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reference_manifest = [dict(manifest[i]) for i in reference_ids]
    reference_counts = counts[reference_ids]
    np.savez_compressed(
        output / "reference_bank.npz",
        counts=reference_counts.astype(np.int64),
        samples=np.asarray([r["sample"] for r in reference_manifest]),
        roles=np.asarray([r["role"] for r in reference_manifest]),
        stages=np.asarray([r["stage"] for r in reference_manifest]),
        patients=np.asarray([r["patient"] for r in reference_manifest]),
        batches=np.asarray([r["batch"] for r in reference_manifest]),
        contamination_prior_means=np.asarray(
            [r.get("contamination_prior_mean", "") for r in reference_manifest]),
        contamination_prior_strengths=np.asarray(
            [r.get("contamination_prior_strength", "") for r in reference_manifest]),
    )
    fields = list(reference_manifest[0])
    write_tsv(output / "reference_manifest.tsv", fields,
              ([row.get(field, "") for field in fields]
               for row in reference_manifest))
    model = {
        "model_type": "secm_deconv_reference",
        "reference_model_version": REFERENCE_MODEL_VERSION,
        "feature_spec": spec.to_dict(),
        "training_settings": {
            "prior_strength": float(prior_strength),
            "equal_library_weight": bool(equal_library_weight),
        },
        "reference_summary": {
            "n_maternal_libraries": len(maternal_ids),
            "n_embryo_libraries": len(embryo_ids),
            "n_blank_libraries": sum(manifest[i]["role"] == "blank_reference"
                                     for i in reference_ids),
            "maternal_patients": sorted({manifest[i]["patient"] for i in maternal_ids}),
            "embryo_stages": stages,
            "embryo_patients_by_stage": {
                stage: sorted({manifest[i]["patient"] for i in embryo_ids
                               if manifest[i]["stage"] == stage})
                for stage in stages
            },
        },
        "training_bundle": str(Path(bundle).resolve()),
        "training_bundle_hashes": {
            name: sha256(Path(bundle) / name)
            for name in ["counts.npz", "manifest.tsv", "features.json"]
        },
        "artifacts": {"reference_bank": "reference_bank.npz",
                      "reference_manifest": "reference_manifest.tsv"},
        "interpretation": (
            "Frozen feature vocabulary plus donor-level reference count sufficient "
            "statistics. New targets cannot update these reference data. Dirichlet "
            "profile draws are generated reproducibly during inference so observed "
            "between-donor heterogeneity is retained."),
    }
    if is_continuous(spec):
        model['continuous_length']=describe_continuous(spec)
    write_json(output / "reference_model.json", model)
    return model


def load_reference_model(directory):
    directory = Path(directory)
    path = directory / "reference_model.json"
    if not path.exists():
        raise FileNotFoundError(path)
    model = json.loads(path.read_text(encoding="utf-8"))
    if model.get("model_type") != "secm_deconv_reference":
        raise ValueError("not a SECM reusable reference model")
    version = int(model.get("reference_model_version", 0))
    if version not in SUPPORTED_REFERENCE_MODEL_VERSIONS:
        raise ValueError("unsupported reference model version")
    spec = FeatureSpec.from_dict(model["feature_spec"])
    bank_path = directory / model["artifacts"]["reference_bank"]
    bank = np.load(bank_path, allow_pickle=False)
    counts = bank["counts"]
    keys = ["samples", "roles", "stages", "patients", "batches"]
    if counts.ndim != 2 or counts.shape[1] != len(spec.labels):
        raise ValueError("reference bank dimensions do not match feature model")
    if any(len(bank[key]) != len(counts) for key in keys):
        raise ValueError("reference bank metadata dimensions are inconsistent")
    manifest = []
    for i in range(len(counts)):
        manifest.append({
            "sample": str(bank["samples"][i]),
            "role": str(bank["roles"][i]),
            "stage": str(bank["stages"][i]),
            "patient": str(bank["patients"][i]),
            "batch": str(bank["batches"][i]),
            "contamination_prior_mean": (str(bank["contamination_prior_means"][i])
                                           if "contamination_prior_means" in bank.files else ""),
            "contamination_prior_strength": (str(bank["contamination_prior_strengths"][i])
                                               if "contamination_prior_strengths" in bank.files else ""),
        })
    return model, manifest, np.asarray(counts, dtype=np.int64), spec


def _transform_categorical_reference_model(manifest, model_directory, output, *,
                                   fasta_path=None, feature_wps_peaks=None):
    model, _, _, spec = load_reference_model(model_directory)
    transform(manifest, output, spec, fasta_path=fasta_path,
              wps_path=feature_wps_peaks)
    # Record the immutable model identity used to encode this target bundle.
    bundle_meta = {
        "reference_model": str(Path(model_directory).resolve()),
        "reference_model_sha256": sha256(Path(model_directory) / "reference_model.json"),
        "reference_bank_sha256": sha256(Path(model_directory) /
                                         model["artifacts"]["reference_bank"]),
    }
    write_json(Path(output) / "reference_model_link.json", bundle_meta)
    return bundle_meta


def train_reference_model(bundle, output, *, prior_strength=1., equal_library_weight=False,
                          folds=3, score_bins=64, seed=42, target_manifest=None):
    if (Path(bundle)/'joint_raw.json').exists():
        from .joint_workflow import train_joint_bundle
        return train_joint_bundle(bundle, output, prior_strength, equal_library_weight,
                                  folds, score_bins, seed, target_manifest)
    return _train_categorical_reference_model(bundle, output,
        prior_strength=prior_strength, equal_library_weight=equal_library_weight)


def transform_with_reference_model(manifest, model_directory, output, *,
                                   fasta_path=None, feature_wps_peaks=None,tree_backend='auto',batch_size=32768):
    if (Path(model_directory)/'joint_reference.json').exists():
        from .joint_workflow import transform_joint
        return transform_joint(manifest, model_directory, output, fasta_path, feature_wps_peaks,
                               tree_backend,batch_size)
    if tree_backend!='auto' or batch_size!=32768:
        raise ValueError('tree-backend and batch-size options apply only to joint reference models')
    return _transform_categorical_reference_model(manifest, model_directory, output,
        fasta_path=fasta_path, feature_wps_peaks=feature_wps_peaks)
