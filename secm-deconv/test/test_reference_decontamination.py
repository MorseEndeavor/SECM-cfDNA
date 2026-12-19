import csv
import json

import numpy as np
import pytest

from secm_deconv.features import extract
from secm_deconv.inference import fit_bundle
from secm_deconv.model import total_variation
from secm_deconv.reference_decontamination import (audit_reference_bundle,
                                                   decontaminate_embryo_references)
from secm_deconv.reference_model import load_reference_model


def test_gibbs_recovers_reference_contamination_and_embryo_profile():
    rng = np.random.default_rng(31)
    maternal = np.array([0.82, 0.10, 0.05, 0.03])
    embryo = np.array([0.04, 0.08, 0.80, 0.08])
    contamination = np.array([0.05, 0.20, 0.40])
    counts = []
    manifest = []
    for i in range(3):
        counts.append(rng.multinomial(30000, maternal))
        manifest.append({"sample": f"M{i}", "role": "maternal_reference",
                         "stage": "CC", "patient": f"P{i}", "batch": "B1"})
    for i, fraction in enumerate(contamination):
        counts.append(rng.multinomial(30000, fraction*maternal+(1-fraction)*embryo))
        manifest.append({"sample": f"E{i}", "role": "embryo_reference",
                         "stage": "D5", "patient": f"P{i}", "batch": "B1",
                         "contamination_prior_mean": str(fraction),
                         "contamination_prior_strength": "10"})
    result = decontaminate_embryo_references(
        np.asarray(counts), manifest, [3, 4, 5], draws=96,
        effective_n=8000, burn_in=80, seed=17)
    estimates = result.contamination_draws.mean(axis=0)
    assert np.max(np.abs(estimates-contamination)) < 0.08
    assert total_variation(result.embryo_profile_draws.mean(axis=0), embryo) < 0.06
    assert np.all(result.posterior_predictive_tv < 0.05)
    assert np.all(result.contamination_ess > 0)
    with pytest.raises(ValueError, match="effective_n must be positive"):
        decontaminate_embryo_references(
            np.asarray(counts), manifest, [3, 4, 5], draws=32,
            effective_n=0, burn_in=1)


def test_end_to_end_uses_decontaminated_stage_reference(tmp_path):
    def bed(path, length_counts):
        with open(path, "w") as handle:
            index = 0
            for length, count in length_counts.items():
                for _ in range(count):
                    start = 10+index*400
                    handle.write(f"chr1\t{start}\t{start+length}\t0.5\t30\t+\n")
                    index += 1

    bed(tmp_path/"M.bed", {100: 4000})
    contaminations = [0.05, 0.20, 0.35]
    for i, fraction in enumerate(contaminations):
        bed(tmp_path/f"E{i}.bed", {100: int(4000*fraction),
                                    200: 4000-int(4000*fraction)})
    bed(tmp_path/"X.bed", {100: 300, 200: 700})
    manifest = tmp_path/"manifest.tsv"
    lines = [
        "sample\tbed\trole\tstage\tpatient\tbatch\tbase_id\tspike_fraction\tindependent_library\tcontamination_prior_mean\tcontamination_prior_strength",
        "M\tM.bed\tmaternal_reference\tCC\tPM\tB1\t\t0\tfalse\t\t"]
    lines.extend(
        f"E{i}\tE{i}.bed\tembryo_reference\tD5\tPE{i}\tB1\t\t0\tfalse\t{fraction}\t10"
        for i, fraction in enumerate(contaminations))
    lines.append("X\tX.bed\tmixed\tD5\tPE0\tB1\tX\t0\ttrue\t\t")
    manifest.write_text("\n".join(lines)+"\n", encoding="utf-8")
    bundle = tmp_path/"bundle"
    extract(manifest, bundle)
    audit = tmp_path/"reference_audit"
    audit_reference_bundle(bundle, audit, draws=32, effective_n=1500,
                           burn_in=20, seed=7)
    assert (audit/"embryo_reference_contamination.tsv").exists()
    assert (audit/"decontaminated_embryo_profiles.npz").exists()
    assert (audit/"reference_decontamination_model.json").exists()
    raw, corrected = tmp_path/"raw", tmp_path/"corrected"
    fit_bundle(bundle, raw, reference_draws=32, grid_points=401,
               unknown_component="off", seed=8)
    fit_bundle(bundle, corrected, reference_draws=32, grid_points=401,
               unknown_component="off", reference_decontamination="estimate",
               decontamination_effective_n=2000,
               decontamination_burn_in=30, seed=8)

    def estimate(path):
        with open(path/"maternal_summary.tsv") as handle:
            return float(next(csv.DictReader(handle, delimiter="\t"))["base_maternal_mean"])

    assert abs(estimate(corrected)-0.30) < 0.07
    assert abs(estimate(corrected)-0.30) < abs(estimate(raw)-0.30)
    with open(corrected/"embryo_reference_contamination.tsv") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 2
    assert all(row["target_base_id"] == "X" for row in rows)
    assert "E0" not in {row["reference_sample"] for row in rows}
    assert all(float(row["ci_high"]) > float(row["ci_low"]) for row in rows)

    # Version-1 banks remain readable and receive empty per-library priors.
    reference = corrected/"reference_model"
    model_path = reference/"reference_model.json"
    metadata = json.loads(model_path.read_text(encoding="utf-8"))
    metadata["reference_model_version"] = 1
    model_path.write_text(json.dumps(metadata), encoding="utf-8")
    bank_path = reference/"reference_bank.npz"
    bank = np.load(bank_path)
    legacy = {key: bank[key] for key in bank.files
              if key not in {"contamination_prior_means", "contamination_prior_strengths"}}
    np.savez_compressed(bank_path, **legacy)
    _, legacy_manifest, _, _ = load_reference_model(reference)
    assert all(row["contamination_prior_mean"] == "" for row in legacy_manifest)
