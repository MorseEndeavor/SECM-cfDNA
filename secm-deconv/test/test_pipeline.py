import csv
from pathlib import Path

import numpy as np
import pytest

from secm_deconv.features import extract
from secm_deconv.inference import fit_bundle, infer_bundle
from secm_deconv.io import load_bundle
from secm_deconv.reference_model import (train_reference_model,
                                         transform_with_reference_model)
from secm_deconv.separation import separate


def write_bed(path, short, long):
    with open(path, "w") as handle:
        for i, length in enumerate([100]*short+[200]*long):
            start = 10+i
            handle.write(f"chr1\t{start}\t{start+length}\t0.5\t30\t{'+' if i%2 else '-'}\n")


def fixture(tmp_path, reused=False):
    for sample, values in {"M":(900,100), "E":(100,900), "X0":(660,340), "X1":(708,292)}.items():
        write_bed(tmp_path/f"{sample}.bed", *values)
    manifest = tmp_path/"manifest.tsv"
    manifest.write_text(
        "sample\tbed\trole\tstage\tpatient\tbatch\tbase_id\tspike_fraction\tindependent_library\n"
        "M\tM.bed\tmaternal_reference\tCC\tP1\tB1\t\t0\tfalse\n"
        "E\tE.bed\tembryo_reference\tD5\tP2\tB1\t\t0\tfalse\n"
        f"X0\tX0.bed\tmixed\tD5\tP1\tB1\tG1\t0\t{'false' if reused else 'true'}\n"
        f"X1\tX1.bed\tmixed\tD5\tP1\tB1\tG1\t0.2\t{'false' if reused else 'true'}\n", encoding="utf-8")
    return manifest


def test_end_to_end_and_conservation(tmp_path):
    manifest = fixture(tmp_path)
    bundle, model, output = tmp_path/"bundle", tmp_path/"model", tmp_path/"separated"
    extract(manifest, bundle)
    fit_bundle(bundle, model, reference_draws=48, grid_points=501, seed=3)
    assert (model/"reference_model"/"reference_model.json").exists()
    assert (model/"reference_model"/"reference_bank.npz").exists()
    with open(model/"maternal_summary.tsv") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 2
    assert rows[0]["batch_model"] == "hierarchical"
    assert (model/"batch_effects.tsv").exists()
    assert rows[0]["maternal_reference_mode"] == "paired"
    assert abs(float(rows[0]["base_maternal_mean"])-0.7) < 0.06
    separate(bundle, model, output)
    with open(output/"X0"/"length.tsv") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            assert abs(float(row["observed_count"])-float(row["maternal_expected"])-float(row["embryo_expected"])) < 1e-8


def test_reused_spike_reads_must_not_be_pseudoreplicates(tmp_path):
    bundle = tmp_path/"bundle"
    extract(fixture(tmp_path, reused=True), bundle)
    with pytest.raises(ValueError, match="reuse the same base reads"):
        fit_bundle(bundle, tmp_path/"model", reference_draws=32, grid_points=201)


def test_counts_equal_eligible_fragments(tmp_path):
    bundle = tmp_path/"bundle"
    extract(fixture(tmp_path), bundle)
    _, counts, _ = load_bundle(bundle)
    np.testing.assert_array_equal(counts.sum(axis=1), [1000,1000,1000,1000])


def test_unpaired_embryo_uses_population_maternal_reference(tmp_path):
    manifest = fixture(tmp_path)
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text.replace("M\tM.bed\tmaternal_reference\tCC\tP1\tB1",
                                     "M\tM.bed\tmaternal_reference\tCC\tP9\tB1"), encoding="utf-8")
    bundle, model = tmp_path/"bundle", tmp_path/"model"
    extract(manifest, bundle)
    fit_bundle(bundle, model, reference_draws=48, grid_points=501, seed=3)
    with open(model/"maternal_summary.tsv") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows[0]["maternal_reference_mode"] == "batch_population"
    assert "unpaired_maternal_population_reference" in rows[0]["flags"]


def test_optimized_periodic_gc_wps_end_to_end(tmp_path):
    def write_gc_bed(path, lengths, gc):
        with open(path, "w") as handle:
            for i, length in enumerate(lengths):
                start = i * 500
                handle.write(f"chr1\t{start}\t{start+length}\t{gc}\t60\t+\n")

    write_gc_bed(tmp_path/"M.bed", [60,70,80,90]*50, 0.35)
    write_gc_bed(tmp_path/"E.bed", [61,71,81,91]*50, 0.65)
    write_gc_bed(tmp_path/"X.bed", [60,71,80,91]*50, 0.45)
    peaks = tmp_path/"wps.bed"
    peaks.write_text("".join(
        f"chr1\t{i*500+80}\t{i*500+81}\t.\t.\t.\t{i*500+80}\t.\n"
        for i in range(220)), encoding="utf-8")
    manifest = tmp_path/"manifest.tsv"
    manifest.write_text(
        "sample\tbed\trole\tstage\tpatient\tbatch\n"
        "M\tM.bed\tmaternal_reference\tCC\tP1\tB1\n"
        "E\tE.bed\tembryo_reference\tD5\tP2\tB1\n"
        "X\tX.bed\tmixed\tD5\tP1\tB1\n", encoding="utf-8")
    bundle, model, output = tmp_path/"bundle", tmp_path/"model", tmp_path/"separated"
    extract(manifest, bundle, feature_profile="periodic-gc-wps", wps_peaks=peaks)
    _, counts, spec = load_bundle(bundle)
    assert spec["feature_profile"] == "periodic_length_gc_wps"
    assert counts.shape[1] == len(spec["labels"])
    assert counts.sum(axis=1).tolist() == [200, 200, 200]
    fit_bundle(bundle, model, reference_draws=32, grid_points=201, seed=3)
    with open(model/"maternal_summary.tsv") as handle:
        row = next(csv.DictReader(handle, delimiter="\t"))
    assert "wps_reference_not_independent" in row["flags"]
    separate(bundle, model, output)
    assert (output/"X"/"weighted_fragments.bed.gz").exists()


def test_reusable_reference_model_transform_infer_and_separate(tmp_path):
    full_manifest = fixture(tmp_path)
    full_bundle = tmp_path/"full_bundle"
    extract(full_manifest, full_bundle)

    reference_model = tmp_path/"reference_model"
    train_reference_model(full_bundle, reference_model)
    assert (reference_model/"reference_model.json").exists()
    assert (reference_model/"reference_bank.npz").exists()

    target_manifest = tmp_path/"targets.tsv"
    target_manifest.write_text(
        "sample\tbed\trole\tstage\tpatient\tbatch\tbase_id\tspike_fraction\tindependent_library\n"
        "X0\tX0.bed\tmixed\tD5\tP1\tB1\tG1\t0\ttrue\n"
        "X1\tX1.bed\tmixed\tD5\tP1\tB1\tG1\t0.2\ttrue\n",
        encoding="utf-8")
    target_bundle = tmp_path/"target_bundle"
    transform_with_reference_model(target_manifest, reference_model, target_bundle)
    target_rows, target_counts, target_spec = load_bundle(target_bundle)
    _, full_counts, full_spec = load_bundle(full_bundle)
    assert [row["sample"] for row in target_rows] == ["X0", "X1"]
    assert target_spec == full_spec
    np.testing.assert_array_equal(target_counts, full_counts[2:])

    inference = tmp_path/"inference"
    infer_bundle(target_bundle, reference_model, inference,
                 reference_draws=48, grid_points=501, seed=3)
    with open(inference/"maternal_summary.tsv") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 2
    assert rows[0]["maternal_reference_mode"] == "paired"
    assert abs(float(rows[0]["base_maternal_mean"])-0.7) < 0.06

    separated = tmp_path/"reusable_separated"
    separate(target_bundle, inference, separated)
    assert (separated/"X0"/"weighted_fragments.bed.gz").exists()


def test_reusable_inference_is_invariant_to_unrelated_target_order(tmp_path):
    full_manifest = fixture(tmp_path)
    full_bundle = tmp_path/"full_bundle"
    extract(full_manifest, full_bundle)
    reference_model = tmp_path/"reference_model"
    train_reference_model(full_bundle, reference_model)

    one_manifest = tmp_path/"one.tsv"
    one_manifest.write_text(
        "sample\tbed\trole\tstage\tpatient\tbatch\n"
        "X0\tX0.bed\tmixed\tD5\tP1\tB1\n", encoding="utf-8")
    one_bundle = tmp_path/"one_bundle"
    transform_with_reference_model(one_manifest, reference_model, one_bundle)
    infer_bundle(one_bundle, reference_model, tmp_path/"one_fit",
                 reference_draws=32, grid_points=201, seed=7)

    write_bed(tmp_path/"A.bed", 500, 500)
    two_manifest = tmp_path/"two.tsv"
    two_manifest.write_text(
        "sample\tbed\trole\tstage\tpatient\tbatch\n"
        "A\tA.bed\tmixed\tD5\tP3\tB1\n"
        "X0\tX0.bed\tmixed\tD5\tP1\tB1\n", encoding="utf-8")
    two_bundle = tmp_path/"two_bundle"
    transform_with_reference_model(two_manifest, reference_model, two_bundle)
    infer_bundle(two_bundle, reference_model, tmp_path/"two_fit",
                 reference_draws=32, grid_points=201, seed=7)

    def estimate(path, sample):
        with open(path/"maternal_summary.tsv") as handle:
            return {row["sample"]: float(row["base_maternal_mean"])
                    for row in csv.DictReader(handle, delimiter="\t")}[sample]
    assert estimate(tmp_path/"one_fit", "X0") == estimate(tmp_path/"two_fit", "X0")


def test_blank_reference_enables_three_source_inference_and_separation(tmp_path):
    def write_lengths(path, length_counts):
        with open(path, "w") as handle:
            index = 0
            for length, count in length_counts.items():
                for _ in range(count):
                    start = 10+index*400
                    handle.write(f"chr1\t{start}\t{start+length}\t0.5\t30\t+\n")
                    index += 1

    write_lengths(tmp_path/"M.bed", {100: 3000})
    write_lengths(tmp_path/"E.bed", {200: 3000})
    write_lengths(tmp_path/"B.bed", {300: 3000})
    write_lengths(tmp_path/"X.bed", {100: 300, 200: 500, 300: 200})
    manifest = tmp_path/"manifest_three.tsv"
    manifest.write_text(
        "sample\tbed\trole\tstage\tpatient\tbatch\tbase_id\tspike_fraction\tindependent_library\n"
        "M\tM.bed\tmaternal_reference\tCC\tP1\tB1\t\t0\tfalse\n"
        "E\tE.bed\tembryo_reference\tD5\tP2\tB1\t\t0\tfalse\n"
        "B\tB.bed\tblank_reference\tblank\tBL1\tB1\t\t0\tfalse\n"
        "X\tX.bed\tmixed\tD5\tP3\tB1\tX\t0\ttrue\n", encoding="utf-8")
    bundle, model, output = tmp_path/"three_bundle", tmp_path/"three_model", tmp_path/"three_sep"
    extract(manifest, bundle)
    fit_bundle(bundle, model, reference_draws=32, grid_points=201,
               simplex_resolution=60, unknown_component="reference", seed=12)
    with open(model/"maternal_summary.tsv") as handle:
        row = next(csv.DictReader(handle, delimiter="\t"))
    assert row["unknown_reference_mode"] == "blank_reference"
    assert abs(float(row["base_maternal_mean"])-0.3) < 0.05
    assert abs(float(row["base_embryo_mean"])-0.5) < 0.05
    assert abs(float(row["base_unknown_mean"])-0.2) < 0.05
    weights = np.load(model/"source_weights.npz")
    np.testing.assert_allclose(weights["maternal"]+weights["embryo"]+weights["unknown"], 1)
    separate(bundle, model, output)
    with open(output/"X"/"length.tsv") as handle:
        for value in csv.DictReader(handle, delimiter="\t"):
            reconstructed = sum(float(value[name]) for name in
                                ["maternal_expected", "embryo_expected", "unknown_expected"])
            assert abs(float(value["observed_count"])-reconstructed) < 1e-8


def test_required_unknown_component_rejects_missing_blank_reference(tmp_path):
    bundle = tmp_path/"bundle_no_blank"
    extract(fixture(tmp_path), bundle)
    with pytest.raises(ValueError, match="requires at least one blank_reference"):
        fit_bundle(bundle, tmp_path/"model_no_blank", reference_draws=32,
                   grid_points=201, unknown_component="reference")


def test_cross_fitted_residual_unknown_without_blank_references(tmp_path):
    def write_lengths(path, length_counts):
        with open(path, "w") as handle:
            index = 0
            for length, count in length_counts.items():
                for _ in range(count):
                    start = 10+index*400
                    handle.write(f"chr1\t{start}\t{start+length}\t0.5\t30\t+\n")
                    index += 1

    write_lengths(tmp_path/"RM.bed", {100: 4000})
    write_lengths(tmp_path/"RE.bed", {200: 4000})
    for patient in range(4):
        write_lengths(tmp_path/f"RX{patient}.bed", {100: 300, 200: 500, 300: 200})
    manifest = tmp_path/"manifest_residual.tsv"
    lines = [
        "sample\tbed\trole\tstage\tpatient\tbatch\tbase_id\tspike_fraction\tindependent_library",
        "RM\tRM.bed\tmaternal_reference\tCC\tPM\tB1\t\t0\tfalse",
        "RE\tRE.bed\tembryo_reference\tD5\tPE\tB1\t\t0\tfalse"]
    lines.extend(f"RX{i}\tRX{i}.bed\tmixed\tD5\tP{i}\tB1\tG{i}\t0\ttrue"
                 for i in range(4))
    manifest.write_text("\n".join(lines)+"\n", encoding="utf-8")
    bundle, model = tmp_path/"residual_bundle", tmp_path/"residual_model"
    extract(manifest, bundle)
    fit_bundle(bundle, model, reference_draws=32, grid_points=201,
               simplex_resolution=60, unknown_component="residual",
               residual_min_groups=3, residual_z=2,
               reference_decontamination="estimate",
               decontamination_effective_n=1500,
               decontamination_burn_in=20, seed=13)
    with open(model/"maternal_summary.tsv") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 4
    assert all(row["unknown_reference_mode"] == "cross_fitted_residual" for row in rows)
    assert all(abs(float(row["base_unknown_mean"])-0.2) < 0.06 for row in rows)
    model_json = (model/"model.json").read_text(encoding="utf-8")
    assert '"residual_candidate_profiles": 4' in model_json


def test_residual_unknown_requires_other_patients(tmp_path):
    bundle = tmp_path/"bundle_residual_small"
    extract(fixture(tmp_path), bundle)
    with pytest.raises(ValueError, match="other patients with usable residual profiles"):
        fit_bundle(bundle, tmp_path/"model_residual_small", reference_draws=32,
                   grid_points=201, unknown_component="residual",
                   residual_min_groups=3)
