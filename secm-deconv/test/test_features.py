import pytest

from secm_deconv.features import (FeatureEncoder, FeatureSpec, WPSCenterIndex,
                                  build_spec, category, learn_periodic_centers)


class FakeFasta:
    def __init__(self, sequence):
        self.sequence = sequence

    def fetch(self, chrom, start, end):
        if chrom != "chr1" or start < 0 or end > len(self.sequence):
            return None
        return self.sequence[start:end]


def test_feature_spec_round_trip_and_dimensions():
    spec = FeatureSpec.create([1, 101, 201], motif_k=1)
    assert len(spec.labels) == 3 * 17
    assert spec.categories_per_length_bin == 17
    restored = FeatureSpec.from_dict(spec.to_dict())
    assert restored == spec


def test_encoder_returns_one_reproducible_joint_category():
    spec = FeatureSpec.create([1, 101, 201], motif_k=1)
    fasta = FakeFasta("ACGT" * 100)
    encoder = FeatureEncoder(spec, fasta)
    index = encoder.encode("chr1", 0, 100)
    assert encoder.label("chr1", 0, 100) == "L1_100|A|A"
    assert category("chr1", 0, 100, spec.to_dict(), fasta) == index


def test_feature_schema_rejects_tampered_labels():
    value = build_spec([1, 101], 0)
    value["labels"][0] = "changed"
    with pytest.raises(ValueError, match="labels"):
        FeatureSpec.from_dict(value)


def test_periodic_gc_wps_encoding_and_round_trip(tmp_path):
    peaks = tmp_path / "wps.bed"
    peaks.write_text("chr1\t80\t81\t.\t.\t.\t80\t.\nchr1\t280\t281\t.\t.\t.\t280\t.\n")
    spec = FeatureSpec.create_periodic_gc(
        [60, 70, 80], gc_column=4, wps_path=peaks,
        period_bp=10, phase_bp=0, wps_edge_low=63, wps_edge_high=103)
    assert len(spec.labels) == 5 * 6 * 3
    restored = FeatureSpec.from_dict(spec.to_dict())
    assert restored == spec
    encoder = FeatureEncoder(spec, wps=WPSCenterIndex(peaks))
    fields = ["chr1", "0", "100", "0.45"]
    # Both endpoints are 80/19 bp from the nearest center, hence one WPS edge hit.
    index = encoder.encode("chr1", 0, 100, fields)
    assert spec.labels[index].endswith("|WPS1")
    assert "GC0.40_0.50" in spec.labels[index]


def test_periodic_centers_ignore_mixed_targets(tmp_path):
    def bed(name, lengths):
        path = tmp_path / name
        path.write_text("".join(f"chr1\t{i*1000}\t{i*1000+n}\t0.5\n" for i, n in enumerate(lengths)))
        return str(path)
    manifest = [
        {"sample": "M", "bed": bed("m.bed", [60,70,80,90]*20), "role": "maternal_reference"},
        {"sample": "E", "bed": bed("e.bed", [61,71,81,91]*20), "role": "embryo_reference"},
        {"sample": "X", "bed": bed("x.bed", [400]*100), "role": "mixed"},
    ]
    first = learn_periodic_centers(manifest)
    manifest[2]["bed"] = bed("x2.bed", [20]*100)
    second = learn_periodic_centers(manifest)
    assert first[1:] == second[1:]
    assert list(first[0]) == list(second[0])
