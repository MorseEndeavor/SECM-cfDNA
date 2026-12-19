from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


REQUIRED_MANIFEST = {"sample", "bed", "role", "stage", "patient", "batch"}
VALID_ROLES = {"maternal_reference", "embryo_reference", "blank_reference", "mixed"}


def open_text(path, mode="rt"):
    path = str(path)
    return gzip.open(path, mode, encoding="utf-8") if path.endswith(".gz") else open(path, mode, encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_tsv(path, fields, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open_text(path, "wt") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_manifest(path):
    base = Path(path).resolve().parent
    with open_text(path) as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows or not REQUIRED_MANIFEST.issubset(rows[0]):
        raise ValueError("manifest requires: sample, bed, role, stage, patient, batch")
    if len({r["sample"] for r in rows}) != len(rows):
        raise ValueError("sample identifiers must be unique")
    for row in rows:
        missing = [key for key in REQUIRED_MANIFEST if not row.get(key, "").strip()]
        if missing:
            raise ValueError(f"{row.get('sample', '<unknown>')}: empty fields {missing}")
        if row["role"] not in VALID_ROLES:
            raise ValueError(f"invalid role {row['role']!r}; expected one of {sorted(VALID_ROLES)}")
        bed = Path(row["bed"])
        bed = bed if bed.is_absolute() else base / bed
        if not bed.exists():
            raise FileNotFoundError(bed)
        row["bed"] = str(bed.resolve())
        row.setdefault("base_id", "")
        row.setdefault("spike_fraction", "0")
        row.setdefault("independent_library", "false")
        row.setdefault("contamination_prior_mean", "")
        row.setdefault("contamination_prior_strength", "")
        spike = float(row["spike_fraction"] or 0)
        if not np.isfinite(spike) or spike < 0 or spike >= 1:
            raise ValueError("spike_fraction must be an observed post-filter fragment fraction in [0,1)")
        row["spike_fraction"] = str(spike)
        independent = row["independent_library"].strip().lower()
        if independent not in {"true", "false"}:
            raise ValueError("independent_library must be true or false")
        row["independent_library"] = independent
        if row["role"] == "embryo_reference":
            if row["contamination_prior_mean"]:
                value = float(row["contamination_prior_mean"])
                if not np.isfinite(value) or not 0 < value < 1:
                    raise ValueError("contamination_prior_mean must be in (0,1)")
            if row["contamination_prior_strength"]:
                value = float(row["contamination_prior_strength"])
                if not np.isfinite(value) or value <= 0:
                    raise ValueError("contamination_prior_strength must be positive")
        if row["role"] == "mixed" and not row["base_id"]:
            row["base_id"] = row["sample"]
    return rows


def save_bundle(directory, counts, manifest, feature_spec, qc):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "counts.npz", counts=np.asarray(counts, dtype=np.int64))
    fields = list(manifest[0])
    write_tsv(directory / "manifest.tsv", fields, ([r.get(f, "") for f in fields] for r in manifest))
    write_json(directory / "features.json", feature_spec)
    write_tsv(directory / "qc.tsv", ["sample", "bed_rows", "eligible_fragments", "unknown_motif",
              "feature_excluded_rows"], qc)


def load_bundle(directory):
    directory = Path(directory)
    with open_text(directory / "manifest.tsv") as handle:
        manifest = list(csv.DictReader(handle, delimiter="\t"))
    counts = np.load(directory / "counts.npz", allow_pickle=False)["counts"]
    spec = json.loads((directory / "features.json").read_text(encoding="utf-8"))
    if counts.shape != (len(manifest), len(spec["labels"])):
        raise ValueError("bundle dimensions are inconsistent")
    if (counts < 0).any() or not np.isfinite(counts).all() or (counts.sum(axis=1) <= 0).any():
        raise ValueError("invalid count matrix")
    return manifest, counts, spec
