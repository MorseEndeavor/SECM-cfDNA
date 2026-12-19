from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import FeatureSpec
from .inference import maternal_reference_ids
from .io import load_bundle, write_json, write_tsv
from .model import dirichlet_parameters


def maternal_only(bundle, output, fractions, matching="auto", prior_strength=1.0):
    if (Path(bundle)/'joint_raw.json').exists() or (Path(bundle)/'joint_transform.json').exists():
        raise ValueError('sensitivity is a categorical-only helper; compare explicit joint infer runs instead')
    manifest, counts, spec = load_bundle(bundle)
    feature_spec = FeatureSpec.from_dict(spec)
    fractions = np.asarray(fractions, float)
    if len(fractions) == 0 or np.any(~np.isfinite(fractions)) or np.any((fractions < 0) | (fractions >= 1)):
        raise ValueError("scenario fractions must be in [0,1)")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for i, row in enumerate(manifest):
        if row["role"] != "mixed": continue
        refs, reference_mode = maternal_reference_ids(manifest, row, matching)
        if not refs: raise ValueError(f"{row['sample']}: no matching maternal reference")
        alpha = dirichlet_parameters(counts[refs], prior_strength)
        maternal = alpha/alpha.sum()
        observed = counts[i]/counts[i].sum()
        upper = float(np.min(observed/maternal))
        for scenario, fraction in enumerate(fractions):
            residual = (observed-fraction*maternal)/(1-fraction)
            negative_mass = float(-residual[residual < 0].sum())
            summary.append([row["sample"], reference_mode, len({manifest[j]["patient"] for j in refs}),
                            fraction, upper, negative_mass,
                            int((residual < 0).sum()), 1/(1-fraction)])
            write_tsv(output/f"sample_{i}.scenario_{scenario}.tsv",
                ["feature", "observed_probability", "assumed_maternal_probability", "signed_embryo_residual"],
                zip(feature_spec.labels, observed, fraction*maternal, residual))
    if not summary: raise ValueError("no mixed samples")
    write_tsv(output/"scenario_summary.tsv", ["sample", "maternal_reference_mode",
        "maternal_reference_patients", "ASSUMED_maternal_fraction",
        "empirical_nonnegative_upper_bound", "negative_residual_mass", "negative_bins", "noise_amplification"], summary)
    write_json(output/"interpretation.json", {"estimated_fraction": None,
        "warning": "No embryo reference: absolute maternal fraction is not identifiable. Fractions are assumptions, the empirical bound is descriptive, and signed residuals are intentionally not clipped."})
