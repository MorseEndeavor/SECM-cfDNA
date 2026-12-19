from __future__ import annotations

import csv
import json
from pathlib import Path


def make_report(model_directory, output):
    model_directory = Path(model_directory)
    with open(model_directory/"maternal_summary.tsv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    flag_counts = {}
    for row in rows:
        for flag in row["flags"].split(";"):
            flag_counts[flag] = flag_counts.get(flag, 0)+1
    unknown_enabled = any(row.get("unknown_reference_mode") != "off" for row in rows)
    decontamination_enabled = any(
        row.get("embryo_reference_decontamination") == "estimate" for row in rows)
    batch_enabled = any(row.get("batch_model") == "hierarchical" for row in rows)
    shared_enabled = any(row.get('batch_model')=='shared' for row in rows)
    metadata_path=model_directory/'model.json'
    metadata=json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
    joint=metadata.get('model_type')=='secm_joint_crossfit_inference'
    composition_text = (
        "The three-source base composition received a Dirichlet prior and was integrated on a triangular simplex grid. "
        if unknown_enabled else
        "The maternal fraction received a Beta prior and was integrated on a numerical grid. ")
    lines = ["# SECM maternal cfDNA deconvolution report", "",
        "## Analysis scope", "",
        f"- Mixed libraries analysed: {len(rows)}",
        "- Independent experimental unit: patient/embryo; fragments are subsamples, not biological replicates.",
        "- Estimated quantities: fractions of eligible sequenced fragments attributed to maternal, embryonic and operational out-of-reference components.",
        "", "## Model", "",
        "Reference source profiles were assigned Dirichlet posteriors from reference fragment counts. "
        "Paired maternal references were preferred; otherwise donor-weighted batch or population references were used. "
        "External reference uncertainty was propagated with the configured cut or joint coupling rule. "
        + ("Source profiles were conditioned through a global-to-batch Dirichlet hierarchy, with target-batch evidence shrunk toward the cross-batch profile. "
           if batch_enabled else "")
        + ("Reference-only shared log-spectrum offsets were estimated with source-stage intercepts and shrinkage; for the joint model these are three polynomial axes on the classifier-score scale, not raw length/GC axes. " if shared_enabled else "")
        + ("Maternal contamination in embryo references was estimated by Gibbs data augmentation before target inference. "
           if decontamination_enabled else "")
        + composition_text + "Reference-profile uncertainty was marginalized by Monte Carlo integration.",
        *( ["", "Joint encoder", "",
             "Length, GC category, WPS edge hits and twelve cut-sequence triplets were trained together. Each donor-crossfit encoder retained its own held-out integer score-count reference bank. Component posteriors and fragment allocations were averaged with equal weights; correlated fold likelihoods were not multiplied. There is no additional independent length likelihood or Gaussian length smoothing. Tree and score-bin discontinuities can remain. TV diagnostics are on the joint-score scale."] if joint else []),
        "", "## Diagnostic flags", ""]
    lines.extend(f"- {key}: {value}" for key, value in sorted(flag_counts.items()))
    lines.extend(["", "## Reporting boundaries", "",
        "- The unknown component represents a blank-derived or cross-fitted residual profile; it is not an identified biological cell type.",
        "- Embryo-reference contamination estimates are conditional on their prespecified Beta priors and effective fragment count.",
        "- Batch estimates are conditional on the reference batch labels, empirical-Bayes concentration and capped batch effective count; source and batch must both be represented to identify their effects.",
        "- Posterior intervals quantify the implemented model; they do not cover sources unlike all supplied references or protocol mismatch.",
        "- A narrow interval is not evidence that source references are biologically valid.",
        "- Weighted fragments are probabilistic expected allocations, not molecular ground truth.",
        "- Pregnancy-outcome validation must split all embryos, stages and references from the same patient into the same fold.",
        "- Spike-in libraries sharing reused base reads are not independent and must not be multiplied in one likelihood."])
    Path(output).write_text("\n".join(lines)+"\n", encoding="utf-8")
