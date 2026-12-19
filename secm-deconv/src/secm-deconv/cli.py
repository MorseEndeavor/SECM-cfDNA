from __future__ import annotations
from .regional_reconstruction import reconstruct_regional
from .te_reconstruction import reconstruct_te
from .continuous_reuse import retune_reference,rebind_bundle
from .cut_sequence import train_cut_encoder
from .joint_pipeline import train_joint_reference,infer_joint,REVISION

import argparse

from .features import extract
from .inference import fit_bundle, infer_bundle
from .reference_model import train_reference_model, transform_with_reference_model
from .reference_decontamination import audit_reference_bundle
from .report import make_report
from .sensitivity import maternal_only
from .separation import separate
from .validation import leave_one_patient_out, reference_recovery


def comma_ints(value): return [int(x) for x in value.split(",")]
def comma_floats(value): return [float(x) for x in value.split(",")]
def auto_or_positive(value):
    if value == "auto": return value
    number = float(value)
    if number <= 0: raise argparse.ArgumentTypeError("must be 'auto' or positive")
    return number

def retired_cut_encoder(*args,**kwargs):
    raise ValueError('Use extract --feature-profile joint followed by train-reference; no separate cut encoder is required.')


def add_batch_arguments(p, default='hierarchical'):
    p.add_argument("--batch-model", choices=["off", "hierarchical", "shared"],
                   default=default,
                   help="explicit global-to-batch source-profile hierarchy")
    p.add_argument("--batch-prior-strength", type=auto_or_positive, default="auto",
                   help="Dirichlet concentration around the global profile; auto estimates between-batch dispersion")
    p.add_argument("--batch-effective-n", type=float, default=1000,
                   help="capped target-batch reference evidence per source")
    p.add_argument("--batch-global-strength", type=float, default=1000,
                   help="effective information used for the cross-batch global profile")
    p.add_argument("--shared-batch-sd", type=float, default=.15,
                   help="Gaussian prior SD for shared low-dimensional log-spectrum offsets")
    p.add_argument("--source-batch-sd", type=float, default=0.,
                   help="optional source-specific offset SD; 0 disables interactions")
    p.add_argument("--batch-noise-floor", type=float, default=.15,
                   help="minimum donor-level log-spectrum residual SD")



def add_performance_arguments(p):
    p.add_argument("--workers", type=int, default=1,
                   help="parallel reference-draw workers; try 4, reduce if memory is limited")
    p.add_argument("--engine", choices=["optimized", "legacy"], default="optimized",
                   help="optimized exact-grid kernel or 0.10.0 numerical baseline")
    p.add_argument("--grid-chunk-size", type=int, default=256,
                   help="grid points per worker block; bounds temporary memory")
    p.add_argument("--resume", action="store_true",
                   help="reuse matching completed numerical checkpoints in the output directory")



def run_extract(a):
    if a.feature_profile == 'joint':
        if a.cut_encoder or a.motif_k or a.include_non_autosomes or a.length_bandwidth_bp or a.length_conditional_shrinkage:
            raise ValueError('joint uses autosomal exact-length/GC/WPS/cut inputs; no separate cut encoder or Gaussian options')
        from .joint_workflow import extract_joint
        return extract_joint(a.manifest, a.output, a.fasta, a.wps_peaks, a.gc_column,
            a.wps_center_column, a.wps_edge_low, a.wps_edge_high, a.max_fragments, a.seed,
            a.wps_reference_status)
    return extract(a.manifest, a.output, a.fasta, a.motif_k, a.length_edges,
        a.include_non_autosomes, a.feature_profile, a.gc_column, a.wps_peaks,
        a.wps_center_column, a.wps_edge_low, a.wps_edge_high, a.wps_reference_status,
        a.length_bandwidth_bp, a.length_conditional_shrinkage, a.cut_encoder, a.cut_score_bins)


def run_audit(a):
    from pathlib import Path
    options=dict(draws=a.draws,prior_strength=a.prior_strength,effective_n=a.effective_n,
        burn_in=a.burn_in,thin=a.thin,seed=a.seed,default_prior_mean=a.default_contamination_prior_mean,
        default_prior_strength=a.default_contamination_prior_strength,equal_library_weight=a.equal_library_weight,
        batch_model=a.batch_model,batch_prior_strength=a.batch_prior_strength,
        batch_effective_n=a.batch_effective_n,batch_global_strength=a.batch_global_strength)
    if (Path(a.bundle)/'joint_raw.json').exists():
        if not a.model:
            raise ValueError('joint audit requires --model pointing to train-reference output')
        from .joint_workflow import audit_joint_references
        return audit_joint_references(a.bundle,a.model,a.output,**options)
    return audit_reference_bundle(a.bundle,a.output,**options)


def parser():
    root = argparse.ArgumentParser(prog="secm-deconv", description="Bayesian maternal cfDNA deconvolution for embryo culture medium")
    from .version import __version__
    root.add_argument('--version',action='version',version=f'{__version__} ({REVISION})')
    sub = root.add_subparsers(dest="command", required=True)
    p=sub.add_parser('train-cut-encoder',help='RETIRED; use joint extract/train-reference')
    p.add_argument('--manifest',required=True);p.add_argument('--fasta',required=True);p.add_argument('--output',required=True)
    p.add_argument('--max-fragments',type=int,default=10000);p.add_argument('--seed',type=int,default=42)
    p.set_defaults(run=lambda a:retired_cut_encoder())
    p = sub.add_parser("extract")
    p.add_argument("--manifest", required=True); p.add_argument("--output", required=True)
    p.add_argument("--fasta"); p.add_argument("--motif-k", type=int, choices=[0,1,2], default=0)
    p.add_argument("--feature-profile", choices=["joint", "legacy", "periodic-gc", "periodic-gc-wps", "continuous-gc", "continuous-gc-wps"],
                   default="joint",
                   help="joint: full interaction model (default); other profiles retain categorical/continuous baselines")
    p.add_argument("--gc-column", type=int, default=4,
                   help="one-based BED column containing fragment GC in [0,1]")
    p.add_argument("--length-bandwidth-bp",type=float,default=0.0,
                   help="Gaussian SD in bp; default 0 OFF; positive values only for sensitivity")
    p.add_argument("--length-conditional-shrinkage",type=float,default=0.0,
                   help="conditional length shrinkage in donor units; default 0 OFF")
    p.add_argument('--cut-encoder',help='trusted portable JSON produced by train-cut-encoder')
    p.add_argument('--cut-score-bins',type=int,default=4,help='2..16 score bins plus a dedicated missing-sequence state')
    p.add_argument("--wps-peaks", help="maternal WPS peak BED used by periodic-gc-wps")
    p.add_argument("--wps-center-column", type=int, default=7,
                   help="one-based WPS BED column containing the peak center")
    p.add_argument("--wps-edge-low", type=int, default=63)
    p.add_argument("--wps-edge-high", type=int, default=103)
    p.add_argument("--wps-reference-status", choices=["exploratory", "independent"],
                   default="exploratory",
                   help="mark whether WPS peaks were built independently of evaluated libraries")
    p.add_argument("--length-edges", type=comma_ints, default=comma_ints("1,51,101,121,141,161,181,201,251,351,501,651,1001"))
    p.add_argument("--include-non-autosomes", action="store_true")
    p.add_argument('--max-fragments', type=int, default=10000, help='reference cache cap per library; mixed libraries retain all eligible fragments')
    p.add_argument('--seed', type=int, default=42)
    p.set_defaults(run=run_extract)
    p = sub.add_parser("train-reference",
        help="freeze a reusable encoder and donor-level reference bank")
    p.add_argument("--bundle", required=True); p.add_argument("--output", required=True)
    p.add_argument("--prior-strength", type=float, default=1)
    p.add_argument("--equal-library-weight", action="store_true")
    p.add_argument('--folds', type=int, default=3)
    p.add_argument('--score-bins', type=int, default=64)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--target-manifest', help='optional: limit frozen patient-excluded views to these targets; default all reference patients')
    p.set_defaults(run=lambda a: train_reference_model(
        a.bundle, a.output, prior_strength=a.prior_strength,
        equal_library_weight=a.equal_library_weight, folds=a.folds, score_bins=a.score_bins, seed=a.seed, target_manifest=a.target_manifest))
    p=sub.add_parser('retune-length-reference',help='clone continuous exact-length reference with a new bandwidth; no BED reread')
    p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    p.add_argument('--length-bandwidth-bp',type=float)
    p.add_argument('--length-conditional-shrinkage',type=float)
    p.set_defaults(run=lambda a:retune_reference(a.model,a.output,a.length_bandwidth_bp,a.length_conditional_shrinkage))
    p=sub.add_parser('rebind-length-bundle',help='reuse exact-length target counts with a retuned unchanged reference bank')
    p.add_argument('--bundle',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    p.set_defaults(run=lambda a:rebind_bundle(a.bundle,a.model,a.output))
    p = sub.add_parser("audit-references",
        help="estimate maternal contamination in embryo reference libraries")
    p.add_argument("--bundle", required=True); p.add_argument("--output", required=True)
    p.add_argument('--model',help='required for joint reference audit: trained reference directory')
    p.add_argument("--draws", type=int, default=256)
    p.add_argument("--prior-strength", type=float, default=1)
    p.add_argument("--effective-n", type=float, default=10000)
    p.add_argument("--burn-in", type=int, default=100)
    p.add_argument("--thin", type=int, default=1)
    p.add_argument("--default-contamination-prior-mean", type=float, default=0.05)
    p.add_argument("--default-contamination-prior-strength", type=float, default=2.0)
    p.add_argument("--equal-library-weight", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    add_batch_arguments(p)
    p.set_defaults(run=run_audit)
    p = sub.add_parser("transform",
        help="encode new libraries with a frozen reference-model vocabulary")
    p.add_argument("--manifest", required=True); p.add_argument("--model", required=True)
    p.add_argument("--output", required=True); p.add_argument("--fasta")
    p.add_argument("--feature-wps-peaks",
                   help="relocated copy of the fitted WPS reference; SHA-256 must match")
    p.add_argument('--tree-backend',choices=['auto','native','python'],default='auto',help='joint scoring: verified compiled backend or portable Python baseline')
    p.add_argument('--batch-size',type=int,default=32768,help='joint feature/score prediction batch size')
    p.set_defaults(run=lambda a: transform_with_reference_model(
        a.manifest, a.model, a.output, fasta_path=a.fasta,
        feature_wps_peaks=a.feature_wps_peaks,tree_backend=a.tree_backend,batch_size=a.batch_size))
    p = sub.add_parser("fit")
    p.add_argument("--bundle", required=True); p.add_argument("--output", required=True)
    p.add_argument("--maternal-reference-strategy", "--matching", dest="matching",
                   choices=["auto","paired","batch","population","patient","all"], default="auto",
                   help="auto prefers paired maternal references, then batch population, then all population references")
    p.add_argument("--reference-draws", type=int, default=256); p.add_argument("--grid-points", type=int, default=2001)
    p.add_argument("--prior-a", type=float, default=1); p.add_argument("--prior-b", type=float, default=1)
    p.add_argument("--unknown-component", choices=["off", "auto", "reference", "residual"], default="auto",
                   help="auto prefers blank references, otherwise cross-fits residual profiles from other patients")
    p.add_argument("--prior-unknown", type=float, default=1,
                   help="Dirichlet concentration for the base unknown/background fraction")
    p.add_argument("--simplex-resolution", type=int, default=100,
                   help="triangular composition-grid resolution when the unknown component is enabled")
    p.add_argument("--residual-min-groups", type=int, default=3)
    p.add_argument("--residual-z", type=float, default=3.0,
                   help="sampling-noise standard deviations removed before learning positive residuals")
    p.add_argument("--residual-min-fraction", type=float, default=0.002)
    p.add_argument("--reference-decontamination", choices=["off", "estimate"], default="off",
                   help="estimate maternal contamination in embryo references before target inference")
    p.add_argument("--decontamination-effective-n", type=float, default=10000)
    p.add_argument("--decontamination-burn-in", type=int, default=100)
    p.add_argument("--decontamination-thin", type=int, default=1)
    p.add_argument("--default-contamination-prior-mean", type=float, default=0.05)
    p.add_argument("--default-contamination-prior-strength", type=float, default=2.0)
    p.add_argument("--prior-strength", type=float, default=1)
    p.add_argument("--likelihood", choices=["multinomial","dirichlet_multinomial"], default="multinomial")
    p.add_argument("--reference-coupling", choices=["cut","joint"], default="cut",
                   help="cut keeps external reference profiles fixed; joint lets targets update them")
    p.add_argument("--effective-n", type=float); p.add_argument("--dm-concentration", type=float, default=1000)
    p.add_argument("--equal-library-weight", action="store_true"); p.add_argument("--seed", type=int, default=42)
    add_batch_arguments(p)
    add_performance_arguments(p)
    p.set_defaults(run=lambda a: fit_bundle(a.bundle, a.output, matching=a.matching,
        reference_draws=a.reference_draws, grid_points=a.grid_points, prior_a=a.prior_a,
        prior_b=a.prior_b, prior_strength=a.prior_strength, likelihood=a.likelihood,
        effective_n=a.effective_n, dm_concentration=a.dm_concentration,
        equal_library_weight=a.equal_library_weight, seed=a.seed,
        reference_coupling=a.reference_coupling, unknown_component=a.unknown_component,
        prior_unknown=a.prior_unknown, simplex_resolution=a.simplex_resolution,
        residual_min_groups=a.residual_min_groups, residual_z=a.residual_z,
        residual_min_fraction=a.residual_min_fraction,
        reference_decontamination=a.reference_decontamination,
        decontamination_effective_n=a.decontamination_effective_n,
        decontamination_burn_in=a.decontamination_burn_in,
        decontamination_thin=a.decontamination_thin,
        default_contamination_prior_mean=a.default_contamination_prior_mean,
        default_contamination_prior_strength=a.default_contamination_prior_strength,
        batch_model=a.batch_model, batch_prior_strength=a.batch_prior_strength,
        batch_effective_n=a.batch_effective_n,
        batch_global_strength=a.batch_global_strength,
        workers=a.workers, engine=a.engine, grid_chunk_size=a.grid_chunk_size, resume=a.resume,
        shared_batch_sd=a.shared_batch_sd, source_batch_sd=a.source_batch_sd,
        batch_noise_floor=a.batch_noise_floor))
    p = sub.add_parser("infer",
        help="infer new target libraries against a frozen reference model")
    p.add_argument("--bundle", required=True); p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--maternal-reference-strategy", "--matching", dest="matching",
                   choices=["auto","paired","batch","population","patient","all"], default="auto")
    p.add_argument("--reference-draws", type=int, default=256)
    p.add_argument("--grid-points", type=int, default=2001)
    p.add_argument("--prior-a", type=float, default=1); p.add_argument("--prior-b", type=float, default=1)
    p.add_argument("--unknown-component", choices=["off", "auto", "reference", "residual"], default="off",
                   help="auto prefers blank references, otherwise cross-fits residual profiles from other patients")
    p.add_argument("--prior-unknown", type=float, default=1)
    p.add_argument("--simplex-resolution", type=int, default=100)
    p.add_argument("--residual-min-groups", type=int, default=3)
    p.add_argument("--residual-z", type=float, default=3.0)
    p.add_argument("--residual-min-fraction", type=float, default=0.002)
    p.add_argument("--reference-decontamination", choices=["off", "estimate"], default="off")
    p.add_argument("--decontamination-effective-n", type=float, default=10000)
    p.add_argument("--decontamination-burn-in", type=int, default=100)
    p.add_argument("--decontamination-thin", type=int, default=1)
    p.add_argument("--default-contamination-prior-mean", type=float, default=0.05)
    p.add_argument("--default-contamination-prior-strength", type=float, default=2.0)
    p.add_argument("--prior-strength", type=float,
                   help="override the value stored in the reference model")
    p.add_argument("--likelihood", choices=["multinomial","dirichlet_multinomial"], default="multinomial")
    p.add_argument("--reference-coupling", choices=["cut","joint"], default="cut")
    p.add_argument("--effective-n", type=float); p.add_argument("--dm-concentration", type=float, default=1000)
    weighting = p.add_mutually_exclusive_group()
    weighting.add_argument("--equal-library-weight", dest="equal_library_weight", action="store_true")
    weighting.add_argument("--pooled-fragment-weight", dest="equal_library_weight", action="store_false")
    p.set_defaults(equal_library_weight=None)
    p.add_argument("--seed", type=int, default=42)
    add_batch_arguments(p, default='shared')
    add_performance_arguments(p)
    p.add_argument('--task-workers',type=int,default=1,help='parallel complete joint-encoder tasks; workers remains inner grid threads')
    p.set_defaults(run=lambda a: infer_bundle(
        a.bundle, a.model, a.output, matching=a.matching,task_workers=a.task_workers,
        reference_draws=a.reference_draws, grid_points=a.grid_points,
        prior_a=a.prior_a, prior_b=a.prior_b, prior_strength=a.prior_strength,
        likelihood=a.likelihood, effective_n=a.effective_n,
        dm_concentration=a.dm_concentration,
        equal_library_weight=a.equal_library_weight, seed=a.seed,
        reference_coupling=a.reference_coupling, unknown_component=a.unknown_component,
        prior_unknown=a.prior_unknown, simplex_resolution=a.simplex_resolution,
        residual_min_groups=a.residual_min_groups, residual_z=a.residual_z,
        residual_min_fraction=a.residual_min_fraction,
        reference_decontamination=a.reference_decontamination,
        decontamination_effective_n=a.decontamination_effective_n,
        decontamination_burn_in=a.decontamination_burn_in,
        decontamination_thin=a.decontamination_thin,
        default_contamination_prior_mean=a.default_contamination_prior_mean,
        default_contamination_prior_strength=a.default_contamination_prior_strength,
        batch_model=a.batch_model, batch_prior_strength=a.batch_prior_strength,
        batch_effective_n=a.batch_effective_n,
        batch_global_strength=a.batch_global_strength,
        workers=a.workers, engine=a.engine, grid_chunk_size=a.grid_chunk_size, resume=a.resume,
        shared_batch_sd=a.shared_batch_sd, source_batch_sd=a.source_batch_sd,
        batch_noise_floor=a.batch_noise_floor))
    p = sub.add_parser("sensitivity")
    p.add_argument("--bundle", required=True); p.add_argument("--output", required=True)
    p.add_argument("--fractions", type=comma_floats, default=comma_floats("0,0.1,0.3,0.5,0.7,0.9"))
    p.add_argument("--maternal-reference-strategy", "--matching", dest="matching",
                   choices=["auto","paired","batch","population","patient","all"], default="auto")
    p.set_defaults(run=lambda a: maternal_only(a.bundle, a.output, a.fractions, a.matching))
    p = sub.add_parser("separate")
    p.add_argument("--bundle", required=True); p.add_argument("--model", required=True); p.add_argument("--output", required=True)
    p.add_argument('--workers',type=int,default=1,help='independent sample reconstruction processes; each owns reference indices')
    p.add_argument('--resume',action='store_true',help='skip complete samples only after input/resource/output integrity verification')
    p.add_argument("--fasta"); p.add_argument("--peaks")
    p.add_argument("--feature-wps-peaks",
                   help="relocated copy of the fitted WPS reference; SHA-256 must match")
    p.add_argument("--fotp-n", type=int, default=10)
    p.add_argument("--sotp-upstream", type=int, default=5); p.add_argument("--sotp-downstream", type=int, default=10)
    p.add_argument("--max-distance", type=int, default=1000)
    p.add_argument('--min-length', type=int, default=1)
    p.add_argument('--max-length', type=int, default=600, help='Exclusive upper bound; default retains lengths 1..599 bp')
    p.add_argument('--bins', help='Genomic windows BED for FSC/FSR; fallback rMDS bins')
    p.add_argument('--rmds-bins', help='Independent genomic windows BED for regional MDS')
    p.add_argument('--rmds-min-length', type=int, default=50)
    p.add_argument('--rmds-max-length', type=int, default=450, help='Inclusive rMDS-specific upper length bound')
    p.add_argument('--rmds-ends', choices=['both','strand'], default='both')
    p.add_argument('--gc-method', choices=['legacy_two_step','direct'], default='legacy_two_step')
    p.add_argument('--arms', help='Chromosome arms BED for FSD')
    p.add_argument('--blacklist'); p.add_argument('--gap'); p.add_argument('--vntr')
    p.add_argument('--region-set', action='append', default=[], help='Repeat NAME=BED for TE/region length and EM5; union overlap >=50%%')
    p.add_argument('--te-dir', help='TE family BED/BED.gz directory containing TE.info; reconstruct weighted TE length, EM5, MDS, short ratio and RSD')
    p.add_argument('--te-info', help='Override TE.info path')
    p.add_argument('--te-genome-length', type=int, default=2875254618, help='RSD genome length; original GRCh38 autosomal default')
    p.add_argument('--te-overlap-mode', choices=['pairs','unique'], default='pairs', help='pairs reproduces original bedtools intersect -f 0.5; unique counts each fragment once per family')
    p.add_argument('--nucleosome-map', action='append', default=[], help='Repeat NAME=BED for independent nucleosome maps (interval midpoint)')
    p.add_argument('--gc-column', type=int, default=4, help='1-based BED GC column for reconstruction only')
    p.add_argument('--gc-correction', choices=['off','loess'], default='off')
    p.add_argument('--merge-bins', type=int, default=5)
    p.add_argument('--dinuc-length', type=int, default=167)
    p.add_argument('--dinuc-extend', type=int, default=50)
    p.add_argument('--breakpoint-radius', type=int, default=15)
    p.set_defaults(run=lambda a: separate(a.bundle, a.model, a.output, a.fasta, a.peaks,
        a.feature_wps_peaks, a.fotp_n, a.sotp_upstream, a.sotp_downstream, a.max_distance,
        a.min_length,a.max_length,a.bins,a.arms,a.blacklist,a.gap,a.vntr,a.region_set,
        a.nucleosome_map,a.gc_column,a.gc_correction,a.merge_bins,a.dinuc_length,
        a.dinuc_extend,a.breakpoint_radius,rmds_bins=a.rmds_bins,
        rmds_min_length=a.rmds_min_length,rmds_max_length=a.rmds_max_length,
        rmds_ends=a.rmds_ends,gc_method=a.gc_method,te_dir=a.te_dir,
        te_info=a.te_info,te_genome_length=a.te_genome_length,te_overlap_mode=a.te_overlap_mode,
        workers=a.workers,resume=a.resume))
    p = sub.add_parser('reconstruct-te', help='Rebuild only TE features from existing posterior-weighted BEDs')
    p.add_argument('--input-separated', required=True, help='Existing separation root or single sample directory containing weighted_fragments.bed.gz')
    p.add_argument('--output', required=True)
    p.add_argument('--te-dir', required=True)
    p.add_argument('--fasta', required=True)
    p.add_argument('--te-info')
    p.add_argument('--min-length', type=int, default=1)
    p.add_argument('--max-length', type=int, default=600)
    p.add_argument('--te-genome-length', type=int, default=2875254618)
    p.add_argument('--te-overlap-mode', choices=['pairs','unique'], default='pairs')
    p.add_argument('--weight-columns', type=comma_ints, help='1-based maternal,embryo,unknown columns; default last three')
    p.add_argument('--include-non-autosomes', action='store_true')
    p.set_defaults(run=lambda a: reconstruct_te(a.input_separated,a.output,a.te_dir,a.fasta,
        a.te_info,a.min_length,a.max_length,a.te_genome_length,a.te_overlap_mode,
        a.weight_columns,a.include_non_autosomes))
    p = sub.add_parser("reconstruct", aliases=["reconstruct-regional"],
        help="rebuild FSC/FSR/FSD/rMDS directly from existing source-weighted BEDs; no refitting")
    inp=p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--input-separated", help="directory containing per-sample weighted_fragments.bed[.gz]")
    inp.add_argument("--bed", help="one existing weighted BED; use --sample to name its output")
    inp.add_argument("--manifest", help="TSV with sample and weighted_bed; relative paths resolve beside manifest")
    p.add_argument("--sample"); p.add_argument("--output",required=True)
    p.add_argument("--features",default="FSC,FSR,FSD,rMDS",help="comma-separated requested regional features")
    p.add_argument("--bins",help="sorted, nonoverlapping FSC/FSR windows BED")
    p.add_argument("--rmds-bins",help="separate sorted, nonoverlapping regional MDS windows BED")
    p.add_argument("--arms",help="chromosome-arm BED for FSD")
    p.add_argument("--fasta",help="reference FASTA and .fai, required for rMDS")
    p.add_argument("--blacklist"); p.add_argument("--gap"); p.add_argument("--vntr")
    p.add_argument("--min-length",type=int,default=1)
    p.add_argument("--max-length",type=int,default=600,help="exclusive; must not exceed600")
    p.add_argument("--gc-column",type=int,default=4,help="one-based original BED GC column")
    p.add_argument("--gc-correction",choices=["off","loess"],default="off")
    p.add_argument("--gc-method",choices=["legacy_two_step","direct"],default="legacy_two_step")
    p.add_argument("--merge-bins",type=int,default=5,help="adjacent FSC/FSR bins to sum within chromosome")
    p.add_argument("--rmds-min-length",type=int,default=50)
    p.add_argument("--rmds-max-length",type=int,default=450,help="inclusive rMDS bound, intersected with global length filter")
    p.add_argument("--rmds-ends",choices=["both","strand"],default="both",help="both matches the current original rMDS script; strand reproduces old reconstruction")
    p.add_argument("--weight-columns",type=comma_ints,help="one-based maternal,embryo,unknown columns; default last three")
    p.add_argument("--export-sources",default="observed,embryo",help="convenience tables; combined tables always include all four sources")
    p.add_argument("--include-non-autosomes",action="store_true")
    p.add_argument("--workers",type=int,default=1)
    p.set_defaults(run=lambda a: reconstruct_regional(a.output,
        input_separated=a.input_separated,bed=a.bed,manifest=a.manifest,sample=a.sample,
        features=a.features,bins=a.bins,rmds_bins=a.rmds_bins,arms=a.arms,fasta=a.fasta,
        blacklist=a.blacklist,gap=a.gap,vntr=a.vntr,min_length=a.min_length,max_length=a.max_length,
        gc_column=a.gc_column,gc_correction=a.gc_correction,gc_method=a.gc_method,merge_bins=a.merge_bins,
        rmds_min_length=a.rmds_min_length,rmds_max_length=a.rmds_max_length,rmds_ends=a.rmds_ends,
        weight_columns=a.weight_columns,export_sources=a.export_sources,
        include_non_autosomes=a.include_non_autosomes,workers=a.workers))
    p = sub.add_parser("validate")
    p.add_argument("--bundle", required=True); p.add_argument("--output", required=True)
    p.add_argument("--depths", type=comma_ints, default=comma_ints("10000,50000,100000,300000"))
    p.add_argument("--fractions", type=comma_floats, default=comma_floats("0.05,0.3,0.5,0.8,0.95"))
    p.add_argument("--replicates", type=int, default=20); p.add_argument("--reference-draws", type=int, default=128)
    p.add_argument("--grid-points", type=int, default=2001); p.add_argument("--seed", type=int, default=42)
    p.set_defaults(run=lambda a: reference_recovery(a.bundle, a.output, a.depths, a.fractions,
        a.replicates, a.reference_draws, a.grid_points, a.seed))
    p = sub.add_parser("validate-lopo")
    p.add_argument("--bundle", required=True); p.add_argument("--output", required=True)
    p.add_argument("--depth", type=int, default=100000)
    p.add_argument("--fractions", type=comma_floats, default=comma_floats("0.1,0.3,0.5,0.7,0.9"))
    p.add_argument("--replicates", type=int, default=10); p.add_argument("--reference-draws", type=int, default=128)
    p.add_argument("--grid-points", type=int, default=1001); p.add_argument("--seed", type=int, default=42)
    p.set_defaults(run=lambda a: leave_one_patient_out(a.bundle, a.output, a.depth, a.fractions,
        a.replicates, a.reference_draws, a.grid_points, a.seed))
    p = sub.add_parser("report")
    p.add_argument("--model", required=True); p.add_argument("--output", required=True)
    p.set_defaults(run=lambda a: make_report(a.model, a.output))
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try: args.run(args)
    except (ValueError, FileNotFoundError, KeyError) as error: raise SystemExit(str(error)) from error


if __name__ == "__main__": main()
