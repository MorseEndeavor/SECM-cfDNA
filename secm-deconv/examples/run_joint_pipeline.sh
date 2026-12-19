#!/usr/bin/env bash
set -euo pipefail
# Set these to actual files. This script intentionally uses fresh output paths.
FASTA=/mainsd2/lincy/ref_genome/hg38.fa
WPS=/mainsd2/lincy/cfDNA/embryo/BED/CC_WPS/cumulus.wps_peaks.hg38.bed

secm-deconv extract --manifest reference_manifest.tsv --output models/reference_features_joint \
  --feature-profile joint --fasta "$FASTA" --gc-column 4 --wps-peaks "$WPS" \
  --wps-center-column 7 --wps-edge-low 63 --wps-edge-high 103 --max-fragments 10000
secm-deconv train-reference --bundle models/reference_features_joint --output models/reference_joint \
  --folds 3 --score-bins 64 --prior-strength 1
secm-deconv transform --manifest mixed_manifest.tsv --model models/reference_joint --output results/features_joint
secm-deconv infer --bundle results/features_joint --model models/reference_joint --output results/inference_joint \
  --maternal-reference-strategy population --reference-coupling cut \
  --reference-draws 512 --grid-points 5001 --likelihood dirichlet_multinomial --dm-concentration 1000 \
  --effective-n 100000 --reference-decontamination off --batch-model shared \
  --shared-batch-sd 0.15 --source-batch-sd 0 --unknown-component off --task-workers 2 --workers 1 --resume
# Add --bins/--arms/--rmds-bins/--te-dir/etc. as in README for regional reconstruction.
secm-deconv separate --bundle results/features_joint --model results/inference_joint \
  --output results/separated_joint --fasta "$FASTA" --min-length 1 --max-length 600 --workers 2 --resume

