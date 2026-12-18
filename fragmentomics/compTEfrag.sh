## split reads in each TE and calculate fragmentomics, use aligned BED file as input
## need to update the path to genome fasta file
INPUTDIR=/mainsd2/lincy/cfDNA/embryo/BED/bed
OUTDIR=/mainsd2/lincy/cfDNA/embryo/BED/TE/output
shdir=/mainsd2/lincy/cfDNA/embryo/BED/TE/sh_scripts
genomefasta=/mainsd2/lincy/ref_genome/hg38.fa
TEDIR=/mainsd2/lincy/cfDNA/Tools/cfDNA-epiTE/TE
FRAG=/mainsd2/lincy/cfDNA/embryo/BED/scripts


cd $INPUTDIR
for bedfile in *.gc.bed; do
    sample=${bedfile%.gc.bed}
    cat > $shdir/${sample}.sh <<EOF

mkdir -p $OUTDIR/$sample
Bed_dir=$OUTDIR/$sample/bed
Len_dir=$OUTDIR/$sample/Length
EM5_dir=$OUTDIR/$sample/EM5
mkdir -p \$EM5_dir \$Len_dir \$Bed_dir

TE=("DNA" "LTR" "LINE-other" "LINE.L1" "SINE.Alu" "SINE.MIR")
for te in "\${TE[@]}"; do
	bedtools intersect -f 0.5 -a ${INPUTDIR}/$bedfile -b ${TEDIR}/\$te.bed.gz > \${Bed_dir}/$sample.\$te.bed
done

for te in "\${TE[@]}"; do
	python $FRAG/compLength.py --bed \${Bed_dir}/$sample.\$te.bed --prefix \${Len_dir}/$sample.\$te
	python $FRAG/compEM5.py --bed \${Bed_dir}/$sample.\$te.bed --reference ${genomefasta} --prefix \${EM5_dir}/$sample.\$te
done

echo "$sample finished"
EOF
    chmod +x $shdir/${sample}.sh
done