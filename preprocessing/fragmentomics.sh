 #!/bin/bash
INPUTDIR=/mainsd2/lincy/cfDNA/embryo/BAM_markdup
basedir=/mainsd2/lincy/cfDNA/embryo/BED
ref=/mainsd2/lincy/ref_genome/hg38.fa
frags=/mainsd2/lincy/cfDNA/embryo/BED/scripts
beddir=$basedir/bed
EM5_dir=$basedir/EM5
PREM_dir=$basedir/PREM
Len_dir=$basedir/Length
shdir=$basedir/sh_scripts

mkdir -p $shdir $beddir $EM5_dir $PREM_dir $Len_dir

cd $INPUTDIR


for bamfile in *.bam; do
    sample=${bamfile%.bam}
    cat > $shdir/${sample}.sh <<EOF
#!/bin/bash
set -euo pipefail

# 按read name排序，导出为BED
samtools sort -n -@ 4 ${INPUTDIR}/$bamfile -o $beddir/${sample}.qsorted.bam

## 排除次比对（0x100）、补充比对（0x800）、重复（0x400）、QC失败（0x200）、未映射（0x4）及伴侣未映射（0x8），比对质量 ≥ 20，坐标计算逻辑，导出为BED
samtools view -h  -F 3852 -q 20 $beddir/${sample}.qsorted.bam | bamToBed -bedpe -mate1 -i stdin | awk -F'\t' -v OFS="\t" '{if (\$1!=\$4) next; if (\$9=="+") {s=\$2;e=\$6} else {s=\$5;e=\$3} if (e>s && e-s<=1000) print \$1,s,e,\$7,\$8,\$9' | sort -k1,1V -k2,2n >  $beddir/${sample}.bed

## 计算每个片段的GC含量，用于后续片段谱分析的校正
bedtools nuc -fi ${ref} -bed $beddir/${sample}.bed | awk -v OFS="\t" 'NR>1 { print \$1, \$2, \$3, \$8, \$5, \$6 }' > $beddir/${sample}.gc.bed


# 2. 提取5'末端motif
python ${frags}/EM5.py --input $beddir/${sample}.gc.bed --reference ${ref} --prefix $EM5_dir/${sample}

# 3. 统计Top 20 EM5
tail -n +1 $EM5_dir/${sample}.EM5_stats.txt | sort -k7 -rn | head -20 | awk '{print \$1 "\t" \$7}' > $EM5_dir/${sample}.top20_EM5.txt

# 2. 提取5'末端前motif
python ${frags}/PREM.py --input $beddir/${sample}.gc.bed --reference ${ref} --prefix $PREM_dir/${sample}

# 3. 统计Top 20 PREM
tail -n +1 $PREM_dir/${sample}.PREM_stats.txt | sort -k7 -rn | head -20 | awk '{print \$1 "\t" \$7}' > $PREM_dir/${sample}.top20_PREM.txt

# 4. 提取片段长度
python ${frags}/FragLenth.py --input $beddir/${sample}.gc.bed --reference ${ref} --prefix $Len_dir/${sample}



# 4. 清理中间文件（可选）
rm -f $beddir/${sample}.qsorted.bam

echo "$sample finished"
EOF
    chmod +x $shdir/${sample}.sh
done