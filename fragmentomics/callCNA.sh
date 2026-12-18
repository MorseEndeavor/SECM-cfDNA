readCounter --window 1000000 --quality 20 \
 --chromosome "chr1,chr2,chr3,chr4,chr5,chr6,chr7,chr8,chr9,chr10,chr11,chr12,chr13,chr14,chr15,chr16,chr17,chr18,chr19,chr20,chr21,chr22,chrX,chrY" \
 /mainsd2/lincy/cfDNA/clean/BAM_markdup/SLD6-3.bam > /mainsd2/lincy/cfDNA/clean/CNA/wig/SLD6-3.wig


Rscript /mainsd2/lincy/cfDNA/scripts/ichorCNA/scripts/runIchorCNA.R --id  GYLCC-1 \
  --WIG /mainsd2/lincy/cfDNA/embryo/CNA/wig/GYLCC-1.wig --ploidy "c(2,3)" --normal "c(0.8, 0.9, 0.95, 0.99, 0.999)" --maxCN 4 \
  --gcWig /mainsd2/lincy/cfDNA/Tools/ichorCNA/inst/extdata/gc_hg38_1000kb.wig \
  --mapWig /mainsd2/lincy/cfDNA/Tools/ichorCNA/inst/extdata/map_hg38_1000kb.wig \
  --centromere /mainsd2/lincy/cfDNA/Tools/ichorCNA/inst/extdata/GRCh38.GCA_000001405.2_centromere_acen.txt \
  --normalPanel /mainsd2/lincy/cfDNA/Tools/ichorCNA/inst/extdata/HD_ULP_PoN_hg38_1Mb_median_normAutosome_median_chr.rds --genomeBuild hg38\
  --includeHOMD False --chrs "c(1:22)" --chrTrain "c(1:22)" \
  --estimateNormal True --estimatePloidy True --estimateScPrevalence True \
  --scStates "c(1,3)" --txnE 0.9999 --txnStrength 10000 --outDir /mainsd2/lincy/cfDNA/embryo/CNA/output2 --plotFileType pdf --libdir /mainsd2/lincy/cfDNA/scripts/ichorCNA



Rscript /mainsd2/lincy/cfDNA/Tools/ichorCNA/scripts/runIchorCNA.R --id  GB-M \
  --WIG /mainsd2/lincy/cfDNA/organoid/CNA/wig/GB-M.wig --ploidy "c(2,3)" --normal "c(0.8, 0.9, 0.95, 0.99)" --maxCN 5 \
  --gcWig /mainsd2/lincy/cfDNA/Tools/ichorCNA/inst/extdata/gc_hg38_1000kb.wig \
  --mapWig /mainsd2/lincy/cfDNA/Tools/ichorCNA/inst/extdata/map_hg38_1000kb.wig \
  --centromere /mainsd2/lincy/cfDNA/Tools/ichorCNA/inst/extdata/GRCh38.GCA_000001405.2_centromere_acen.txt \
  --normalPanel /mainsd2/lincy/cfDNA/Tools/ichorCNA/inst/extdata/HD_ULP_PoN_hg38_1Mb_median_normAutosome_median_chr.rds \
  --includeHOMD False --chrs "c(1:22)" --chrTrain "c(1:22)" --genomeStyle UCSC \
  --estimateNormal True --estimatePloidy True --estimateScPrevalence True \
  --scStates "c(1,3)" --txnE 0.9999 --txnStrength 10000 --outDir /mainsd2/lincy/cfDNA/organoid/CNA/output --plotFileType pdf --libdir /mainsd2/lincy/cfDNA/Tools/ichorCNA


Rscript /mainsd2/lincy/cfDNA/scripts/ichorCNA/scripts/createPanelOfNormals.R \
  --filelist /mainsd2/lincy/cfDNA/plasmaNSCLC/CNA/healthy_pon.txt \
  --gcWig /mainsd2/lincy/cfDNA/scripts/ichorCNA/inst/extdata/gc_hg38_1000kb.wig \
  --mapWig /mainsd2/lincy/cfDNA/scripts/ichorCNA/inst/extdata/map_hg38_1000kb.wig \
  --centromere /mainsd2/lincy/cfDNA/scripts/ichorCNA/inst/extdata/GRCh38.GCA_000001405.2_centromere_acen.txt \
  --outfile /mainsd2/lincy/cfDNA/plasmaNSCLC/CNA/pon --chrs "c(1:22)" --chrNormalize "c(1:22)" \
  --method median

centromere <- read.delim("/mainsd2/lincy/cfDNA/Scripts/ichorCNA/inst/extdata/GRCh38.GCA_000001405.2_centromere_acen.txt", header=TRUE, stringsAsFactors=FALSE, sep="\t")
centromere_gr <- GRanges(seqnames=centromere$Chr, ranges=IRanges(start=centromere$Start, end=centromere$End))
seqlevelsStyle(centromere_gr) <- "UCSC"