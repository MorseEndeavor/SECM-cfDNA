#############################
#Congying Lin
#2025-08-22
#cfDNA WGS data preprocessing pipeline
#############################

ID = {"BB5616-1","BB5662","BB5673","BB5694","BB5695","BB5744","BB5747","BB5762","BB5866-1","HV6023-2","HV6024-1","HV6028-8","HV6033-1","HV6097-3","HV6098-6","HV6237-3","LA0057-7","LA0612-2","LA0640-1","LA0642-2","LA0643-4","LA0645-2","LA0706-3","LA0778-5","LA1058","LA1347","LA1458","LA1516","LA1519","LA2059","LA2380-1-D5","LA2697-1","LA3009-2","LA3095-1-D5","LA3651-1-D5","LA3710-2","LA3941-1-D5","SLL"}
REF_INDEX = "/mainsd2/lincy/ref_genome/bt2_hg38/hg38"

UniVec = "/mainsd2/lincy/ref_genome/contaminant.fa"

rule all:
	input:
		expand("/mainsd2/lincy/cfDNA/embryo/clean_fastq/{id}_R1.fq.gz", id=ID),
		expand("/mainsd2/lincy/cfDNA/embryo/clean_fastq/{id}_R2.fq.gz", id=ID),
		expand("/mainsd2/lincy/cfDNA/embryo/clean_fastq/{id}.contaminants_removal_stats.txt", id=ID),
		expand("/mainsd2/lincy/cfDNA/embryo/fastq_trimmed/{id}_R1.fq.gz", id=ID),
		expand("/mainsd2/lincy/cfDNA/embryo/fastq_trimmed/{id}_R2.fq.gz", id=ID),
		expand("/mainsd2/lincy/cfDNA/embryo/realign/BAM/{id}.bam", id=ID),
		expand("/mainsd2/lincy/cfDNA/embryo/realign/BAM/{id}.bam.bai", id=ID),
		expand("/mainsd2/lincy/cfDNA/embryo/realign/BAM_markdup/{id}.bam", id=ID)

   
rule fastp:
	input:
		"/mainsd2/lincy/cfDNA/rawdata/20260608/Rawdata/{ID}/{ID}_R1.fq.gz",
		"/mainsd2/lincy/cfDNA/rawdata/20260608/Rawdata/{ID}/{ID}_R2.fq.gz"
	output:
		"/mainsd2/lincy/cfDNA/embryo/fastq_trimmed/{ID}_R1.fq.gz",
		"/mainsd2/lincy/cfDNA/embryo/fastq_trimmed/{ID}_R2.fq.gz",
		"/mainsd2/lincy/cfDNA/embryo/fastq_trimmed/{ID}.fastp.html"
	shell:
		"fastp -w 4 --detect_adapter_for_pe --trim_poly_x --trim_poly_g -q 20 \
    --length_required 20 --low_complexity_filter --html {output[2]}  \
		-i {input[0]}  -I {input[1]} \
		-o {output[0]} -O {output[1]}"

rule bbduk:
	input:
		"/mainsd2/lincy/cfDNA/embryo/fastq_trimmed/{ID}_R1.fq.gz",
		"/mainsd2/lincy/cfDNA/embryo/fastq_trimmed/{ID}_R2.fq.gz"
	output:
		"/mainsd2/lincy/cfDNA/embryo/clean_fastq/{ID}_R1.fq.gz",
		"/mainsd2/lincy/cfDNA/embryo/clean_fastq/{ID}_R2.fq.gz",
		"/mainsd2/lincy/cfDNA/embryo/clean_fastq/{ID}.contaminants_removal_stats.txt"
	shell:
		"bbduk.sh in1={input[0]} in2={input[1]} out1={output[0]} out2={output[1]} ref={UniVec} stats={output[2]}"

rule bt2_alignment:
	input:
		"/mainsd2/lincy/cfDNA/embryo/clean_fastq/{ID}_R1.fq.gz",
		"/mainsd2/lincy/cfDNA/embryo/clean_fastq/{ID}_R2.fq.gz"
	output:
		temp("/mainsd2/lincy/cfDNA/embryo/SAM/{ID}.sam")
	log:
		"/mainsd2/lincy/cfDNA/embryo/SAM/{ID}.sam.log"
	shell:
		"bowtie2 -x {REF_INDEX} -X 2000 -p 4 -1 {input[0]} -2 {input[1]} -S {output} > {log} 2>&1"

rule bam_sort:
	input:
		"/mainsd2/lincy/cfDNA/embryo/SAM/{ID}.sam"
	output:
		"/mainsd2/lincy/cfDNA/embryo/realign/BAM/{ID}.bam",
		"/mainsd2/lincy/cfDNA/embryo/realign/BAM/{ID}.bam.bai"
	shell:
		"samtools sort -O BAM -o {output[0]} -T {output[0]}.temp -@ 4 -m 2G {input} && \
		 samtools index {output[0]} {output[1]}"

rule markdup:
	input:
		"/mainsd2/lincy/cfDNA/embryo/realign/BAM/{ID}.bam"
	output:
		"/mainsd2/lincy/cfDNA/embryo/realign/BAM_markdup/{ID}.bam"
	log:
		"/mainsd2/lincy/cfDNA/embryo/realign/BAM_markdup/{ID}.log"
	shell:
		"sambamba markdup --sort-buffer-size=8192 --overflow-list-size=1000000 --hash-table-size=1000000 -t 4 {input} {output} > {log} 2>&1"
