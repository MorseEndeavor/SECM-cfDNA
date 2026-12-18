import pandas as pd
import pysam
import sys
import numpy as np
from itertools import product
import gzip
from collections import Counter
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter


def DNA_reverse(sequence):
    return sequence[::-1]


def DNA_complement(sequence):
    trantab = str.maketrans('ACGTacgtNn', 'TGCAtgcaNn')
    string = sequence.translate(trantab)
    return string


def extract_5prime_motif(chrseq, start, end, strand, motif_length=4):
    
    if strand == '+':
        if start + motif_length > len(chrseq):
            return 'NNNN'
        else:
            return chrseq[start:start + motif_length]
    elif strand == '-':
        if end - motif_length < 0:
            return 'NNNN'
        else:
            return DNA_complement(DNA_reverse(chrseq[end - motif_length:end]))
    else:
        print('Strand error!')
        return 'NNNN'


def is_valid_motif(motif):
    
    return all(base in 'ACGT' for base in motif)


def main(args):
    input_file = args.bed
    reference_file = args.reference
    prefix = args.prefix

    # 仅分析 600bp 及以下长度的片段
    MAX_FRAGMENT_LENGTH = 600

    ref_genome = pysam.Fastafile(reference_file)

    counter_start = Counter()
    counter_end = Counter()
    total_records = 0

    # ---------- 新增变量 ----------
    current_chrom = None          # 当前处理的染色体名
    chrseq = None
    chrom_valid = False           # 当前染色体是否在参考基因组中存在
    # -----------------------------

    if ".gz" in input_file:
        fr = gzip.open(input_file, 'rt')
    else:
        fr = open(input_file, 'r')

    while True:
        line = fr.readline()
        if not line:
            break
        parts = line.rstrip().lstrip().split()
        # 跳过空行或字段不足的行（至少需要 chromosome, start, end）
        if len(parts) < 3:
            continue

        chr_current_molecule = parts[0]

        # 如果遇到新的染色体，尝试加载序列
        if current_chrom is None or chr_current_molecule != current_chrom:
            print(f"Loading chromosome {chr_current_molecule}")
            try:
                chrseq = ref_genome.fetch(chr_current_molecule).upper()
                chrom_valid = True
                current_chrom = chr_current_molecule
            except KeyError:
                # 捕获不存在的染色体，打印警告并标记为无效
                print(f"Warning: chromosome '{chr_current_molecule}' not found in reference. Skipping all reads from this chromosome.")
                chrseq = None
                chrom_valid = False
                current_chrom = chr_current_molecule
                # 注意：此处不跳出循环，后续遇到同染色体的行会被跳过

        # 如果当前染色体无效，直接跳过该记录
        if not chrom_valid:
            continue

        # 确保有足够的列，尤其需要 strand（第6列，索引5）
        if len(parts) < 6:
            print(f"Skipping line with insufficient columns: {line.strip()}")
            continue

        start = int(parts[1])
        end = int(parts[2])
        strand = parts[5]
        if strand not in ('+', '-'):
            print(f"skipping invalid strand: {strand}")
            continue

        # 新增：仅分析 600bp 及以下长度的片段
        fragment_length = end - start
        if fragment_length > MAX_FRAGMENT_LENGTH:
            continue

        motif_start = extract_5prime_motif(chrseq, start, end, '+')
        motif_end = extract_5prime_motif(chrseq, start, end, '-')

        if is_valid_motif(motif_start):
            counter_start[motif_start] += 1
        if is_valid_motif(motif_end):
            counter_end[motif_end] += 1
        total_records += 1

        if total_records % 1000000 == 0:
            print(f"Processed {total_records} records")

    fr.close()

    print(f"Total records processed: {total_records}")

    all_motifs = [''.join(m) for m in product('ACGT', repeat=4)]

    with open(prefix + '.EM5_stats.txt', 'w') as stat_f:
        stat_f.write("motif\tcount_start\tfreq_start\tcount_end\tfreq_end\ttotal_count\ttotal_freq\n")
        for motif in all_motifs:
            cnt_start = counter_start.get(motif, 0)
            cnt_end = counter_end.get(motif, 0)
            freq_start = cnt_start / total_records if total_records > 0 else 0.0
            freq_end = cnt_end / total_records if total_records > 0 else 0.0
            EM5_sum = cnt_start + cnt_end
            EM5_freq = EM5_sum / (total_records * 2) if total_records > 0 else 0.0
            stat_f.write(f"{motif}\t{cnt_start}\t{freq_start:.8f}\t{cnt_end}\t{freq_end:.8f}\t{EM5_sum}\t{EM5_freq:.8f}\n")

    print(f"Statistics saved to {prefix}.EM5_stats.txt")
    print('Finish')


def argparser():
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument('--bed', default=None, type=str, help='BED file')
    parser.add_argument('--reference', default=None, type=str, help='Reference genome in FASTA format')
    parser.add_argument('--prefix', default=None, type=str, help='Output statistics file prefix')
    return parser.parse_args()


if __name__ == '__main__':
    args = argparser()
    main(args)
