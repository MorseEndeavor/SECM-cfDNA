#!/usr/bin/env python3
"""
compute_dinucleotide_frequency.py - 基于 BED 文件计算单核小体片段二核苷酸频率谱（文献标准版）

原理：
1. 仅保留长度为 167 bp 的片段（可调整）
2. 以片段起点（start）和终点（end）为锚点，向两侧各扩展 extend bp（默认 50）
   → 提取区间为 [start - extend, end + extend]，总长度为 frag_len + 2*extend
3. 提取序列，按 1 bp 步长获取二核苷酸（位置 1 到 total_len-1）
4. 计算每个位置 16 种二核苷酸的观察计数，并除以基因组全局期望频率得到 O/E 值
5. 输出位置对应的计数矩阵和 O/E 频率矩阵

用法：
    python compute_dinucleotide_frequency.py -b sample.bed -ref hg38.fa -o output_prefix
    # 可选 --min_len 167 --max_len 167 --extend 50 --autosomes_only

输出：
    output_prefix_dinuc_counts.txt   # 计数矩阵（位置×二核苷酸）
    output_prefix_dinuc_oe.txt       # O/E 频率矩阵
"""

import gzip
import argparse
import numpy as np
import pandas as pd
import pysam
from collections import defaultdict, Counter

# 所有 16 种二核苷酸
DINUCLEOTIDES = [f"{a}{b}" for a in "ACGT" for b in "ACGT"]
DINUC_INDEX = {d: i for i, d in enumerate(DINUCLEOTIDES)}

def reverse_complement(seq):
    comp = {'A':'T','C':'G','G':'C','T':'A','N':'N'}
    return ''.join(comp.get(c, 'N') for c in seq[::-1])

def read_bed(bed_file):
    """读取 BED 文件（6列），返回 DataFrame"""
    cols = ['chrom', 'start', 'end', 'gc', 'score', 'strand']
    if bed_file.endswith('.gz'):
        df = pd.read_csv(bed_file, sep='\t', header=None, names=cols,
                         comment='#', compression='gzip')
    else:
        df = pd.read_csv(bed_file, sep='\t', header=None, names=cols, comment='#')
    return df

def calculate_genomic_dinuc_freq(reference, chromosomes=None):
    """
    计算参考基因组全局二核苷酸期望频率（忽略 N）
    若 chromosomes 为 None，则使用所有染色体
    """
    ref = pysam.Fastafile(reference)
    total_counts = Counter()
    # 如果未指定染色体，则获取所有参考序列名称
    if chromosomes is None:
        chromosomes = ref.references
    for chrom in chromosomes:
        seq = ref.fetch(chrom).upper()
        for i in range(len(seq)-1):
            d = seq[i:i+2]
            if 'N' not in d and d in DINUC_INDEX:
                total_counts[d] += 1
    ref.close()
    total = sum(total_counts.values())
    if total == 0:
        raise ValueError("No valid dinucleotides found in reference genome.")
    # 返回每个二核苷酸的期望频率（概率）
    expected_freq = {d: total_counts[d] / total for d in DINUCLEOTIDES}
    return expected_freq

def main():
    parser = argparse.ArgumentParser(description="计算单核小体片段二核苷酸频率（文献标准）")
    parser.add_argument('-b', '--bed', required=True, help='输入 BED 文件（6列）')
    parser.add_argument('-ref', '--reference', required=True, help='参考基因组 FASTA')
    parser.add_argument('-o', '--prefix', required=True, help='输出文件前缀')
    parser.add_argument('--min_len', type=int, default=167, help='片段最小长度（默认 167）')
    parser.add_argument('--max_len', type=int, default=167, help='片段最大长度（默认 167）')
    parser.add_argument('--extend', type=int, default=50, help='片段两侧扩展碱基数（默认 50）')
    parser.add_argument('--autosomes_only', action='store_true', help='仅处理常染色体 chr1-22')
    parser.add_argument('--skip_genomic_freq', action='store_true', help='跳过计算基因组期望频率，使用均匀分布（0.0625）')
    args = parser.parse_args()

    # 1. 读取 BED
    df = read_bed(args.bed)
    print(f"Total fragments in BED: {len(df)}")

    # 2. 长度过滤
    df = df[(df['end'] - df['start']) >= args.min_len]
    df = df[(df['end'] - df['start']) <= args.max_len]
    print(f"After length filter ({args.min_len}-{args.max_len}): {len(df)}")

    # 3. 常染色体过滤
    if args.autosomes_only:
        autosomes = {f"chr{i}" for i in range(1, 23)}
        df = df[df['chrom'].isin(autosomes)]
        print(f"After autosome filter: {len(df)}")

    if df.empty:
        print("No fragments to process.")
        return

    # 强制只保留精确长度的片段（文献通常要求统一长度）
    if len(set(df['end'] - df['start'])) > 1:
        print(f"Warning: Fragment lengths vary. Restricting to exactly {args.min_len} bp.")
        df = df[(df['end'] - df['start']) == args.min_len]
        print(f"After exact length filter: {len(df)}")
        if df.empty:
            print("No fragments of exact required length.")
            return

    frag_len = args.min_len
    total_len = frag_len + 2 * args.extend
    num_positions = total_len - 1  # 二核苷酸位置数

    # 4. 计算基因组全局二核苷酸期望频率（如果未跳过）
    if args.skip_genomic_freq:
        expected_freq = {d: 1.0/16 for d in DINUCLEOTIDES}  # 均匀分布
        print("Using uniform expected frequency (1/16).")
    else:
        # 确定用于计算期望频率的染色体列表
        if args.autosomes_only:
            chroms_for_freq = [f"chr{i}" for i in range(1, 23)]
        else:
            chroms_for_freq = None  # 全部
        print("Calculating genome-wide dinucleotide expected frequencies...")
        expected_freq = calculate_genomic_dinuc_freq(args.reference, chroms_for_freq)
        print("Genomic expected frequencies:", expected_freq)

    # 5. 打开参考基因组
    ref = pysam.Fastafile(args.reference)

    # 初始化计数矩阵：16 种二核苷酸 × num_positions
    count_matrix = np.zeros((len(DINUCLEOTIDES), num_positions), dtype=np.int64)

    processed = 0
    for idx, row in df.iterrows():
        chrom = row['chrom']
        start = int(row['start'])
        end = int(row['end'])
        strand = row['strand']

        # 计算扩展区间：以起点和终点为锚点
        ext_start = start - args.extend
        ext_end = end + args.extend

        # 边界检查：如果超出染色体范围，则丢弃该片段（确保所有片段长度一致）
        chrom_len = ref.get_reference_length(chrom)
        if ext_start < 0 or ext_end > chrom_len:
            continue  # 丢弃跨越边界的片段

        # 提取序列
        seq = ref.fetch(chrom, ext_start, ext_end).upper()
        if strand == '-':
            seq = reverse_complement(seq)

        # 验证长度
        if len(seq) != total_len:
            continue  # 异常情况，丢弃

        # 遍历位置（1 到 total_len-1）
        for pos in range(1, total_len):
            d = seq[pos-1:pos+1]
            if 'N' not in d and d in DINUC_INDEX:
                d_idx = DINUC_INDEX[d]
                count_matrix[d_idx, pos-1] += 1  # 列索引对应位置 pos

        processed += 1
        if processed % 100000 == 0:
            print(f"Processed {processed} fragments")

    ref.close()
    print(f"Total processed: {processed} fragments")

    if processed == 0:
        print("No valid fragments processed.")
        return

    # 6. 计算 O/E 频率
    # 观察频率：每列（位置）的 16 种二核苷酸计数除以该位置的总计数
    col_sums = count_matrix.sum(axis=0, dtype=np.float64)
    col_sums[col_sums == 0] = 1.0  # 避免除以零
    obs_freq = count_matrix / col_sums  # 形状 (16, num_positions)

    # O/E：观察频率 / 全局期望频率
    # 将 expected_freq 转为数组（顺序与 DINUCLEOTIDES 一致）
    exp_array = np.array([expected_freq[d] for d in DINUCLEOTIDES]).reshape(-1, 1)
    oe_matrix = obs_freq / exp_array  # 广播

    # 7. 输出
    # 计数矩阵（转置：行=位置，列=二核苷酸）
    df_counts = pd.DataFrame(count_matrix.T, columns=DINUCLEOTIDES)
    df_counts.index = range(1, num_positions+1)

    # O/E矩阵
    df_oe = pd.DataFrame(oe_matrix.T, columns=DINUCLEOTIDES)
    df_oe.index = range(1, num_positions+1)

    counts_file = f"{args.prefix}_dinuc_counts.txt"
    oe_file = f"{args.prefix}_dinuc_oe.txt"
    df_counts.to_csv(counts_file, sep='\t')
    df_oe.to_csv(oe_file, sep='\t')
    print(f"Counts saved to {counts_file}")
    print(f"O/E frequencies saved to {oe_file}")

if __name__ == '__main__':
    main()