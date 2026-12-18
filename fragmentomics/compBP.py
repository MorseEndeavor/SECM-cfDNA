#!/usr/bin/env python3
"""
compute_breakpoint_frequency.py - 基于 BED 文件计算片段端点（断点）上下游碱基频率

参考原始 R 脚本 (breakpoint_format_bedpe.R + breakpoint_get_contexts.R)：
1. 读取 BED 片段，过滤长度 ≤ 600 bp（默认）
2. 对每个片段，取左端点（start）和右端点（end）周围 ±15 bp 的 31 bp 序列
3. 根据链方向取反向互补，得到 5'→3' 序列
4. 将所有左端和右端序列按位置（-15 到 +15）堆叠，统计 A/T/G/C 的计数、频率、与背景比值

输出：
    - <prefix>_breakpoint_count.txt    : 计数矩阵（碱基×位置）
    - <prefix>_breakpoint_frequency.txt: 频率矩阵
    - <prefix>_breakpoint_ratio.txt    : 频率与基因组背景的比值

用法：
    python compute_breakpoint_frequency.py -b sample.bed -ref hg38.fa -o sample
    # 可选 --max_len 600 --autosomes_only
"""

import gzip
import argparse
import numpy as np
import pandas as pd
import pysam
from collections import Counter

# 背景频率（hg38 基因组，来自原始脚本）
BACKGROUND = {'A': 0.2951856, 'C': 0.2039184, 'G': 0.2047607, 'T': 0.2961353}
BASES = ['A', 'C', 'G', 'T']
BASE_INDEX = {b: i for i, b in enumerate(BASES)}
POSITIONS = list(range(-15, 16))  # -15 到 +15 共 31 个位置

def reverse_complement(seq):
    comp = {'A':'T','C':'G','G':'C','T':'A','N':'N'}
    return ''.join(comp.get(c, 'N') for c in seq[::-1])

def read_bed(bed_file):
    """读取 BED 文件（6列）返回 DataFrame"""
    cols = ['chrom', 'start', 'end', 'name', 'score', 'strand']
    if bed_file.endswith('.gz'):
        df = pd.read_csv(bed_file, sep='\t', header=None, names=cols,
                         comment='#', compression='gzip')
    else:
        df = pd.read_csv(bed_file, sep='\t', header=None, names=cols, comment='#')
    df['length'] = df['end'] - df['start']
    return df

def extract_window_seq(ref, chrom, center, strand, radius=15):
    """提取以 center 为中心、半径 radius 的序列，考虑链方向"""
    start = max(0, center - radius)
    end = min(ref.get_reference_length(chrom), center + radius)  # 半开区间，实际取到 center+radius
    # 但我们需要长度为 2*radius（31 bp），若边界不足，则序列可能短，可跳过或填充 N
    # 为简化，只取完整的 31 bp，如果不足则返回 None
    full_len = 2 * radius + 1
    if end - start < full_len:
        return None
    seq = ref.fetch(chrom, start, end).upper()
    if strand == '-':
        seq = reverse_complement(seq)
    # 确保长度为 31
    if len(seq) != full_len:
        return None
    # 检查是否包含 N
    if 'N' in seq:
        return None
    return seq

def main():
    parser = argparse.ArgumentParser(description="计算断点上下游碱基频率")
    parser.add_argument('-b', '--bed', required=True, help='输入 BED 文件（6列）')
    parser.add_argument('-ref', '--reference', required=True, help='参考基因组 FASTA')
    parser.add_argument('-o', '--prefix', required=True, help='输出文件前缀')
    parser.add_argument('--max_len', type=int, default=600, help='最大片段长度（默认 600）')
    parser.add_argument('--radius', type=int, default=15, help='断点周围碱基数（默认 15）')
    parser.add_argument('--autosomes_only', action='store_true', help='仅分析常染色体 chr1-22')
    args = parser.parse_args()

    # 1. 读取 BED
    df = read_bed(args.bed)
    print(f"Total fragments in BED: {len(df)}")

    # 2. 过滤长度
    df = df[df['length'] <= args.max_len]
    print(f"After length <= {args.max_len}: {len(df)}")

    # 3. 常染色体过滤
    if args.autosomes_only:
        autosomes = {f"chr{i}" for i in range(1, 23)}
        df = df[df['chrom'].isin(autosomes)]
        print(f"After autosome filter: {len(df)}")

    if df.empty:
        print("No fragments to process.")
        return

    # 4. 打开参考基因组
    ref = pysam.Fastafile(args.reference)

    # 初始化计数矩阵：4 个碱基 × 31 个位置
    count_matrix = np.zeros((len(BASES), len(POSITIONS)), dtype=np.int64)
    total_seq_count = 0  # 参与统计的序列数（每片段贡献左右两个序列）

    processed = 0
    for idx, row in df.iterrows():
        chrom = row['chrom']
        start = int(row['start'])
        end = int(row['end'])
        strand = row['strand']
        # 左端序列（以 start 为中心）
        seq_left = extract_window_seq(ref, chrom, start, strand, args.radius)
        # 右端序列（以 end 为中心）
        seq_right = extract_window_seq(ref, chrom, end, strand, args.radius)
        # 如果任一序列缺失，跳过该片段
        if seq_left is None or seq_right is None:
            continue
        # 将左右端序列合并，每行一个序列
        for seq in (seq_left, seq_right):
            # seq 长度为 31
            for pos_idx, base in enumerate(seq):
                if base in BASE_INDEX:
                    count_matrix[BASE_INDEX[base], pos_idx] += 1
            total_seq_count += 1
        processed += 1
        if processed % 100000 == 0:
            print(f"Processed {processed} fragments")

    ref.close()
    print(f"Total processed fragments: {processed}")
    print(f"Total sequences (left+right): {total_seq_count}")

    # 计算频率（每个位置除以总序列数）
    col_sums = count_matrix.sum(axis=0, dtype=np.float64)
    # 避免除以零（若某位置无数据，则频率为 0）
    col_sums[col_sums == 0] = 1.0
    freq_matrix = count_matrix / col_sums

    # 计算比值（频率 / 背景频率）
    bg_array = np.array([BACKGROUND[b] for b in BASES]).reshape(-1, 1)  # 4×1
    ratio_matrix = freq_matrix / bg_array

    # 输出：行 = 碱基，列 = 位置（-15..15）
    df_count = pd.DataFrame(count_matrix, index=BASES, columns=POSITIONS)
    df_freq = pd.DataFrame(freq_matrix, index=BASES, columns=POSITIONS)
    df_ratio = pd.DataFrame(ratio_matrix, index=BASES, columns=POSITIONS)

    count_file = f"{args.prefix}.breakpoint_count.txt"
    freq_file = f"{args.prefix}.breakpoint_frequency.txt"
    ratio_file = f"{args.prefix}.breakpoint_ratio.txt"

    df_count.to_csv(count_file, sep='\t')
    df_freq.to_csv(freq_file, sep='\t')
    df_ratio.to_csv(ratio_file, sep='\t')
    print(f"Count saved to {count_file}")
    print(f"Frequency saved to {freq_file}")
    print(f"Ratio saved to {ratio_file}")

if __name__ == '__main__':
    main()