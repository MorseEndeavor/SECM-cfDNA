#!/usr/bin/env python3
"""
compute_FOTP.py - 计算 cfDNA 片段 5' 端一阶转移概率 (FOTP) 特征

用法:
    python compute_FOTP.py -b sample.bed -ref hg38.fa -o sample.FOTP.tsv
    # 可选: -N 10 (默认)  -autosomes_only  -min_len 50 -max_len 350

输出: TSV 文件，包含特征名称和对应的概率值 (样本级别)
"""

import gzip
import argparse
import numpy as np
import pandas as pd
import pysam
from collections import defaultdict

# ---------- 辅助函数 ----------
def reverse_complement(seq):
    comp = {'A':'T','C':'G','G':'C','T':'A','N':'N'}
    return ''.join(comp.get(c, 'N') for c in seq[::-1])

def read_bed(bed_file):
    cols = ['chrom', 'start', 'end', 'name', 'score', 'strand']
    if bed_file.endswith('.gz'):
        df = pd.read_csv(bed_file, sep='\t', header=None, names=cols,
                         comment='#', compression='gzip')
    else:
        df = pd.read_csv(bed_file, sep='\t', header=None, names=cols, comment='#')
    return df

# ---------- 主计算 ----------
def compute_FOTP(bed_file, ref_fasta, N=10, autosomes_only=True,
                 min_len=20, max_len=600):
    # 1. 读取 BED
    df = read_bed(bed_file)
    print(f"Total fragments: {len(df)}")
    
    # 2. 过滤长度
    if min_len is not None and max_len is not None:
        df['length'] = df['end'] - df['start']
        df = df[(df['length'] >= min_len) & (df['length'] <= max_len)]
        print(f"After length filter: {len(df)}")
    
    # 3. 常染色体过滤
    if autosomes_only:
        autosomes = {f"chr{i}" for i in range(1, 23)}
        df = df[df['chrom'].isin(autosomes)]
        print(f"After autosome filter: {len(df)}")
    
    if df.empty:
        print("No fragments to process.")
        return None

    # 4. 打开参考基因组
    ref = pysam.Fastafile(ref_fasta)
    
    # 5. 初始化计数器
    # 位置 1 的碱基频数 (4种)
    pos1_counts = {'A':0, 'C':0, 'G':0, 'T':0}
    # 转移计数: 对于每个位置 t (1..N-1)，存储 16 种二核苷酸的频数
    # 使用 list of dict: trans_counts[t] = {(from,to): count}
    trans_counts = [defaultdict(int) for _ in range(N-1)]
    total_frags = 0

    # 6. 遍历所有片段
    for idx, row in df.iterrows():
        chrom = row['chrom']
        start = int(row['start'])
        end = int(row['end'])
        strand = row['strand']
        
        # 提取 5' 端 N bp 序列
        if strand == '+':
            # 正向：从 start 开始取 N bp
            if start + N > ref.get_reference_length(chrom):
                continue
            seq = ref.fetch(chrom, start, start + N).upper()
        else:
            # 负向：从 end 往前取 N bp，然后反向互补
            if end - N < 0:
                continue
            seq = ref.fetch(chrom, end - N, end).upper()
            seq = reverse_complement(seq)
        
        # 跳过含 N 的序列
        if 'N' in seq:
            continue
        if len(seq) < N:
            continue
        
        total_frags += 1
        
        # 统计位置 1 的碱基
        pos1_counts[seq[0]] += 1
        
        # 统计转移 (t=1..N-1)
        for t in range(N-1):
            dinuc = seq[t:t+2]
            trans_counts[t][dinuc] += 1

    ref.close()
    print(f"Processed {total_frags} fragments with valid sequences.")

    # 7. 计算概率
    # 初始概率
    total_pos1 = sum(pos1_counts.values())
    if total_pos1 == 0:
        raise ValueError("No valid fragments.")
    init_probs = {base: count / total_pos1 for base, count in pos1_counts.items()}
    
    # 转移概率: 对每个位置 t，对每个来源碱基 (A,C,G,T) 归一化
    trans_probs = []
    for t in range(N-1):
        # 收集该位置所有二核苷酸计数
        cnt_dict = trans_counts[t]
        # 按来源碱基分组求和
        from_sums = {'A':0, 'C':0, 'G':0, 'T':0}
        for (frm, to), cnt in cnt_dict.items():
            from_sums[frm] += cnt
        # 计算条件概率 P(to | frm) = count / sum_from
        probs = {}
        for (frm, to), cnt in cnt_dict.items():
            if from_sums[frm] > 0:
                probs[(frm, to)] = cnt / from_sums[frm]
            else:
                probs[(frm, to)] = 0.0
        # 补充缺失的组合（概率为0）
        for frm in ['A','C','G','T']:
            for to in ['A','C','G','T']:
                if (frm, to) not in probs:
                    probs[(frm, to)] = 0.0
        trans_probs.append(probs)

    # 8. 构建特征向量
    features = {}
    # 初始概率
    for base in ['A','C','G','T']:
        features[f"P_{base}"] = init_probs[base]
    # 转移概率: 格式 "T{pos}_{from}{to}"
    for t, probs_dict in enumerate(trans_probs, start=1):
        for frm in ['A','C','G','T']:
            for to in ['A','C','G','T']:
                key = f"T{t}_{frm}{to}"
                features[key] = probs_dict[(frm, to)]
    
    return features

# ---------- 主程序 ----------
def main():
    parser = argparse.ArgumentParser(description="Calculating FOTP features")
    parser.add_argument('-b', '--bed', required=True, help='Input BED file')
    parser.add_argument('-ref', '--reference', required=True, help='reference genome FASTA file')
    parser.add_argument('-o', '--prefix', required=True, help='Output TSV prefix')
    parser.add_argument('-N', type=int, default=10, help='EM5 analysing length (bp), default 10')
    parser.add_argument('--autosomes_only', action='store_true', help='Only include autosomes')
    parser.add_argument('--min_len', type=int, default=20, help='Minimum length of fragments included (bp)')
    parser.add_argument('--max_len', type=int, default=600, help='Maximum length of fragments included (bp)')
    args = parser.parse_args()

    features = compute_FOTP(args.bed, args.reference, args.N,
                            args.autosomes_only, args.min_len, args.max_len)
    if features:
        # 输出为单行 TSV (特征名\t值)
        output_file = args.prefix + ".fotp.txt"
        with open(output_file, 'w') as f:
            f.write("feature\tvalue\n")
            for key, val in features.items():
                f.write(f"{key}\t{val:.8f}\n")
        print(f"FOTP features saved to {output_file}")

if __name__ == '__main__':
    main()