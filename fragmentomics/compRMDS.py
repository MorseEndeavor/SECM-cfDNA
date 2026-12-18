#!/usr/bin/env python3
"""
compute_rMDS.py - 计算区域基序多样性评分 (rMDS)

根据 Bandaru et al., JCI 2026 方法:
  - 基因组划分为 500 kb 非重叠 bin
  - 每个 bin 内计算 5' 端 4-mer 基序的 Shannon 熵
  - 归一化至 [0,1]，然后跨 bin 进行 Z-score 标准化

用法:
    python compute_rMDS.py -b sample.bed -ref hg38.fa -bin hg38_500kb.bed -o sample.rMDS.txt

依赖: numpy, pandas, pysam (需安装)
"""

import gzip
import argparse
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
import pysam
import sys

# ---------- 常染色体集合 ----------
AUTOSOMES = {f"chr{i}" for i in range(1, 23)}

# ---------- 尝试导入 pybedtools（用于过滤） ----------
try:
    import pybedtools
    HAS_PYBEDTOOLS = True
except ImportError:
    HAS_PYBEDTOOLS = False
    print("Warning: pybedtools not installed. Blacklist/gap/VNTR filtering disabled.", file=sys.stderr)

# ---------- 辅助函数：提取 5' 端基序 ----------
def reverse_complement(seq):
    """反向互补"""
    comp = {'A':'T','C':'G','G':'C','T':'A','N':'N'}
    return ''.join(comp.get(b.upper(), 'N') for b in seq[::-1])

def extract_5prime_motif(chrseq, start, end, strand, motif_len=4):
    """
    提取片段 5' 端 motif（链特异性）
    chrseq: 染色体序列（大写）
    start, end: 0-based 半开区间
    strand: '+' 或 '-'
    """
    if strand == '+':
        if start + motif_len > len(chrseq):
            return 'N' * motif_len
        seq = chrseq[start:start + motif_len]
    elif strand == '-':
        if end - motif_len < 0:
            return 'N' * motif_len
        seq = chrseq[end - motif_len:end]
        seq = reverse_complement(seq)
    else:
        return 'N' * motif_len
    return seq.upper()

# ---------- 读取 BED 片段 ----------
def read_bed(bed_file, autosomes_only=True, blacklist_file=None, gap_file=None, vntr_file=None):
    """
    读取 BED 文件（6列，支持 .gz），返回片段列表
    每个片段为元组 (chrom, center, start, end, strand)
    只保留长度 50-450 bp 且位于常染色体（可选）
    """
    cols = ['chrom', 'start', 'end', 'gc', 'score', 'strand']
    if bed_file.endswith('.gz'):
        df = pd.read_csv(bed_file, sep='\t', header=None, names=cols, comment='#', compression='gzip')
    else:
        df = pd.read_csv(bed_file, sep='\t', header=None, names=cols, comment='#')

    # 过滤长度
    df['length'] = df['end'] - df['start']
    df = df[(df['length'] >= 50) & (df['length'] <= 450)].copy()
    # 计算中心坐标
    df['center'] = (df['start'] + df['end']) // 2

    # 常染色体过滤
    if autosomes_only:
        df = df[df['chrom'].isin(AUTOSOMES)]
        if df.empty:
            return []

    # ---- 使用 pybedtools 排除黑名单/gap/VNTR ----
    if HAS_PYBEDTOOLS and (blacklist_file or gap_file or vntr_file):
        # 仅用前三列创建 BedTool，保留原始行索引以便后续合并
        frag_bed = pybedtools.BedTool.from_dataframe(df[['chrom', 'start', 'end']])
        # 依次过滤（保留不重叠的，即 v=True）
        if blacklist_file:
            try:
                blacklist = pybedtools.BedTool(blacklist_file)
                frag_bed = frag_bed.intersect(blacklist, v=True)
            except Exception as e:
                print(f"Error filtering blacklist: {e}", file=sys.stderr)
        if gap_file:
            try:
                gaps = pybedtools.BedTool(gap_file)
                frag_bed = frag_bed.intersect(gaps, v=True)
            except Exception as e:
                print(f"Error filtering gap regions: {e}", file=sys.stderr)
        if vntr_file:
            try:
                vntrs = pybedtools.BedTool(vntr_file)
                frag_bed = frag_bed.intersect(vntrs, v=True)
            except Exception as e:
                print(f"Error filtering VNTR regions: {e}", file=sys.stderr)

        # 将过滤后的坐标（三列）转换为 DataFrame
        filtered_coords = frag_bed.to_dataframe(names=['chrom', 'start', 'end'])
        if filtered_coords.empty:
            return []
        # 通过内连接保留原始 df 中所有列（基于染色体和坐标）
        df = pd.merge(df, filtered_coords, on=['chrom', 'start', 'end'], how='inner')
        if df.empty:
            return []

    # 转为列表格式 (chrom, center, start, end, strand)
    fragments = list(df[['chrom', 'center', 'start', 'end', 'strand']].itertuples(index=False, name=None))
    return fragments

# ---------- 读取 bin 文件 ----------
def read_bins(bin_file, autosomes_only=True):
    """读取 BED 格式的 bin 文件 (chrom, start, end)，返回列表"""
    bins = []
    with open(bin_file, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            chrom = parts[0]
            if autosomes_only and chrom not in AUTOSOMES:
                continue
            bins.append((chrom, int(parts[1]), int(parts[2])))
    return bins

# ---------- 计算 rMDS ----------
def compute_rMDS(bed_file, ref_fasta, bin_file, out_prefix, motif_len=4,
                 blacklist_file=None, gap_file=None, vntr_file=None):
    """
    主计算函数
    """
    # 1. 加载参考基因组并缓存染色体序列（仅常染色体）
    print("Loading reference genome...")
    ref = pysam.Fastafile(ref_fasta)
    chrom_seqs = {}
    for chrom in AUTOSOMES:
        try:
            chrom_seqs[chrom] = ref.fetch(chrom).upper()
        except:
            print(f"Warning: chromosome {chrom} not found in reference.", file=sys.stderr)

    # 2. 读取片段
    print("Reading BED fragments...")
    fragments = read_bed(bed_file, autosomes_only=True,
                         blacklist_file=blacklist_file,
                         gap_file=gap_file,
                         vntr_file=vntr_file)
    print(f"Loaded {len(fragments)} fragments.")

    # 按染色体分组 (center, start, end, strand)
    frag_by_chr = defaultdict(list)
    for chrom, center, start, end, strand in fragments:
        frag_by_chr[chrom].append((center, start, end, strand))

    # 3. 读取 bin 文件
    print("Reading bin file...")
    bins = read_bins(bin_file, autosomes_only=True)
    print(f"Loaded {len(bins)} bins.")

    # 4. 遍历每个 bin，计算熵
    bin_names = []
    rMDS_raw = []  # 原始归一化熵

    total_bins = len(bins)
    for idx, (chrom, bin_start, bin_end) in enumerate(bins):
        if idx % 500 == 0:
            print(f"Processing bin {idx+1}/{total_bins}")

        bin_names.append(f"{chrom}:{bin_start}-{bin_end}")

        # 获取该染色体序列
        chrseq = chrom_seqs.get(chrom)
        if chrseq is None:
            rMDS_raw.append(np.nan)
            continue

        # 获取该染色体上的片段列表
        frags = frag_by_chr.get(chrom, [])
        if not frags:
            rMDS_raw.append(np.nan)
            continue

        # 统计落入该 bin 的片段基序
        motif_counter = Counter()
        for center, start, end, strand in frags:
            if bin_start <= center < bin_end:
                motif = extract_5prime_motif(chrseq, start, end, strand, motif_len)
                if 'N' not in motif:  # 仅保留完全明确的基序
                    motif_counter[motif] += 1

        total = sum(motif_counter.values())
        if total == 0:
            rMDS_raw.append(np.nan)
        else:
            freqs = np.array([count / total for count in motif_counter.values()])
            entropy = -np.sum(freqs * np.log(freqs + 1e-12))
            rMDS = entropy / np.log(256)  # 4-mer 最大熵
            rMDS_raw.append(rMDS)

    # 5. Z-score 标准化（跨 bin）
    valid = [x for x in rMDS_raw if not np.isnan(x)]
    if valid:
        mean_val = np.mean(valid)
        std_val = np.std(valid)
        if std_val == 0:
            std_val = 1.0
        rMDS_z = [(x - mean_val) / std_val if not np.isnan(x) else np.nan for x in rMDS_raw]
    else:
        rMDS_z = [np.nan] * len(rMDS_raw)

    # 6. 输出
    df_out = pd.DataFrame({
        'region': bin_names,
        'rMDS_raw': rMDS_raw,
        'rMDS_z': rMDS_z
    })
    output_file = out_prefix + ".rMDS.txt"
    df_out.to_csv(output_file, sep='\t', index=False, na_rep='NaN')
    print(f"rMDS results saved to {output_file}")

# ---------- 主程序 ----------
def main():
    parser = argparse.ArgumentParser(description="Compute regional Motif Diversity Score (rMDS)")
    parser.add_argument('-b', '--bed', required=True, help='Input BED file (6 columns, .gz supported)')
    parser.add_argument('-ref', '--reference', required=True, help='Reference genome FASTA file')
    parser.add_argument('-bin', '--binfile', required=True, help='BED file of genomic bins (e.g., 500kb windows)')
    parser.add_argument('-o', '--prefix', required=True, help='Output prefix (results will be <prefix>.rMDS.txt)')
    parser.add_argument('-k', '--kmer', type=int, default=4, help='Motif length (default 4)')
    parser.add_argument('--blacklist', help='Blacklist BED file (optional)')
    parser.add_argument('--gap', help='Gap/centromere BED file (optional)')
    parser.add_argument('--vntr', help='VNTR BED file (optional)')
    args = parser.parse_args()

    compute_rMDS(args.bed, args.reference, args.binfile, args.prefix,
                 args.kmer, blacklist_file=args.blacklist,
                 gap_file=args.gap, vntr_file=args.vntr)

if __name__ == '__main__':
    main()