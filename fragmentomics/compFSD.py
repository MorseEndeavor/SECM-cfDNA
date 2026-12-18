#!/usr/bin/env python3
"""
compute_FSD.py - 按染色体臂计算65-400bp每5bp的频率
用法: python compute_FSD.py -b sample.bed -arms hg38.arms.bed -o sample.FSD.txt
"""
import gzip
import argparse
import numpy as np
from collections import defaultdict

def read_fragments(bed_file):
    frags = []
    open_func = gzip.open if bed_file.endswith('.gz') else open
    with open_func(bed_file, 'rt') as f:
        for line in f:
            if line.startswith('#') or not line.strip(): continue
            cols = line.strip().split()
            if len(cols) < 3: continue
            chrom, start, end = cols[0], int(cols[1]), int(cols[2])
            length = end - start
            if 50 <= length < 450:
                center = (start + end) // 2
                frags.append((chrom, center, length))
    return frags

def read_arms(arms_file):
    arms = []
    with open(arms_file) as f:
        for line in f:
            if line.startswith('#'): continue
            cols = line.strip().split()
            if len(cols) < 3: continue
            arms.append((cols[0], int(cols[1]), int(cols[2])))
    return arms

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-b', '--bed', required=True)
    parser.add_argument('-arms', '--armsfile', required=True, help='BED of chromosome arms')
    parser.add_argument('-o', '--output', required=True)
    args = parser.parse_args()

    fragments = read_fragments(args.bed)
    arms = read_arms(args.armsfile)
    bins = list(range(50, 450, 5))  # 50-54, 55-59, ..., 445-449
    n_bins = len(bins)

    # 组织片段按染色体
    by_chr = defaultdict(list)
    for chrom, center, length in fragments:
        by_chr[chrom].append((center, length))
    output_file = args.output + ".fsd.txt"
    with open(output_file, 'w') as out:
        header = 'region\t' + '\t'.join([f'{b}-{b+4}' for b in bins]) + '\n'
        out.write(header)
        for chrom, start, end in arms:
            counts = np.zeros(n_bins)
            total = 0
            for center, length in by_chr.get(chrom, []):
                if start <= center < end:
                    idx = (length - 65) // 5
                    if 0 <= idx < n_bins:
                        counts[idx] += 1
                        total += 1
            if total > 0:
                counts = counts / total
            region = f"{chrom}:{start}-{end}"
            out.write(region + '\t' + '\t'.join(f'{c:.6f}' for c in counts) + '\n')

if __name__ == '__main__':
    main()