#!/usr/bin/env python3
"""
compute_nucleosome_footprint.py - 计算 cfDNA 片段端点与核小体峰的距离分布

增强版：
- 峰读取时自动生成带/不带 chr 前缀的键
- 详细打印每个染色体的处理情况
- 输出统计信息：总片段数、有计数的距离数
"""

import gzip
import argparse
import pandas as pd
import bisect
from collections import defaultdict

# ---------- 读取 BED ----------
def read_bed(bed_file):
    cols = ['chrom', 'start', 'end', 'gc', 'score', 'strand']
    if bed_file.endswith('.gz'):
        df = pd.read_csv(bed_file, sep='\t', header=None, names=cols,
                         comment='#', compression='gzip')
    else:
        df = pd.read_csv(bed_file, sep='\t', header=None, names=cols, comment='#')
    return df[['chrom', 'start', 'end']]

# ---------- 读取核小体峰（双命名） ----------
def read_peaks(peak_file):
    peaks = defaultdict(list)
    with open(peak_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            chrom = parts[0]
            try:
                start = int(parts[1])
                end = int(parts[2])
            except ValueError:
                continue
            center = (start + end) // 2
            # 存储原始键
            peaks[chrom].append(center)
            # 存储带/不带 chr 的版本
            if chrom.startswith('chr'):
                peaks[chrom[3:]].append(center)
            else:
                peaks['chr' + chrom].append(center)
    # 排序所有列表
    for chrom in peaks:
        peaks[chrom].sort()
    return peaks

# ---------- 最近峰查找 ----------
def nearest_peak_distance(sorted_peaks, pos):
    if not sorted_peaks:
        return None
    i = bisect.bisect_left(sorted_peaks, pos)
    best = None
    if i < len(sorted_peaks):
        best = pos - sorted_peaks[i]
    if i > 0:
        d = pos - sorted_peaks[i-1]
        if best is None or abs(d) < abs(best):
            best = d
    return best

# ---------- 主计算 ----------
def compute_footprint(bed_file, peak_file, prefix,
                      min_len=1, max_len=600, autosomes_only=True,
                      max_distance=1000):
    # 1. 读取片段
    print("Reading BED fragments...")
    df = read_bed(bed_file)
    print(f"Total fragments in BED: {len(df)}")
    
    if autosomes_only:
        autosomes = {f"chr{i}" for i in range(1, 23)}
        df = df[df['chrom'].isin(autosomes)]
        print(f"After autosome filter: {len(df)}")
    
    if min_len is not None and max_len is not None:
        df['length'] = df['end'] - df['start']
        df = df[(df['length'] >= min_len) & (df['length'] <= max_len)]
        print(f"After length filter ({min_len}-{max_len}): {len(df)}")
    else:
        print("No length filter applied.")
    
    if df.empty:
        print("No fragments to process. Exiting.")
        return

    # 2. 读取核小体峰
    print("Loading nucleosome peaks...")
    peaks = read_peaks(peak_file)
    print(f"Loaded peaks for {len(peaks)} chromosome keys.")
    

    # 3. 逐染色体处理
    distance_counter = defaultdict(int)
    total_processed = 0
    chrom_counts = {}  # 记录每个染色体的非零距离计数

    for chrom, group in df.groupby('chrom'):
        if chrom not in peaks:
            print(f"Warning: no peaks for {chrom}, skipping.")
            continue
        peak_list = peaks[chrom]
        if not peak_list:
            continue
        print(f"Processing {chrom}: {len(group)} fragments, {len(peak_list)} peaks")
        
        chrom_counter = 0
        for _, row in group.iterrows():
            start = row['start']
            end = row['end']
            d_left = nearest_peak_distance(peak_list, start)
            if d_left is not None and abs(d_left) <= max_distance:
                distance_counter[d_left] += 1
                chrom_counter += 1
            d_right = nearest_peak_distance(peak_list, end)
            if d_right is not None and abs(d_right) <= max_distance:
                distance_counter[d_right] += 1
                chrom_counter += 1
            total_processed += 1
            if total_processed % 100000 == 0:
                print(f"Processed {total_processed} fragments")
        chrom_counts[chrom] = chrom_counter
        print(f"  -> {chrom_counter} endpoints within {max_distance} bp of a peak")

    print(f"Total fragments processed: {total_processed}")
    print(f"Total endpoints counted: {sum(distance_counter.values())}")

    # 4. 输出
    all_dist = list(range(-max_distance, max_distance + 1))
    counts = [distance_counter.get(d, 0) for d in all_dist]
    df_out = pd.DataFrame({'distance': all_dist, 'count': counts})
    output_file + ".nucleoDist.txt"
    df_out.to_csv(output_file, sep='\t', index=False)
    print(f"Footprint saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Calculating nucleosome footprint")
    parser.add_argument('-b', '--bed', required=True, help='Input BED file')
    parser.add_argument('-peaks', '--peaks', required=True, help='Cumulus nucleosome peaks BED file')
    parser.add_argument('-o', '--prefix', required=True, help='Output file prefix')
    parser.add_argument('--min_len', type=int, default=1, help='minimum length (optional)')
    parser.add_argument('--max_len', type=int, default=600, help='maximum (optional)')
    parser.add_argument('--autosomes_only', action='store_true', help='only calculating chr1-22')
    parser.add_argument('--max_distance', type=int, default=1000, help='Maximum distance, default 1000')
    args = parser.parse_args()

    compute_footprint(
        args.bed, args.peaks, args.output,
        args.min_len, args.max_len,
        args.autosomes_only,
        args.max_distance
    )

if __name__ == '__main__':
    main()