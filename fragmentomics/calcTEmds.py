#!/usr/bin/env python3
import os
import sys
import argparse
import glob
import math

def parse_te_info(te_info_file):
    """从 TE.info.txt 读取家族名列表"""
    families = []
    with open(te_info_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if parts:
                families.append(parts[0])
    return families

def find_stats_file(directory, family):
    """在目录中查找匹配 *.{family}.EM5_stats.txt 的文件"""
    pattern = os.path.join(directory, f'*.{family}.EM5_stats.txt')
    matches = glob.glob(pattern)
    if matches:
        if len(matches) > 1:
            print(f'警告：家族 {family} 匹配到多个文件，使用第一个：{matches[0]}', file=sys.stderr)
        return matches[0]
    return None

def compute_motif_diversity(stats_file, freq_col='total_freq'):
    """
    读取 stats 文件，计算归一化香农熵。
    freq_col 可选：'total_freq'、'freq_start'、'freq_end'。
    返回 (H, H_norm, n_motifs, total_freq_sum)
    """
    freqs = []
    with open(stats_file) as f:
        header = None
        motif_idx = None
        freq_idx = None
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if header is None:
                header = parts
                motif_idx = header.index('motif') if 'motif' in header else 0
                if freq_col in header:
                    freq_idx = header.index(freq_col)
                else:
                    sys.exit(f'错误：文件 {stats_file} 中找不到列 {freq_col}')
                continue
            try:
                freq = float(parts[freq_idx])
            except (ValueError, IndexError):
                continue
            if freq > 0:
                freqs.append(freq)

    n = len(freqs)
    if n == 0:
        return None, None, 0, 0.0

    # 归一化频率，避免因四舍五入导致 sum != 1
    total = sum(freqs)
    if total <= 0:
        return None, None, n, 0.0
    freqs_norm = [x / total for x in freqs]

    # 香农熵
    H = -sum(p * math.log2(p) for p in freqs_norm if p > 0)
    H_max = math.log2(256)  # = 8
    H_norm = H / H_max

    return H, H_norm, n, total

def main():
    parser = argparse.ArgumentParser(description='计算每个 TE 家族的末端基序多样性（归一化香农熵）')
    parser.add_argument('--dir', required=True, help='包含 *.EM5_stats.txt 文件的目录')
    parser.add_argument('--te_info', required=True, help='TE.info.txt 文件路径，提供家族名列表')
    parser.add_argument('--freq_col', default='total_freq',
                        choices=['total_freq', 'freq_start', 'freq_end'],
                        help='使用哪一列频率，默认 total_freq')
    parser.add_argument('--out', default='motif_diversity.tsv', help='输出文件')
    args = parser.parse_args()

    families = parse_te_info(args.te_info)
    if not families:
        sys.exit('错误：TE.info.txt 中没有解析到家族名')

    results = []
    for family in families:
        stats_file = find_stats_file(args.dir, family)
        if stats_file is None:
            print(f'警告：找不到家族 {family} 的 stats 文件，跳过', file=sys.stderr)
            continue
        H, H_norm, n_motifs, total = compute_motif_diversity(stats_file, args.freq_col)
        if H is None:
            print(f'警告：{stats_file} 中没有有效的频率数据，跳过', file=sys.stderr)
            continue
        results.append((family, n_motifs, H, H_norm, total))

    with open(args.out, 'w') as f:
        f.write('family\tn_motifs\tShannon_H\tNormalized_H\ttotal_freq_sum\n')
        for family, n_motifs, H, H_norm, total in results:
            f.write(f'{family}\t{n_motifs}\t{H:.6f}\t{H_norm:.6f}\t{total:.6f}\n')

    print(f'完成，结果已写入 {args.out}')
    print('\nfamily\tn_motifs\tShannon_H\tNormalized_H\ttotal_freq_sum')
    for family, n_motifs, H, H_norm, total in results:
        print(f'{family}\t{n_motifs}\t{H:.6f}\t{H_norm:.6f}\t{total:.6f}')

if __name__ == '__main__':
    main()