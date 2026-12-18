#!/usr/bin/env python3
import os
import sys
import argparse
import glob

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

def get_motif_freq(stats_file, motif='CCCA'):
    """从 stats 文件中读取指定 motif 的 total_freq"""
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
                # 第一行是表头
                header = parts
                if 'motif' in header:
                    motif_idx = header.index('motif')
                else:
                    motif_idx = 0
                if 'total_freq' in header:
                    freq_idx = header.index('total_freq')
                elif 'freq_end' in header:
                    freq_idx = header.index('freq_end')
                else:
                    freq_idx = -1
                continue
            if parts[motif_idx] == motif:
                try:
                    freq = float(parts[freq_idx])
                except (ValueError, IndexError):
                    freq = None
                return freq
    return None

def main():
    parser = argparse.ArgumentParser(description='统计所有家族末端基序中 CCCA 的频率')
    parser.add_argument('--dir', required=True, help='包含 *.EM5_stats.txt 文件的目录')
    parser.add_argument('--te_info', required=True, help='TE.info.txt 文件路径，提供家族名列表')
    parser.add_argument('--motif', default='CCCA', help='要统计的基序，默认 CCCA')
    parser.add_argument('--out', default='CCCA_frequencies.tsv', help='输出文件')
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
        freq = get_motif_freq(stats_file, args.motif)
        if freq is None:
            print(f'警告：在 {stats_file} 中未找到基序 {args.motif}', file=sys.stderr)
            continue
        results.append((family, freq))

    with open(args.out, 'w') as f:
        f.write(f'family\t{args.motif}_freq\n')
        for family, freq in results:
            f.write(f'{family}\t{freq:.8f}\n')

    print(f'完成，结果已写入 {args.out}')
    print(f'\nfamily\t{args.motif}_freq')
    for family, freq in results:
        print(f'{family}\t{freq:.8f}')

if __name__ == '__main__':
    main()