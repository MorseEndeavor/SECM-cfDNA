#!/usr/bin/env python3
import os
import sys
import argparse
import gzip
import glob

def open_maybe_gzip(path):
    if path.endswith('.gz'):
        return gzip.open(path, 'rt')
    return open(path, 'r')

def parse_te_info(te_info_file):
    """读取 TE.info，返回 {family: total_length}"""
    te_lengths = {}
    with open(te_info_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            family = parts[0]
            try:
                length = int(parts[2])
            except ValueError:
                continue
            te_lengths[family] = length
    return te_lengths

def get_genome_length(chrom_sizes_file):
    """从 chrom.sizes 文件累加 chr1-chr22 的长度"""
    total = 0
    with open(chrom_sizes_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            chrom = parts[0]
            try:
                length = int(parts[1])
            except ValueError:
                continue
            # 处理有 chr 前缀或无前缀
            if chrom.startswith('chr'):
                if chrom in [f'chr{i}' for i in range(1, 23)]:
                    total += length
            else:
                if chrom in [str(i) for i in range(1, 23)]:
                    total += length
    return total

def count_bed_lines(bed_file):
    """统计 BED 文件行数，忽略空行和 # 开头行"""
    count = 0
    with open_maybe_gzip(bed_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                count += 1
    return count


def find_bed_file(bed_dir, family):
    patterns = [
        os.path.join(bed_dir, f'*.{family}.bed'),
        os.path.join(bed_dir, f'*.{family}.bed.gz'),
        # 也尝试家族名点替换为下划线的情况，以防万一
        os.path.join(bed_dir, f'*.{family.replace(".", "_")}.bed'),
        os.path.join(bed_dir, f'*.{family.replace(".", "_")}.bed.gz'),
    ]
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            if len(matches) > 1:
                print(f'警告：家族 {family} 匹配到多个文件，使用第一个：{matches[0]}', file=sys.stderr)
            return matches[0]
    return None

def main():
    parser = argparse.ArgumentParser(description='计算每个 TE 家族的 RSD')
    parser.add_argument('--te_info', required=True, help='TE.info.txt 文件路径')
    parser.add_argument('--bed_dir', required=True, help='包含每个家族 BED 文件的目录')
    parser.add_argument('--sample_total_reads', type=int, help='样本总 reads 数（去重后）。与 --sample_bed 二选一')
    parser.add_argument('--sample_bed', help='样本全基因组 BED 文件，用于统计总 reads 数。与 --sample_total_reads 二选一')
    parser.add_argument('--chrom_sizes', help='chrom.sizes 文件，用于计算常染色体总长度。与 --genome_length 二选一')
    parser.add_argument('--genome_length', type=int, help='常染色体总长度，默认 2875254618 (GRCh38)')
    parser.add_argument('--out', default='RSD_results.tsv', help='输出文件')
    args = parser.parse_args()

    # 读取 TE 家族总长度
    te_lengths = parse_te_info(args.te_info)
    if not te_lengths:
        sys.exit('错误：TE.info.txt 中没有解析到任何家族')

    # 获取样本总 reads
    if args.sample_total_reads is not None:
        total_reads = args.sample_total_reads
    elif args.sample_bed:
        total_reads = count_bed_lines(args.sample_bed)
    else:
        sys.exit('错误：需要提供 --sample_total_reads 或 --sample_bed')

    # 获取常染色体总长度
    if args.chrom_sizes:
        genome_length = get_genome_length(args.chrom_sizes)
    elif args.genome_length is not None:
        genome_length = args.genome_length
    else:
        genome_length = 2875254618  # GRCh38 常染色体总长
        print(f'提示：未提供基因组长度，使用默认 GRCh38 常染色体总长 {genome_length}', file=sys.stderr)

    if total_reads == 0 or genome_length == 0:
        sys.exit('错误：总 reads 数或基因组长度为 0')

    results = []
    for family, te_len in te_lengths.items():
        bed_file = find_bed_file(args.bed_dir, family)
        if bed_file is None:
            print(f'警告：找不到家族 {family} 的 BED 文件，跳过', file=sys.stderr)
            continue
        reads = count_bed_lines(bed_file)
        if te_len == 0:
            rsd = float('nan')
        else:
            rsd = (reads / te_len) / (total_reads / genome_length)
        results.append((family, reads, te_len, rsd))

    # 输出
    with open(args.out, 'w') as f:
        f.write('family\treads\tTE_length\tRSD\n')
        for family, reads, te_len, rsd in results:
            f.write(f'{family}\t{reads}\t{te_len}\t{rsd:.6f}\n')

    print(f'完成，结果已写入 {args.out}')
    # 同时打印到屏幕
    print('\nfamily\treads\tTE_length\tRSD')
    for family, reads, te_len, rsd in results:
        print(f'{family}\t{reads}\t{te_len}\t{rsd:.6f}')

if __name__ == '__main__':
    main()