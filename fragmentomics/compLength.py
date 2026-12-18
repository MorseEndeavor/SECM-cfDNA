import gzip
import sys
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

def count_fragment_lengths(bed_file, min_len=1, max_len=600):
    """
    统计 BED 文件中每个片段（第2-3列）的长度频数。
    返回 Counter 对象，键为长度，值为频数。
    """
    counter = Counter()
    open_func = gzip.open if bed_file.endswith('.gz') else open
    with open_func(bed_file, 'rt') as f:
        for line in f:
            if line.startswith('#') or line.strip() == '':
                continue
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            start = int(parts[1])
            end = int(parts[2])
            frag_len = end - start
            if min_len <= frag_len <= max_len:
                counter[frag_len] += 1
    return counter

def export_length_counts(counter, output_prefix):
    """
    将长度计数导出到文件，两列：长度 频数
    """
    data_file = output_prefix + ".length.txt"
    with open(data_file, 'w') as f:
        f.write("length\tcount\n")
        for length in sorted(counter.keys()):
            f.write(f"{length}\t{counter[length]}\n")
    print(f"Length counts saved to {data_file}")

def plot_length_histogram(counter, output_prefix):
    """
    绘制 1 bp 分辨率的直方图（柱状图），x 轴为长度，y 轴为频数。
    """
    output_file = output_prefix + ".pdf"
    lengths = sorted(counter.keys())
    counts = [counter[l] for l in lengths]
    
    plt.figure(figsize=(10, 8))
    plt.bar(lengths, counts, width=1.0, color='red', edgecolor='none')
    plt.xlabel('Fragment length (bp)', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title('Fragment length distribution', fontsize=14)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"Plot saved to {output_file}")

if __name__ == "__main__":
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument('--bed', default=None, type=str, help='BED file')
    parser.add_argument('--prefix', default=None, type=str, help='Output statistics file prefix')
    
    counter = count_fragment_lengths(args.bed)
    print(f"Total fragments counted: {sum(counter.values())}")
    print(f"Length range: {min(counter.keys())} - {max(counter.keys())} bp")
    plot_length_histogram(counter, args.prefix)
    export_length_counts(counter, args.prefix)
