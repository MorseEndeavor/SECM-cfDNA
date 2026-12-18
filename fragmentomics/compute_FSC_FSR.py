#!/usr/bin/env python3
"""
compute_FSC.py - 计算片段大小 Z-score (FSC)，支持 GC 校正
支持仅使用常染色体，并可过滤黑名单、gap、VNTR 区域。

用法:
    python compFSC.py -b sample.bed -bin hg38_100kb.bed -c 50 -o sample.FSC.txt
    # 可选参数：
    #   --blacklist hg38-blacklist.bed
    #   --gap hg38-gap.bed
    #   --vnr hg38-vntr.bed
    #   --include_all_chroms   # 包括非染色体区域（默认只常染色体）
"""

import gzip
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict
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

# ---------- GC 校正依赖 ----------
try:
    from skmisc.loess import loess
except ImportError:
    loess = None
    print("Warning: skmisc.loess not installed. GC correction disabled.", file=sys.stderr)

# ---------- GC 校正函数 ----------
def GCcorrect(coverage, bias):
    """原始 cfDNAFE 的 GC 校正方法，返回 numpy array"""
    if loess is None or len(bias) == 0:
        return np.array(coverage, dtype=float)
    
    covl = len(coverage)
    valid = [True for _ in range(covl)]
    temp_cov, temp_bias = [], []
    for i in range(covl):
        if np.isnan(bias[i]):
            valid[i] = False
        else:
            temp_cov.append(coverage[i])
            temp_bias.append(bias[i])
    if not temp_cov:
        return np.zeros(covl, dtype=float)
    
    med = np.median(temp_cov)
    i_vals = np.arange(np.min(temp_bias), np.max(temp_bias), 0.001)
    coverage_trend = loess(temp_bias, temp_cov, span=0.75)
    coverage_trend.fit()
    coverage_model = loess(i_vals, coverage_trend.predict(i_vals, stderror=True).values)
    coverage_model.fit()
    coverage_pred = coverage_model.predict(temp_bias, stderror=True)
    pred = np.array(coverage_pred.values)
    coverage_corrected = np.array(temp_cov) - pred + med
    correct_cov = np.zeros(covl, dtype=float)
    j = 0
    for i in range(covl):
        if valid[i]:
            correct_cov[i] = max(0, coverage_corrected[j])
            j += 1
        else:
            correct_cov[i] = 0
    return correct_cov

# ---------- 读取 BED 并过滤 ----------
def read_bed(bed_file, autosomes_only=True, blacklist_file=None, gap_file=None, vntr_file=None):
    """
    读取 BED 并返回片段列表：[(chrom, center, length, gc), ...]
    可选过滤：
        - autosomes_only: 仅保留 chr1-22
        - blacklist/gap/vnr: 使用 pybedtools 排除这些区域中的片段
    """
    # 先读取为 DataFrame
    rows = []
    open_func = gzip.open if bed_file.endswith('.gz') else open
    with open_func(bed_file, 'rt') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            cols = line.strip().split()
            if len(cols) < 3:
                continue
            chrom, start, end = cols[0], int(cols[1]), int(cols[2])
            length = end - start
            if 65 <= length <= 400:
                center = (start + end) // 2
                gc = None
                if len(cols) >= 4:
                    try:
                        val = float(cols[3])
                        if 0.0 <= val <= 1.0:
                            gc = val
                    except:
                        pass
                rows.append((chrom, start, end, center, length, gc))
    if not rows:
        return []
    df = pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'center', 'length', 'gc'])

    # ---- 常染色体过滤 ----
    if autosomes_only:
        df = df[df['chrom'].isin(AUTOSOMES)]
        if df.empty:
            return []

    # ---- 使用 pybedtools 排除特定区域 ----
    if HAS_PYBEDTOOLS and (blacklist_file or gap_file or vnr_file):
        # 创建 BedTool 对象
        frag_bed = pybedtools.BedTool.from_dataframe(df[['chrom', 'start', 'end']])
        # 依次过滤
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
        # 将过滤后的坐标转回 DataFrame
        filtered_coords = frag_bed.to_dataframe(names=['chrom', 'start', 'end'])
        if filtered_coords.empty:
            return []
        # 通过 inner join 保留原始行
        df = pd.merge(df, filtered_coords, on=['chrom', 'start', 'end'], how='inner')
        if df.empty:
            return []

    # 转为列表格式
    fragments = list(df[['chrom', 'center', 'length', 'gc']].itertuples(index=False, name=None))
    return fragments

def read_bins(bin_file, autosomes_only=True):
    """读取基因组 bin 文件，可选只保留常染色体"""
    bins = []
    with open(bin_file) as f:
        for line in f:
            if line.startswith('#'):
                continue
            cols = line.strip().split()
            if len(cols) < 3:
                continue
            chrom = cols[0]
            if autosomes_only and chrom not in AUTOSOMES:
                continue
            bins.append((chrom, int(cols[1]), int(cols[2])))
    return bins

# ---------- 主函数 ----------
def main():
    parser = argparse.ArgumentParser(description="Calculate FSC&FSR")
    parser.add_argument('-b', '--bed', required=True, help='Input BED file (6列或4列)')
    parser.add_argument('-bin', '--binfile', required=True, help='BED file of genomic bins')
    parser.add_argument('-c', '--continue_N', type=int, default=50, help='Bins to merge')
    parser.add_argument('-o', '--output', required=True, help='Output file')
    parser.add_argument('--blacklist', help='Blacklist BED file (optional)')
    parser.add_argument('--gap', help='Gap/centromere BED file (optional)')
    parser.add_argument('--vntr', help='VNTR BED file (optional)')
    args = parser.parse_args()

    # 1. 读取片段并过滤
    print("Reading BED fragments...")
    fragments = read_bed(args.bed, autosomes_only=True,
                         blacklist_file=args.blacklist,
                         gap_file=args.gap,
                         vntr_file=args.vntr)
    if not fragments:
        print("No fragments found after filtering.")
        return
    print(f"Number of fragments after filtering: {len(fragments)}")

    # 2. 读取 bins
    bins = read_bins(args.binfile, autosomes_only=True)
    if not bins:
        print("No bins found after filtering.")
        return
    n_bins = len(bins)

    # 3. 按染色体组织片段
    by_chr = defaultdict(list)
    for chrom, center, length, gc in fragments:
        by_chr[chrom].append((center, length, gc))

    # 4. 统计每个 bin 的计数和平均 GC
    shorts = np.zeros(n_bins)
    intermediates = np.zeros(n_bins)
    longs = np.zeros(n_bins)
    totals = np.zeros(n_bins)
    gc_vals = np.full(n_bins, np.nan)

    for idx, (chrom, start, end) in enumerate(bins):
        bin_gc = []
        for center, length, gc in by_chr.get(chrom, []):
            if start <= center < end:
                totals[idx] += 1
                if 30 <= length <= 150:
                    shorts[idx] += 1
                elif 151 <= length <= 280:
                    intermediates[idx] += 1
                elif 281 <= length <= 600:
                    longs[idx] += 1
                if gc is not None:
                    bin_gc.append(gc)
        if bin_gc:
            gc_vals[idx] = np.mean(bin_gc)

    # 5. GC 校正（如果可用）
    has_gc = not np.all(np.isnan(gc_vals))
    if has_gc and loess is not None:
        print("GC column detected. Applying GC correction...")
        shorts_corr = GCcorrect(shorts.tolist(), gc_vals.tolist())
        inter_corr   = GCcorrect(intermediates.tolist(), gc_vals.tolist())
        long_corr    = GCcorrect(longs.tolist(), gc_vals.tolist())
        total_corr   = GCcorrect(totals.tolist(), gc_vals.tolist())
    else:
        if has_gc and loess is None:
            print("skmisc.loess not installed, skipping GC correction.")
        else:
            print("No GC column found, skipping GC correction.")
        shorts_corr, inter_corr, long_corr, total_corr = shorts, intermediates, longs, totals

    # 6. 按染色体合并连续窗口
    chrom_indices = defaultdict(list)
    for idx, (chrom, _, _) in enumerate(bins):
        chrom_indices[chrom].append(idx)

    merged_shorts = []
    merged_inter  = []
    merged_long   = []
    merged_total  = []
    regions = []

    for chrom, indices in chrom_indices.items():
        indices.sort()
        for i in range(0, len(indices), args.continue_N):
            group = indices[i:i+args.continue_N]
            if not group:
                continue
            first, last = group[0], group[-1]
            region = f"{chrom}:{bins[first][1]}-{bins[last][2]}"
            regions.append(region)
            merged_shorts.append(sum(shorts_corr[j] for j in group))
            merged_inter.append(sum(inter_corr[j] for j in group))
            merged_long.append(sum(long_corr[j] for j in group))
            merged_total.append(sum(total_corr[j] for j in group))

    # 转换为 numpy 数组以便计算
    s_arr = np.array(merged_shorts, dtype=float)
    i_arr = np.array(merged_inter, dtype=float)
    l_arr = np.array(merged_long, dtype=float)
    t_arr = np.array(merged_total, dtype=float)

    # 7. 计算 FSR（比例）
    with np.errstate(divide='ignore', invalid='ignore'):
        short_ratio = np.divide(s_arr, t_arr, where=t_arr!=0)
        inter_ratio = np.divide(i_arr, t_arr, where=t_arr!=0)
        long_ratio  = np.divide(l_arr, t_arr, where=t_arr!=0)
    short_ratio[~np.isfinite(short_ratio)] = 0
    inter_ratio[~np.isfinite(inter_ratio)] = 0
    long_ratio[~np.isfinite(long_ratio)] = 0


    # 7. 计算 Z-score
    def zscore(arr):
        arr = np.array(arr, dtype=float)
        mean = np.mean(arr)
        std = np.std(arr)
        if std == 0:
            return np.zeros_like(arr)
        return (arr - mean) / std


    short_ratio_z = zscore(short_ratio)
    inter_ratio_z = zscore(inter_ratio)
    long_ratio_z = zscore(long_ratio)

    short_z = zscore(s_arr)
    inter_z = zscore(i_arr)
    long_z = zscore(l_arr)
    total_z = zscore(t_arr)

    # 8. 输出
    output_fsr = args.output + ".fsr.txt"
    with open(output_fsr, 'w') as out:
        out.write("region\tshort-fragment-ratio\tintermediate-fragment-ratio\tlong-fragment-ratio\tshort-ratio-zscore\tintermediate-ratio-zscore\tlong-ratio-zscore\ttotal-fragment\n")
        for i, reg in enumerate(regions):
            out.write(f"{reg}\t{short_ratio[i]:.6f}\t{inter_ratio[i]:.6f}\t{long_ratio[i]:.6f}\t{short_ratio_z[i]:.6f}\t{inter_ratio_z[i]:.6f}\t{long_ratio_z[i]:.6f}\t{t_arr[i]:.6f}\n")
    print(f"FSR computation finished. Output saved to {output_fsr}")

    output_fsc = args.output + ".fsc.txt"
    with open(output_fsc, 'w') as out:
        out.write("region\tshort-fragment-zscore\tintermediate-fragment-zscore\tlong-fragment-zscore\ttotal-fragment-zscore\n")
        for i, reg in enumerate(regions):
            out.write(f"{reg}\t{short_z[i]:.6f}\t{inter_z[i]:.6f}\t{long_z[i]:.6f}\t{total_z[i]:.6f}\n")

    print(f"FSC computation finished. Output saved to {output_fsc}")

if __name__ == '__main__':
    main()