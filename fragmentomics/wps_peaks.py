#!/usr/bin/env python
"""
WPS peak caller as described in Snyder et al., Cell 2016.
Supports output of both peaks (BED) and per-base WPS scores (WIG).
"""

import sys, argparse
from collections import defaultdict
import numpy as np
from sortedcontainers import SortedList

# ---------- Savitzky-Golay filter (window 21, order 2) ----------
SGF_WINDOW = 21
SGF_ORDER = 2
SGF_HALF = (SGF_WINDOW - 1) // 2
SGF_B = np.mat([[k**i for i in range(SGF_ORDER+1)] for k in range(-SGF_HALF, SGF_HALF+1)])
SGF_M = (np.linalg.pinv(SGF_B).A[0])[::-1]

def savgol_smooth(values, ctype=None):
    vals = np.asarray(values)
    if ctype == True:
        pad_len = min(SGF_WINDOW - len(vals) + 1, SGF_HALF + 1)
        first = vals[0] - np.abs(vals[1:pad_len][::-1] - vals[0])
        y = np.concatenate((first, vals))
    elif ctype == False:
        pad_len = min(SGF_WINDOW - len(vals), SGF_HALF)
        last = vals[-1] + np.abs(vals[-pad_len-1:-1][::-1] - vals[-1])
        y = np.concatenate((vals, last))
    else:
        y = vals
    return np.convolve(SGF_M, y, mode='valid')[0]

def median_sorted(sl):
    n = len(sl)
    return sl[n//2] if n%2 else (sl[n//2-1]+sl[n//2])/2.0

def continuous_windows(region):
    res = []
    cstart = cend = None
    cmax = None
    csum = 0
    for pos, val in region:
        if cmax is None:
            cstart = cend = pos
            cmax = val
            csum = val
        else:
            if cend + 1 == pos:
                cend = pos
                csum += val
                if val > cmax: cmax = val
            else:
                res.append((csum, cstart, cend, cmax))
                cstart = cend = pos
                cmax = val
                csum = val
    if cmax is not None:
        res.append((csum, cstart, cend, cmax))
    return res

def evaluate_peak(out_fh, chrom, start, end, values, minlen=50, maxlen=150, cutoff=5):
    if not (minlen <= len(values) <= maxlen):
        return
    med = np.median(values)
    above = [(i, v) for i, v in enumerate(values) if v >= med]
    if not above:
        return
    wins = continuous_windows([(start + i, v) for i, v in above])
    if not wins:
        return
    wins.sort(key=lambda x: x[0], reverse=True)
    score, cstart, cend, cval = wins[0]
    if cval > cutoff:
        cmid = cstart + int(round((cend - cstart) * 0.5))
        out_fh.write(f"chr{chrom}\t{cstart-1}\t{cend}\t{chrom}:{cstart}-{cend}\t{cval}\t+\t{cmid-1}\t{cmid}\n")

def call_wps_peaks(bed_file, window_size=120, min_frag=120, max_frag=180,
                   minlen=50, maxlen=150, cutoff=5, peak_output=None, wps_output=None):
    # 打开输出文件
    peak_fh = open(peak_output, 'w') if peak_output else sys.stdout
    wps_fh = open(wps_output, 'w') if wps_output else None

    # 加载片段（按染色体分组）
    chrom_frags = defaultdict(list)
    min_pos = {}
    max_pos = {}
    total = 0
    with open(bed_file) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            chrom = parts[0].replace('chr', '')
            s = int(parts[1])
            e = int(parts[2])
            if s >= e:
                continue
            frag_len = e - s
            if not (min_frag <= frag_len <= max_frag):
                continue
            chrom_frags[chrom].append((s, e))
            if chrom not in min_pos or s < min_pos[chrom]:
                min_pos[chrom] = s
            if chrom not in max_pos or e > max_pos[chrom]:
                max_pos[chrom] = e
            total += 1
    sys.stderr.write(f"Loaded {total} fragments (len {min_frag}-{max_frag}) across {len(chrom_frags)} chr.\n")

    half = window_size // 2

    for chrom, frags in chrom_frags.items():
        if not frags:
            continue
        sys.stderr.write(f"Processing {chrom} ({len(frags)} fragments)\n")
        cmin = min_pos[chrom]
        cmax = max_pos[chrom]
        length = cmax - cmin + 1

        # ----- 计算原始WPS（使用差分数组）-----
        events = defaultdict(int)
        for s, e in frags:
            # Spanning contribution
            left_span = s + half
            right_span = e - half - 1
            if left_span <= right_span:
                events[left_span] += 1
                events[right_span + 1] -= 1
            # Endpoint contribution (subtract)
            # start endpoint
            left_end = s - half + 1
            right_end = s + half
            if left_end <= right_end:
                events[left_end] -= 1
                events[right_end + 1] += 1
            # end endpoint (e-1)
            end_pos = e - 1
            left_end = end_pos - half + 1
            right_end = end_pos + half
            if left_end <= right_end:
                events[left_end] -= 1
                events[right_end + 1] += 1

        wps_raw = np.zeros(length, dtype=np.int32)
        if events:
            sorted_pos = sorted(events.keys())
            cur = 0
            idx = 0
            for i in range(length):
                pos_abs = cmin + i
                while idx < len(sorted_pos) and sorted_pos[idx] <= pos_abs:
                    cur += events[sorted_pos[idx]]
                    idx += 1
                wps_raw[i] = cur

        # ----- 1 kb 滑动窗口中位数调整 -----
        med_window = 1000
        half_med = med_window // 2
        window_buf = []
        window_sorted = SortedList()
        adjusted = np.zeros(length, dtype=np.float64)

        for i, val in enumerate(wps_raw):
            window_buf.append(val)
            window_sorted.add(val)
            if len(window_buf) > med_window:
                old = window_buf.pop(0)
                window_sorted.remove(old)
            if len(window_buf) == med_window:
                center = i - half_med
                if center >= 0:
                    adjusted[center] = wps_raw[center] - median_sorted(window_sorted)

        # ----- Savitzky–Golay 平滑 -----
        smoothed = np.zeros_like(adjusted)
        for i in range(len(adjusted)):
            start = max(0, i - SGF_HALF)
            end = min(len(adjusted), i + SGF_HALF + 1)
            helper = adjusted[start:end].tolist()
            if len(helper) == SGF_WINDOW:
                smoothed[i] = savgol_smooth(helper)
            elif len(helper) > 0:
                if i < SGF_HALF:
                    smoothed[i] = savgol_smooth(helper, ctype=True)
                else:
                    smoothed[i] = savgol_smooth(helper, ctype=False)
            else:
                smoothed[i] = adjusted[i]

        # ----- 输出WPS轨迹（如果指定）-----
        if wps_fh:
            # 写 WIG fixedStep 头部
            wps_fh.write(f"fixedStep chrom=chr{chrom} start={cmin+1} step=1\n")
            # 每10k行写入一次
            chunk_size = 10000
            for i in range(0, length, chunk_size):
                chunk = smoothed[i:i+chunk_size]
                # 将浮点数转为整数（或保留小数？论文中WPS为整数，但调整后可能小数，我们保留2位小数）
                wps_fh.write("\n".join([f"{v:.2f}" for v in chunk]) + "\n")

        # ----- 峰调用（同前）-----
        # 寻找连续>0区域（允许≤5个负值）
        regions = []
        in_reg = False
        start_idx = None
        below = 0
        for i, val in enumerate(smoothed):
            if val > 0:
                if not in_reg:
                    in_reg = True
                    start_idx = i
                    below = 0
                else:
                    below = 0
            else:
                if in_reg:
                    below += 1
                    if below > 5:
                        regions.append((start_idx, i - below))
                        in_reg = False
                        start_idx = None
                        below = 0
        if in_reg:
            regions.append((start_idx, len(smoothed)-1))

        for s, e in regions:
            rlen = e - s + 1
            vals = smoothed[s:e+1]
            if 50 <= rlen <= 150:
                evaluate_peak(peak_fh, chrom, cmin+s, cmin+e, vals, minlen, maxlen, cutoff)
            elif 150 <= rlen <= 450:
                med = np.median(vals)
                above = [(i, v) for i, v in enumerate(vals) if v >= med]
                if above:
                    sub_wins = continuous_windows([(s+i, v) for i, v in above])
                    for sub_sum, sub_s, sub_e, sub_max in sub_wins:
                        sub_len = sub_e - sub_s + 1
                        if 50 <= sub_len <= 150:
                            sub_vals = smoothed[sub_s:sub_e+1]
                            evaluate_peak(peak_fh, chrom, cmin+sub_s, cmin+sub_e,
                                          sub_vals, minlen, maxlen, cutoff)

        # 释放内存
        del wps_raw, adjusted, smoothed

    if peak_output:
        peak_fh.close()
        sys.stderr.write(f"Peaks written to {peak_output}\n")
    if wps_output:
        wps_fh.close()
        sys.stderr.write(f"WPS scores (adjusted+smoothed) written to {wps_output}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Call WPS peaks (Snyder et al. 2016) and optionally output WPS scores.")
    parser.add_argument("-b", "--bed", required=True, help="Input BED file (0-based half-open).")
    parser.add_argument("-o", "--output", help="Output BED file for peaks (optional).")
    parser.add_argument("--metric", help="Output WIG file for per-base WPS scores (optional).")
    parser.add_argument("-w", "--window", type=int, default=120, help="Window size k for WPS (default 120).")
    parser.add_argument("--min-frag", type=int, default=120, help="Minimum fragment length (default 120).")
    parser.add_argument("--max-frag", type=int, default=180, help="Maximum fragment length (default 180).")
    parser.add_argument("--minlen", type=int, default=50, help="Minimum peak length (default 50).")
    parser.add_argument("--maxlen", type=int, default=150, help="Maximum peak length (default 150).")
    parser.add_argument("-c", "--cutoff", type=float, default=5, help="Score cutoff (default 5).")
    args = parser.parse_args()

    call_wps_peaks(args.bed, args.window, args.min_frag, args.max_frag,
                   args.minlen, args.maxlen, args.cutoff, args.output, args.metric)