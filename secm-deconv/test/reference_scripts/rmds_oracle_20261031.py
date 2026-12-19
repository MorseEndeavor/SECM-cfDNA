"""Frozen functions from the provided original rMDS script; no origin inference."""
import math,sys

def warn(message):
    print(f"Warning: {message}", file=sys.stderr)

def normalized_entropy(counter, motif_len=4):
    total = sum(counter.values())
    if not total:
        return math.nan
    # Only observed motifs are stored. Unobserved motifs contribute 0 log(0)=0.
    entropy = -sum((count / total) * math.log(count / total)
                   for count in counter.values() if count > 0)
    return max(0.0, min(1.0, entropy / (motif_len * math.log(4))))

def zscore(raw):
    valid = [value for value in raw if math.isfinite(value)]
    if not valid:
        return [math.nan] * len(raw)
    mean = math.fsum(valid) / len(valid)
    sd = math.sqrt(math.fsum((value - mean) ** 2 for value in valid) / len(valid))
    if sd == 0:
        warn("Across-bin SD is zero; z-scores are undefined and written as NaN")
        return [math.nan] * len(raw)
    return [(value - mean) / sd if math.isfinite(value) else math.nan
            for value in raw]
