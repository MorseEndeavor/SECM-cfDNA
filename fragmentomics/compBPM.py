import pandas as pd
import pysam
import sys
import numpy as np
from itertools import product
import gzip
from collections import Counter
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter


def DNA_reverse(sequence):
    return sequence[::-1]


def DNA_complement(sequence):
    trantab = str.maketrans('ACGTacgtNn', 'TGCAtgcaNn')
    string = sequence.translate(trantab)
    return string


def extract_breakpoint_motif(chrseq, start, end, strand):
    
    if strand == '+':
        if start - 3 < 0 or start + 3 > len(chrseq):
            return 'NNNNNN'
        else:
            return chrseq[start - 3:start + 3]
    elif strand == '-':
        if end - 3 < 0 or end + 3 > len(chrseq):
            return 'NNNNNN'
        else:
            return DNA_complement(DNA_reverse(chrseq[end - 3:end + 3]))
    else:
        print('Strand error!')
        return 'NNNNNN'



def is_valid_motif(motif):
    
    return all(base in 'ACGT' for base in motif)


def main(args):
    input_file = args.bed
    reference_file = args.reference
    prefix = args.prefix

    ref_genome = pysam.Fastafile(reference_file)

    
    counter_start = Counter()
    counter_end = Counter()
    total_records = 0


    chr_last_molecule = 'NA'
    chrseq = None

    
    if ".gz" in input_file:
        fr = gzip.open(input_file, 'rt')
    else:
        fr = open(input_file, 'r')

    line = 'start'
    while line:
        line = fr.readline().rstrip().lstrip().split()
        if len(line) <= 1:
            break

        chr_current_molecule = line[0]
        
        if chr_last_molecule == 'NA' or chr_current_molecule != chr_last_molecule:
            print(f"Loading chromosome {chr_current_molecule}")
            chrseq = ref_genome.fetch(chr_current_molecule).upper()
            chr_last_molecule = chr_current_molecule

        start = int(line[1])
        end = int(line[2])
        strand = line[5]
        if strand not in ('+', '-'):
            print(f"skipping invalid strand: {strand}")
            continue  

        
        motif_start = extract_breakpoint_motif(chrseq, start, end, '+')
        motif_end = extract_breakpoint_motif(chrseq, start, end, '-')

        
        if is_valid_motif(motif_start):
            counter_start[motif_start] += 1
        if is_valid_motif(motif_end):
            counter_end[motif_end] += 1
        total_records += 1

        if total_records % 1000000 == 0:
            print(f"Processed {total_records} records")

    fr.close()

    print(f"Total records processed: {total_records}")

    
    all_motifs = [''.join(m) for m in product('ACGT', repeat=6)]

    with open(prefix + '.BPM_stats.txt', 'w') as stat_f:
        
        stat_f.write("motif\tcount_start\tfreq_start\tcount_end\tfreq_end\ttotal_count\ttotal_freq\n")
        for motif in all_motifs:
            cnt_start = counter_start.get(motif, 0)
            cnt_end = counter_end.get(motif, 0)
            freq_start = cnt_start / total_records if total_records > 0 else 0.0
            freq_end = cnt_end / total_records if total_records > 0 else 0.0
            EM5_sum = cnt_start + cnt_end
            EM5_freq = EM5_sum / total_records if total_records > 0 else 0.0
            stat_f.write(f"{motif}\t{cnt_start}\t{freq_start:.8f}\t{cnt_end}\t{freq_end:.8f}\t{EM5_sum}\t{EM5_freq:.8f}\n")

    print(f"Statistics saved to {prefix}.BPM_stats.txt")
    print('Finish')


def argparser():
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument('--bed', default=None, type=str, help='BED file')
    parser.add_argument('--reference', default=None, type=str, help='Reference genome in FASTA format')
    parser.add_argument('--prefix', default=None, type=str, help='Output statistics file prefix')
    return parser.parse_args()


if __name__ == '__main__':
    args = argparser()
    main(args)