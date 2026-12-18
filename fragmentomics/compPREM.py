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


def extract_prem_motif(chrseq, up, down, strand, motif_length=4):
    
    if strand == '+':
        if up - motif_length < 0:
            return 'NNNN'
        else:
            return chrseq[up - motif_length:up]
    elif strand == '-':
        if down + motif_length > len(chrseq):
            return 'NNNN'
        else:
            return DNA_complement(DNA_reverse(chrseq[down:down + motif_length]))
    else:
        print('Strand error!')
        return 'NNNN'



def is_valid_motif(motif):
    
    return all(base in 'ACGT' for base in motif)


def main(args):
    input_file = args.input
    reference_file = args.reference
    prefix = args.prefix

    ref_genome = pysam.Fastafile(reference_file)

    
    counter_up = Counter()
    counter_down = Counter()
    total_records = 0


    chr_last_molecule = 'NA'
    chrseq = None

    
    if ".gz" in input_file:
        fr = gzip.open(input_file, 'rt')
    else:
        fr = open(input_file, 'r')

    line = 'up'
    while line:
        line = fr.readline().rstrip().lstrip().split()
        if len(line) <= 1:
            break

        chr_current_molecule = line[0]
        
        if chr_last_molecule == 'NA' or chr_current_molecule != chr_last_molecule:
            print(f"Loading chromosome {chr_current_molecule}")
            chrseq = ref_genome.fetch(chr_current_molecule).upper()
            chr_last_molecule = chr_current_molecule

        up = int(line[1])
        down = int(line[2])
        strand = line[5]
        if strand not in ('+', '-'):
            print(f"skipping invalid strand: {strand}")
            continue  

        
        motif_up = extract_prem_motif(chrseq, up, down, '+')
        motif_down = extract_prem_motif(chrseq, up, down, '-')

        
        if is_valid_motif(motif_up):
            counter_up[motif_up] += 1
        if is_valid_motif(motif_down):
            counter_down[motif_down] += 1
        total_records += 1

        if total_records % 1000000 == 0:
            print(f"Processed {total_records} records")

    fr.close()

    print(f"Total records processed: {total_records}")

    
    all_motifs = [''.join(m) for m in product('ACGT', repeat=4)]

    with open(prefix + '.PREM_stats.txt', 'w') as stat_f:
        
        stat_f.write("motif\tcount_up\tfreq_up\tcount_down\tfreq_down\ttotal_count\ttotal_freq\n")
        for motif in all_motifs:
            cnt_up = counter_up.get(motif, 0)
            cnt_down = counter_down.get(motif, 0)
            freq_up = cnt_up / total_records if total_records > 0 else 0.0
            freq_down = cnt_down / total_records if total_records > 0 else 0.0
            EM5_sum = cnt_up + cnt_down
            EM5_freq = EM5_sum / total_records if total_records > 0 else 0.0
            stat_f.write(f"{motif}\t{cnt_up}\t{freq_up:.8f}\t{cnt_down}\t{freq_down:.8f}\t{EM5_sum}\t{EM5_freq:.8f}\n")

    print(f"Statistics saved to {prefix}.PREM_stats.txt")
    print('Finish')


def argparser():
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument('--input', default=None, type=str, help='BED file')
    parser.add_argument('--reference', default=None, type=str, help='Reference genome in FASTA format')
    parser.add_argument('--prefix', default=None, type=str, help='Output statistics file prefix')
    return parser.parse_args()


if __name__ == '__main__':
    args = argparser()
    main(args)