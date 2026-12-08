#!/bin/bash
#SBATCH --job-name=imgvr_s1fast
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=stage1fast_%j.log
# Stage 1 (fast): codon-1-2 frame reduction + grep -F (Aho-Corasick) over the
# full 160 Gbp DB via parallel --pipepart. Emits reduced-hit lines (id, strand
# frame) -> unique candidate seqIDs -> candidate sequences for precise stage 2.
set -uo pipefail
# Run from the working directory holding reduce.c and fixed_patterns.txt.
cd "${WORKDIR:-$SLURM_SUBMIT_DIR}"
DB=/shared/db/imgvr/v4_IMG_VR_2022-09-20_6/nucleotide/IMGVR_all_nucleotides.fna
J=${SLURM_CPUS_ON_NODE:-16}
[ -x ./reduce ] || gcc -O2 -o reduce reduce.c
echo "stage1-fast start $(date) threads=$J"

# Pass 1: reduced-frame grep -F filter over the whole DB
parallel --pipepart -a "$DB" --recstart '>' --block 1G -j "$J" \
    'seqkit fx2tab 2>/dev/null | ./reduce | LC_ALL=C grep -F -f fixed_patterns.txt' \
  > reduced_hits.tsv 2> stage1fast_p1.err
echo "pass1 done $(date); reduced hit lines: $(wc -l < reduced_hits.tsv)"
cut -f1 reduced_hits.tsv | sort -u > cand_ids.txt
echo "unique candidate seqIDs: $(wc -l < cand_ids.txt)"

# Pass 2: pull full candidate sequences (id<TAB>seq) then FASTA
parallel --pipepart -a "$DB" --recstart '>' --block 1G -j "$J" \
    'seqkit fx2tab 2>/dev/null' \
  | awk -F'\t' 'NR==FNR{ids[$1];next} ($1 in ids){print $1"\t"$2}' cand_ids.txt - \
  > candidates_tab.tsv 2> stage1fast_p2.err
awk -F'\t' 'NF>=2 && $2!=""{print ">"$1"\n"$2}' candidates_tab.tsv > candidates.fna
echo "candidates: $(grep -c '^>' candidates.fna) seqs $(date)"
echo "stage1-fast end $(date)"
