"""Classical vrRNA detector: localized periodic repeat scan over four registers.

This is the *baseline* the learned model must beat, and it is deliberately a faithful,
corrected implementation of the paper's own criterion rather than a strawman.

The paper defines a candidate vrRNA as a YNNGG tandem repeat with at least four repeat
units, and admits three further registers (NNNGG, YNNNG, NNNNG) discovered via Evo2 for
loci without recognizable YNNGG.

Two corrections over the prior pipeline, both from documented failures:

1. **Localization.** The prior discriminator stacked evidence over an entire flanking
   region, which diluted a real 40-80 nt repeat tract inside multi-kb flanks and drove the
   canonical pass rate on the paper's own 664 validated loci to ~0%. Scoring is done here
   in a sliding window sized to an actual vrRNA, and the locus score is the best window.

2. **Consecutive runs, not total counts.** A tandem repeat is contiguous. Counting total
   register matches anywhere rewards composition; counting the longest *consecutive* run
   rewards periodicity. The Cycle 2 shuffle control showed the latter is what carries the
   signal.

Score reported per sequence is the longest consecutive repeat run found in any register,
along with the register and coordinates, so a call is always locatable.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass

from Bio import SeqIO

# Register patterns, as 5-mers. Y = C/T, N = any.
REGISTERS = {
    "YNNGG": "[CT]..GG",
    "NNNGG": "...GG",
    "YNNNG": "[CT]...G",
    "NNNNG": "....G",
}

# A vrRNA repeat tract is on the order of 9-16 units x 5 nt = 45-80 nt, plus a ~40 nt tail.
WINDOW = 150
STEP = 25


@dataclass
class Hit:
    register: str
    n_units: int
    start: int
    end: int


def longest_run(seq: str, pattern: str) -> Hit | None:
    """Longest run of consecutive, non-overlapping 5-mer matches in a fixed frame.

    A tandem repeat is periodic, so matches must be adjacent in the same frame. Scanning
    all five frames independently and taking the best avoids missing a tract that does not
    happen to start at position 0.
    """
    rx = re.compile(pattern)
    best = None
    for frame in range(5):
        i = frame
        run_start, run_len = None, 0
        while i + 5 <= len(seq):
            if rx.fullmatch(seq[i : i + 5]):
                if run_len == 0:
                    run_start = i
                run_len += 1
            else:
                if run_len and (best is None or run_len > best.n_units):
                    best = Hit("", run_len, run_start, run_start + 5 * run_len)
                run_len = 0
            i += 5
        if run_len and (best is None or run_len > best.n_units):
            best = Hit("", run_len, run_start, run_start + 5 * run_len)
    return best


def scan(seq: str, window: int = WINDOW, step: int = STEP) -> Hit:
    """Best localized repeat run over all registers and all windows."""
    seq = seq.upper()
    best = Hit("none", 0, -1, -1)
    if len(seq) < 25:
        return best
    for start in range(0, max(1, len(seq) - window + 1), step):
        sub = seq[start : start + window]
        for name, pat in REGISTERS.items():
            hit = longest_run(sub, pat)
            if hit and hit.n_units > best.n_units:
                best = Hit(name, hit.n_units, start + hit.start, start + hit.end)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", help="optional TSV of per-record calls")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for i, rec in enumerate(SeqIO.parse(args.input, "fasta")):
        if args.limit and i >= args.limit:
            break
        hit = scan(str(rec.seq))
        rows.append((rec.id, hit.register, hit.n_units, hit.start, hit.end))

    if args.out:
        with open(args.out, "w") as fh:
            fh.write("id\tregister\tn_units\tstart\tend\n")
            for r in rows:
                fh.write("\t".join(map(str, r)) + "\n")

    units = [r[2] for r in rows]
    units.sort()
    n = len(units)
    print(f"n={n}  median_units={units[n // 2]}  p90={units[int(n * 0.9)]}  max={units[-1]}")
    for k in (4, 6, 8, 10):
        print(f"  fraction with >= {k:2d} consecutive units: {sum(u >= k for u in units) / n:.3f}")


if __name__ == "__main__":
    main()
