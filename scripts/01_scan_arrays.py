#!/usr/bin/env python3
"""01: find vrRNA arrays in phiSUSP1 and decode them to target patterns.

Reproduces the repo's ground truth, and doubles as Phase 0.2 of the plan (recover ALL SUSP1
vrRNAs, not just the obvious one, using a relaxed scaffold and a low unit floor).

Scaffold model
--------------
Permissive unit  = Y N N G *      (pos0 in [C,T], pos3 == G)
Strict YNNGG     = permissive AND pos4 == G
Variant YNNG[CT] = permissive AND pos4 in [C,T]     (the variant scaffold from the IMG/VR work)

Each unit contributes its NN dinucleotide (pos1..pos2) to the guide. Target pairing is
2 paired / 1 skipped, so the target pattern is period-3: `XXN XXN XXN ...` with the skip
base at index == 2 (mod 3).

Coordinates
-----------
Emitted BOTH ways, because an off-by-one silently smears every periodicity analysis
downstream. `start0/end0` are 0-based half-open on the forward strand; `start1/end1` are
1-based inclusive (GenBank convention). Minus-strand arrays are reported in forward-genome
coordinates with strand = '-'; `array_sequence` is given 5'->3' on its own strand.

Outputs:
  results/susp1_arrays.summary.tsv   (committed - small)
"""
import os, random
from collections import Counter

MIN_UNITS = 4          # low floor on purpose; filter by tier downstream
MAX_BRIDGE = 1         # consecutive non-conforming units a single array may span
N_SHUFFLE = 20         # shuffle-null replicates
SEED = 20260729
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FNA = os.path.join(REPO, "data", "phiSUSP1.fna")
OUT = os.path.join(REPO, "results", "susp1_arrays.summary.tsv")

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def rc(s):
    return s.translate(COMP)[::-1]


def unit_ok(s, i):
    """Permissive scaffold: Y N N G *"""
    return i + 5 <= len(s) and s[i] in "CT" and s[i + 3] == "G"


def find_runs(s):
    """Maximal chains of units spaced 5 nt apart, bridging up to MAX_BRIDGE
    consecutive non-conforming units.

    Bridging matters: phiSUSP1's own 16-unit array is interrupted by a single bad unit
    (TTTTG at fwd 27,915-27,919), and a strict chainer reports it as two separate arrays
    of 10 and 5. This is audit item R4 - a fixed-boundary parse is ill-posed for degenerate
    arrays - so bridged units are kept but flagged, never silently trusted.
    """
    ok = [unit_ok(s, i) for i in range(len(s))]
    runs, consumed = [], set()
    for i in range(len(s)):
        if not ok[i] or i in consumed:
            continue
        starts, bridged, j, used = [i], [], i, 0
        while True:
            if ok[j + 5] if j + 5 < len(s) else False:
                j += 5
            elif used < MAX_BRIDGE and j + 10 < len(s) and ok[j + 10]:
                bridged.append(j + 5)
                starts.append(j + 5)
                j += 10
                used += 1
            else:
                break
            starts.append(j)
        starts.sort()
        consumed.update(starts)
        if len(starts) >= MIN_UNITS:
            runs.append((starts[0], starts[-1] + 5, len(starts), set(bridged)))
    return runs


def classify(units, n_bridged):
    n = len(units)
    strict = sum(1 for u in units if u[0] in "CT" and u[3] == "G" and u[4] == "G")
    variant = sum(1 for u in units if u[0] in "CT" and u[3] == "G" and u[4] in "CT")
    frac = strict / n
    if n_bridged == 0 and frac == 1.0:
        tier = "clean_YNNGG"
    elif frac >= 0.8:
        tier = "high"
    elif variant / n >= 0.5:
        tier = "variant_YNNG[CT]"
    elif frac >= 0.5:
        tier = "mixed"
    else:
        tier = "degenerate"
    return strict, variant, frac, tier


seq = "".join(l.strip() for l in open(FNA) if not l.startswith(">")).upper()
L = len(seq)
print(f"[1/4] phiSUSP1: {L:,} bp")

rows = []
for strand, s in (("+", seq), ("-", rc(seq))):
    for st, en, n, bridged in find_runs(s):
        arr = s[st:en]
        units = [arr[k * 5:k * 5 + 5] for k in range(n)]
        nns = [u[1:3] for u in units]
        # 1-based unit indices whose scaffold is broken -> their NN is unreliable and
        # downstream target search should allow a free mismatch at these positions
        deg = [k + 1 for k in range(n) if (st + 5 * k) in bridged]
        strict, variant, frac, tier = classify(units, len(deg))
        pat = "N".join(nns)
        # forward-genome coordinates
        f0, f1 = (st, en) if strand == "+" else (L - en, L - st)
        rows.append(dict(
            strand=strand, start0=f0, end0=f1, start1=f0 + 1, end1=f1,
            units=n, strict_ynngg=strict, variant_ynngCT=variant,
            strict_frac=f"{frac:.3f}", tier=tier,
            degenerate_units=",".join(map(str, deg)) or ".",
            num_NN=len(nns), NN_series=",".join(nns),
            target_pattern_fwd=pat, target_pattern_rc=rc(pat),
            target_len=len(pat), array_sequence=arr,
        ))

rows.sort(key=lambda r: (-r["units"], r["strand"], r["start0"]))
print(f"[2/4] runs found: {len(rows)}")

# --- Null: how many runs of each size does a composition-matched shuffle give? ---
# Bridging inflates short runs badly, so the low tiers are noise-dominated and the raw
# count is misleading without this. Mononucleotide shuffle preserves base composition
# only; it is a floor, not a rigorous null (a dinucleotide-preserving shuffle would be
# stricter). Enough to show where signal starts.
print(f"[3/4] shuffle null ({N_SHUFFLE} reps, mononucleotide, seed {SEED}) ...")
rng = random.Random(SEED)
bases = list(seq)
null = Counter()
for _ in range(N_SHUFFLE):
    rng.shuffle(bases)
    sh = "".join(bases)
    for _, sst in (("+", sh), ("-", rc(sh))):
        for _st, _en, n, _b in find_runs(sst):
            null[n] += 1

obs = Counter(r["units"] for r in rows)
print(f"      {'units':>5}  {'observed':>8}  {'null mean':>9}  {'enrich':>7}")
for n in sorted(set(obs) | set(null), reverse=True):
    o = obs.get(n, 0)
    e = null.get(n, 0) / N_SHUFFLE
    ratio = "inf" if (o and e == 0) else (f"{o / e:.1f}x" if e else "-")
    flag = "  <- signal" if (o and e < 0.05) else ""
    print(f"      {n:>5}  {o:>8}  {e:>9.2f}  {ratio:>7}{flag}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
cols = list(rows[0].keys())
with open(OUT, "w") as fh:
    fh.write("\t".join(cols) + "\n")
    for r in rows:
        fh.write("\t".join(str(r[c]) for c in cols) + "\n")

print("[4/4] top candidates:")
for r in rows[:6]:
    print(f"      {r['strand']} {r['start1']:>6}-{r['end1']:<6} "
          f"units={r['units']:<3} strict={r['strict_frac']} {r['tier']:<16} "
          f"deg={r['degenerate_units']:<4} NN={r['NN_series'][:50]}")
print(f"      -> {os.path.relpath(OUT, REPO)}")
