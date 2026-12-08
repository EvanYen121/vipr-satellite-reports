"""Pure-Python CRISPR array finder (MODULE_SPEC 1.2 N6a/N6b, 4.2 L2a/L2b).

WHY THIS FILE EXISTS
--------------------
`locus.py` reads ``evidence['crispr_array_within_5kb']`` and renders
``crispr_exception: false`` on every locus it emits, but **no module in the repo ever
wrote that key** (LOOP1_FINDINGS, Reviewer B, CRITICAL #1).  So an *unevaluated*
necessary condition (vipr N6 / locus L2) was being shown to the user as a *passed* one.
`minced` is not installed on this machine, and MODULE_SPEC.md:106 does **not** list N6
among the structurally-unexecutable conditions -- it prescribes exactly this:
"pure-Python repeat finder; `minced` is absent".

WHAT AN ARRAY IS HERE (verbatim from the spec)
----------------------------------------------
    N6 / L2 array definition: ">= 3 repeat units, repeat 23-50 bp"     [UNDEFENDABLE]
    N6a search radius 10 kb; L2a search radius 5 kb                    [UNDEFENDABLE]

Every threshold in this module is therefore **[UNDEFENDABLE]** in the MODULE_SPEC sense:
the paper specifies no detector, no repeat criterion and no radius.  They are exposed as
module-level constants and as keyword arguments, they are echoed in
``CrisprArray.provenance``, and the radius is reported by :func:`radius_sweep` **as a
sweep, never as a single number** (MODULE_SPEC.md:129, :419).

THE THING THIS MODULE MUST NOT DO
---------------------------------
A vrRNA array and a CRISPR array are **different objects**, and a naive tandem-repeat
finder conflates them.  vrRNA units are ~5 bp, period-5, YNNGG-register; a CRISPR repeat
is 23-50 bp separated by *variable, mutually dissimilar* spacers.  If this finder fired on
vrRNA arrays it would veto every true VIPR locus -- the exact opposite of its job.  Three
independent guards enforce the distinction, in order of strength:

1. **Primitive-period guard** (``MIN_PRIMITIVE_PERIOD``).  A period-5 tract of length 30
   is *also* a period-30 tandem repeat, so a length filter alone cannot separate them.
   The repeat consensus is tested for its own smallest approximate period; a consensus
   that is itself a tandem repetition of a <12 bp motif is rejected.
2. **Whole-span short-period guard.**  The same test applied to the entire candidate span
   (repeats *and* spacers).  A vrRNA array is short-periodic end to end; a CRISPR array is
   not, because its spacers are unique.
3. **Spacer-dissimilarity guard** (``MAX_SPACER_SIMILARITY``).  CRISPR spacers are
   captured protospacers and differ from one another.  In a periodic tract the "spacers"
   are just more copies of the repeat, so they are near-identical.

`test_crispr.py` asserts ZERO arrays on phiSUSP1's two independently verified vrRNA
arrays (27,890-27,969 and 29,170-29,229, both minus strand, BUILD_BRIEF.md:83-86), on
both strands, and inside a 3 kb genomic context.

ALGORITHM
---------
CRT/minced-shaped, deterministic, no external binaries and no numpy:

    seed   : index every ``SEED_K``-mer; chain occurrences whose successive gaps lie in
             [min_repeat+min_spacer, max_repeat+max_spacer]; keep chains of >= min_units.
    extend : grow the seed right then left by plurality vote over the chained copies
             (>= ``EXTEND_AGREE`` of units must carry the modal base), capped by
             ``max_repeat`` and by the requirement that every spacer stays >= min_spacer.
    verify : repeat length, spacer lengths, per-unit identity to the consensus, the three
             periodicity/similarity guards above, and a base-composition floor.
    dedupe : overlapping candidates resolved by (n_units, repeat_len, span).

Because a tandem direct repeat on the plus strand is also a tandem direct repeat on the
minus strand, a plus-strand scan is complete for this object -- unlike vrRNA's NNNNG
register, whose reverse complement is CNNNN (vrrna.py:381-386).  ``find_arrays`` is
therefore run on one strand and is RC-invariant up to coordinate mirroring; a test
asserts this.  ``CrisprArray.strand`` records the strand the *repeat consensus as written*
was read from and is "+" for a plus-strand scan; it is **not** a transcription claim.

COORDINATES
-----------
1-based inclusive throughout, consistent with `vhd.types` and `vhd.seqio`.  ``offset`` is
the 1-based contig coordinate of ``seq[0]``, so passing a sub-sequence with its own offset
yields contig coordinates directly.

PUBLIC API (consumed by locus.py and vipr.py)
---------------------------------------------
    find_arrays(seq, *, offset=1, min_units=3, min_repeat=23, max_repeat=50) -> list[CrisprArray]
    arrays_within(arrays, start, end, radius_bp) -> list[CrisprArray]

Additional keyword-only parameters of ``find_arrays`` (``min_spacer``, ``max_spacer``,
``seed_k``, ``min_unit_identity``, ``max_spacer_similarity``, ``min_primitive_period``)
all carry defaults, so the signature above is the contract.

MEASURED (2026-07-30, this machine, reports/crispr_validation.json)
------------------------------------------------------------------
Recall on the 12 `crispr_array` rows of `data/processed/gold_annotations.tsv` (minced
calls, the only CRISPR ground truth in the repo): **12/12 = 1.00**, mean IoU 0.870, median
0.987, 8/12 at IoU >= 0.88.  The reference case, the Ace Lake vap->vipr->array cassette
`3300031227 crispr_array 7095 7490`, is recovered at **7096-7494, IoU 0.988** (5 units,
49 bp repeat).  Two known boundary disagreements, both convention not error:

  * 3300027874 -- minced splits 20624-20955 and 20968-21368; this finder emits ONE
    10-unit array 20625-21302 because the same 34 bp repeat continues across the 13 bp
    junction (IoU 0.49/0.45 against the two halves).  Whether that is one array or two is
    a declared convention; neither is "missed".
  * 3300002460 (IoU 0.816) and 3300012359 (IoU 0.840) -- minced admits a terminal
    degenerate repeat below this module's ``MIN_UNIT_IDENTITY`` 0.80 floor, so the call is
    one unit short at one end.

One call matches no gold row: 3300044470 166143-166757, a 6-unit 34 bp repeat with unique
73-88 bp spacers.  minced's default ``maxSL`` is 50, so minced could not have called it;
it is not established as a false positive.

Specificity (`find_arrays` defaults, whole records):

  * `neg_dinuc_shuffle.fna` 25.00 Mbp / 4,545 contigs -> **0 arrays, 0.00 per Mbp**
  * `neg_mono_shuffle.fna`  25.00 Mbp / 4,545 contigs -> **0 arrays, 0.00 per Mbp**
  * both flat across every populated GC decile 0.2-0.8 (0.00/Mbp in each) -- there is no
    GC artifact here; contrast the vap/vrRNA phantoms that motivated non-negotiable #1
  * `data/raw/decoy.fna` (REAL viral sequence) 4.72 Mbp -> 16 arrays, 3.39 per Mbp, and
    the rate FALLS with GC (4.61 / 5.42 / 1.42 / 1.92 / 0.00 per Mbp across deciles
    0.2-0.3 ... 0.6-0.7).  These are genuine sequence features, not chance: the exactly
    composition-matched `data/processed/decoy_shuffled.fna` over the same 600 contigs and
    the same 4.72 Mbp yields **0**.  Many carry constant-period spacers (91,91,91,...)
    and so are tandem repeats rather than canonical CRISPR arrays; with no minced
    available they cannot be adjudicated, so they are reported, not called false.

vrRNA negative control -- **zero** CRISPR arrays on:
  * phiSUSP1 vrRNA-A 27,890-27,969 and vrRNA-B 29,170-29,229, in +/-0, 200, 1,000 and
    3,000 bp context, on both strands, and over the whole 90,743 bp genome (which yields
    0 arrays in total);
  * 60/60 synthetic YNNGG/NNNNG tracts of 16 and 40 units in random background;
  * low-complexity period-5 tracts (restricted guide alphabet, and perfect `(CTAGG)n`),
    which is the mode that actually reaches the guards;
  * the 3300045136 GC artifact at 16,218-16,686 (GC 0.759) and 15,336-17,613 (GC 0.666) --
    MODULE_SPEC 6.2's named regression region.

Radius, reported as a sweep and never as one number.  Fraction of the 10 gold `vipr` rows
with an array within r: r=0 0.0, 1 kb 0.2, 2 kb 0.2, **5 kb (L2a) 0.3**, **10 kb (N6a)
0.5**, 15 kb 0.7, 25 kb 0.8.  The exception-class rate is therefore a strong function of a
threshold the paper never states -- which is the point of MODULE_SPEC.md:129.  (Note the
gold ten.fna contigs are CRISPR-enriched by selection; this is not a corpus-wide rate.)

Smoke test / validation:  PYTHONPATH=src .venv/bin/python -m vhd.crispr
Unit tests:               PYTHONPATH=src .venv/bin/python -m vhd.test_crispr
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "CrisprArray",
    "find_arrays",
    "arrays_within",
    "radius_sweep",
    "crispr_evidence",
    "score",
    "MIN_UNITS",
    "MIN_REPEAT",
    "MAX_REPEAT",
    "MIN_SPACER",
    "MAX_SPACER",
    "N6_RADIUS_BP",
    "L2_RADIUS_BP",
    "RADIUS_SWEEP_BP",
    "PROVENANCE",
]

# ---------------------------------------------------------------------------------------
# thresholds.  Every one of these is [UNDEFENDABLE] per MODULE_SPEC N6a/N6b/L2a/L2b:
# the paper operationalizes none of them.  They are constants, not literals in the body.
# ---------------------------------------------------------------------------------------

MIN_UNITS = 3           # N6b / L2b, verbatim ">= 3 repeat units"
MIN_REPEAT = 23         # N6b / L2b, verbatim "repeat 23-50 bp"
MAX_REPEAT = 50         # N6b / L2b

# Spacer bounds are NOT in the spec at all -- the spec's array definition constrains only
# the repeat.  Without a spacer floor a period-5 vrRNA tract satisfies "23-50 bp repeat"
# trivially, so a floor is structurally required.  minced's defaults are 26-50; these are
# deliberately wider (recall first, the guards below do the discriminating).
MIN_SPACER = 15
MAX_SPACER = 100

SEED_K = 11             # exact-match seed length; must be <= MIN_REPEAT
EXTEND_AGREE = 0.75     # plurality needed at a column to extend the repeat (minced uses 0.75)
MIN_UNIT_IDENTITY = 0.80        # per-unit ungapped identity to the repeat consensus
MAX_SPACER_SIMILARITY = 0.60    # max pairwise 7-mer-set similarity between spacers
MIN_PRIMITIVE_PERIOD = 12       # the vrRNA guard: consensus may not be a <12 bp tandem
PERIOD_MATCH_FRAC = 0.85        # what counts as "is periodic at period p"
MAX_SPAN_BASE_FRAC = 0.75       # composition floor: no single base may dominate a repeat
MAX_SEED_OCCURRENCES = 400      # skip pathological low-complexity seeds (perf guard)

# Search radii.  MODULE_SPEC N6a = 10 kb, L2a = 5 kb, both [UNDEFENDABLE]; §1.4 and §4.2
# both require the radius be reported AS A SWEEP.
N6_RADIUS_BP = 10_000
L2_RADIUS_BP = 5_000
RADIUS_SWEEP_BP = (0, 1_000, 2_000, 5_000, 10_000, 15_000, 25_000)

PROVENANCE: dict[str, str] = {
    "min_units": "UNDEFENDABLE (MODULE_SPEC N6b/L2b: '>= 3 repeat units')",
    "min_repeat": "UNDEFENDABLE (MODULE_SPEC N6b/L2b: 'repeat 23-50 bp')",
    "max_repeat": "UNDEFENDABLE (MODULE_SPEC N6b/L2b: 'repeat 23-50 bp')",
    "min_spacer": "UNDEFENDABLE (not in the spec at all; a floor is required to keep a "
                  "period-5 vrRNA tract from satisfying the repeat-length rule)",
    "max_spacer": "UNDEFENDABLE (not in the spec at all)",
    "seed_k": "UNDEFENDABLE (implementation detail; minced uses 8)",
    "extend_agree": "INHERITED (minced extendPreDefinedCRISPR uses 0.75)",
    "min_unit_identity": "UNDEFENDABLE",
    "max_spacer_similarity": "UNDEFENDABLE (minced's hasNonRepeatingSpacers uses 0.6)",
    "min_primitive_period": "UNDEFENDABLE (the vrRNA/CRISPR separation constant; vrRNA "
                            "units are ~5 bp so any value in 6..20 separates them)",
    "n6_radius_bp": "UNDEFENDABLE (MODULE_SPEC N6a = 10 kb; report as a sweep)",
    "l2_radius_bp": "UNDEFENDABLE (MODULE_SPEC L2a = 5 kb; report as a sweep)",
}

_ACGT = frozenset("ACGT")


# ---------------------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CrisprArray:
    """One CRISPR array.

    Coordinates are **1-based inclusive** and already include ``offset``.

    start, end        : first base of the first repeat .. last base of the last repeat
    strand            : strand the consensus as written was read from.  A tandem direct
                        repeat is strand-symmetric, so this is a bookkeeping field, not a
                        transcription claim (contrast vrRNA, MODULE_SPEC §3.4 strandedness).
    repeat_consensus  : plurality consensus over the units
    repeat_length     : len(repeat_consensus)
    n_units           : number of repeat units (>= min_units)
    unit_starts       : 1-based inclusive start of each unit, ascending
    spacers           : the n_units - 1 inter-repeat sequences, in order
    spacer_lengths    : their lengths
    mean_unit_identity: mean ungapped identity of the units to the consensus
    max_spacer_similarity : worst pairwise 7-mer-set similarity among the spacers
                        (the CRISPR/periodic-tract discriminator; low = CRISPR-like)
    consensus_primitive_period : smallest p <= MIN_PRIMITIVE_PERIOD at which the consensus
                        is >= PERIOD_MATCH_FRAC self-similar, or None if aperiodic there.
                        None for every accepted array by construction; the field exists so
                        a rejected-vrRNA case can be inspected.
    gc                : GC over ACGT bases of the array span (None if all-N).  BUILD_BRIEF
                        non-negotiable #1: every windowed number carries its own GC.
    provenance        : the threshold values this call was produced under.
    """

    start: int
    end: int
    strand: str
    repeat_consensus: str
    repeat_length: int
    n_units: int
    unit_starts: tuple[int, ...]
    spacers: tuple[str, ...]
    spacer_lengths: tuple[int, ...]
    mean_unit_identity: float
    max_spacer_similarity: float
    consensus_primitive_period: int | None
    gc: float | None
    provenance: dict[str, object] = field(default_factory=dict, compare=False)

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def to_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "strand": self.strand,
            "repeat_consensus": self.repeat_consensus,
            "repeat_length": self.repeat_length,
            "n_units": self.n_units,
            "unit_starts": list(self.unit_starts),
            "spacer_lengths": list(self.spacer_lengths),
            "mean_unit_identity": round(self.mean_unit_identity, 4),
            "max_spacer_similarity": round(self.max_spacer_similarity, 4),
            "gc": None if self.gc is None else round(self.gc, 4),
            "length": self.length,
        }


# ---------------------------------------------------------------------------------------
# small sequence helpers (no numpy, no biopython -- this module must stay import-cheap)
# ---------------------------------------------------------------------------------------


def _gc(seq: str) -> float | None:
    g = seq.count("G") + seq.count("C")
    denom = g + seq.count("A") + seq.count("T")
    return None if denom == 0 else g / denom


def _identity(a: str, b: str) -> float:
    """Ungapped identity over the overlapping prefix. 0.0 for empty input."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    same = sum(1 for i in range(n) if a[i] == b[i])
    return same / n


def _period_match_fraction(s: str, p: int) -> float:
    """Fraction of positions i with s[i] == s[i+p]. 0.0 if s is shorter than p+1."""
    n = len(s) - p
    if n <= 0:
        return 0.0
    return sum(1 for i in range(n) if s[i] == s[i + p]) / n


def _primitive_period(s: str, max_p: int, thresh: float = PERIOD_MATCH_FRAC) -> int | None:
    """Smallest p in 1..max_p at which ``s`` is >= ``thresh`` self-similar, else None.

    This is the vrRNA guard.  A YNNGG tract scores ~1.0 at p=5 (and at 10, 15, ...); a
    CRISPR repeat consensus scores at the composition baseline (~0.25-0.35) at every small
    p.  The test is deliberately approximate (a fraction, not exact equality) so that a
    degenerate vrRNA unit does not let a periodic tract through.
    """
    for p in range(1, max_p + 1):
        if _period_match_fraction(s, p) >= thresh:
            return p
    return None


def _kmer_set(s: str, k: int = 7) -> frozenset[str]:
    if len(s) < k:
        return frozenset({s})
    return frozenset(s[i : i + k] for i in range(len(s) - k + 1))


def _set_similarity(a: str, b: str, k: int = 7) -> float:
    """|A n B| / min(|A|,|B|) over k-mer sets. 1.0 for identical, ~0 for unrelated."""
    sa, sb = _kmer_set(a, k), _kmer_set(b, k)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def _consensus(units: Sequence[str]) -> str:
    """Column-wise plurality consensus. Ties broken by ACGTN order (deterministic)."""
    if not units:
        return ""
    L = min(len(u) for u in units)
    out = []
    for i in range(L):
        counts: dict[str, int] = {}
        for u in units:
            counts[u[i]] = counts.get(u[i], 0) + 1
        best = max(sorted(counts), key=lambda c: counts[c])
        out.append(best)
    return "".join(out)


# ---------------------------------------------------------------------------------------
# the finder
# ---------------------------------------------------------------------------------------


def _index_seeds(seq: str, k: int) -> dict[str, list[int]]:
    idx: dict[str, list[int]] = {}
    n = len(seq)
    for i in range(n - k + 1):
        kmer = seq[i : i + k]
        if "N" in kmer:
            continue
        idx.setdefault(kmer, []).append(i)
    return idx


def _chains(positions: Sequence[int], lo: int, hi: int, min_units: int) -> list[list[int]]:
    """Greedy nearest-successor chains whose successive gaps lie in [lo, hi]."""
    out: list[list[int]] = []
    used: set[int] = set()
    for a, p0 in enumerate(positions):
        if p0 in used:
            continue
        chain = [p0]
        j = a
        while True:
            last = positions[j]
            nxt = None
            for b in range(j + 1, len(positions)):
                d = positions[b] - last
                if d < lo:
                    continue
                if d > hi:
                    break
                nxt = b
                break
            if nxt is None:
                break
            chain.append(positions[nxt])
            j = nxt
        if len(chain) >= min_units:
            out.append(chain)
            used.update(chain)
    return out


def _extend(
    seq: str,
    starts: Sequence[int],
    seed_len: int,
    max_repeat: int,
    min_spacer: int,
) -> tuple[int, int]:
    """Grow the seed right then left by plurality vote. Returns (left_ext, right_ext)."""
    n = len(seq)
    gaps = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)]
    min_gap = min(gaps)

    def room(rep_len: int) -> bool:
        return rep_len <= max_repeat and (min_gap - rep_len) >= min_spacer

    right = 0
    while room(seed_len + right + 1):
        col = [seq[s + seed_len + right] for s in starts if s + seed_len + right < n]
        if len(col) < len(starts):
            break
        counts: dict[str, int] = {}
        for c in col:
            counts[c] = counts.get(c, 0) + 1
        base = max(sorted(counts), key=lambda c: counts[c])
        if base == "N" or counts[base] / len(col) < EXTEND_AGREE:
            break
        right += 1

    left = 0
    while room(seed_len + right + left + 1):
        col = [seq[s - left - 1] for s in starts if s - left - 1 >= 0]
        if len(col) < len(starts):
            break
        counts = {}
        for c in col:
            counts[c] = counts.get(c, 0) + 1
        base = max(sorted(counts), key=lambda c: counts[c])
        if base == "N" or counts[base] / len(col) < EXTEND_AGREE:
            break
        left += 1

    return left, right


def _extend_units(
    seq: str,
    starts: list[int],
    repeat_len: int,
    *,
    min_spacer: int,
    max_spacer: int,
    min_unit_identity: float,
    max_rounds: int = 40,
) -> list[int]:
    """Add flanking units that the *exact* seed match missed.

    The seed chain requires an exact ``seed_k``-mer shared by every unit, so a terminal
    unit carrying a few substitutions silently truncates the array -- measured on
    3300034782, where the exact-seed call stopped at 84,619 while minced's gold span runs
    to 84,922 over three further units at ~0.87 identity to the consensus.  This pass
    searches the period window on each side for a position whose ungapped identity to the
    running consensus clears ``min_unit_identity`` and admits it, re-deriving the consensus
    each round.  It can only grow the array, never shrink it.
    """
    n = len(seq)
    for _ in range(max_rounds):
        cons = _consensus([seq[s : s + repeat_len] for s in starts])
        grew = False

        lo_off = repeat_len + min_spacer
        hi_off = repeat_len + max_spacer
        best, best_id = None, min_unit_identity
        for off in range(lo_off, hi_off + 1):
            p = starts[0] - off
            if p < 0:
                break
            cand = seq[p : p + repeat_len]
            if len(cand) < repeat_len or "N" in cand:
                continue
            v = _identity(cand, cons)
            if v > best_id:
                best, best_id = p, v
        if best is not None:
            starts.insert(0, best)
            grew = True

        best, best_id = None, min_unit_identity
        for off in range(lo_off, hi_off + 1):
            p = starts[-1] + off
            if p + repeat_len > n:
                break
            cand = seq[p : p + repeat_len]
            if "N" in cand:
                continue
            v = _identity(cand, cons)
            if v > best_id:
                best, best_id = p, v
        if best is not None:
            starts.append(best)
            grew = True

        if not grew:
            break
    return starts


def _build(
    seq: str,
    starts0: Sequence[int],
    repeat_len: int,
    *,
    offset: int,
    strand: str,
    min_units: int,
    min_repeat: int,
    max_repeat: int,
    min_spacer: int,
    max_spacer: int,
    min_unit_identity: float,
    max_spacer_similarity: float,
    min_primitive_period: float,
) -> CrisprArray | None:
    """Verify a (starts, repeat_len) candidate and turn it into a CrisprArray, or reject."""
    if len(starts0) < min_units:
        return None
    if not (min_repeat <= repeat_len <= max_repeat):
        return None

    units = [seq[s : s + repeat_len] for s in starts0]
    if any(len(u) != repeat_len or "N" in u for u in units):
        return None

    spacers = [seq[starts0[i] + repeat_len : starts0[i + 1]] for i in range(len(starts0) - 1)]
    if any(not (min_spacer <= len(sp) <= max_spacer) for sp in spacers):
        return None
    if any("N" in sp for sp in spacers):
        return None

    cons = _consensus(units)
    idents = [_identity(u, cons) for u in units]
    if min(idents) < min_unit_identity:
        return None

    # composition floor -- a poly-A / (AT)n run is a low-complexity artifact, not an array
    if max(cons.count(b) for b in "ACGT") / len(cons) > MAX_SPAN_BASE_FRAC:
        return None

    # GUARD 1: the repeat consensus must not itself be a short tandem repeat (vrRNA).
    prim = _primitive_period(cons, int(min_primitive_period) - 1)
    if prim is not None:
        return None

    span0_lo = starts0[0]
    span0_hi = starts0[-1] + repeat_len - 1
    span = seq[span0_lo : span0_hi + 1]

    # GUARD 2: the whole span (repeats AND spacers) must not be short-periodic.
    if _primitive_period(span, int(min_primitive_period) - 1) is not None:
        return None

    # GUARD 3: spacers must be mutually dissimilar (captured protospacers, not more repeat).
    worst = 0.0
    for i in range(len(spacers)):
        for j in range(i + 1, len(spacers)):
            worst = max(worst, _set_similarity(spacers[i], spacers[j]))
    if worst > max_spacer_similarity:
        return None

    return CrisprArray(
        start=span0_lo + offset,
        end=span0_hi + offset,
        strand=strand,
        repeat_consensus=cons,
        repeat_length=repeat_len,
        n_units=len(starts0),
        unit_starts=tuple(s + offset for s in starts0),
        spacers=tuple(spacers),
        spacer_lengths=tuple(len(sp) for sp in spacers),
        mean_unit_identity=sum(idents) / len(idents),
        max_spacer_similarity=worst,
        consensus_primitive_period=None,
        gc=_gc(span),
        provenance={
            "min_units": min_units,
            "min_repeat": min_repeat,
            "max_repeat": max_repeat,
            "min_spacer": min_spacer,
            "max_spacer": max_spacer,
            "min_unit_identity": min_unit_identity,
            "max_spacer_similarity": max_spacer_similarity,
            "min_primitive_period": min_primitive_period,
            "tags": PROVENANCE,
        },
    )


def find_arrays(
    seq: str,
    *,
    offset: int = 1,
    min_units: int = MIN_UNITS,
    min_repeat: int = MIN_REPEAT,
    max_repeat: int = MAX_REPEAT,
    min_spacer: int = MIN_SPACER,
    max_spacer: int = MAX_SPACER,
    seed_k: int = SEED_K,
    min_unit_identity: float = MIN_UNIT_IDENTITY,
    max_spacer_similarity: float = MAX_SPACER_SIMILARITY,
    min_primitive_period: int = MIN_PRIMITIVE_PERIOD,
    strand: str = "+",
) -> list[CrisprArray]:
    """Find tandem direct repeats matching the N6b/L2b CRISPR-array definition.

    Parameters
    ----------
    seq
        Sequence to scan.  Should be normalized (uppercase ACGTN); this function
        uppercases and maps everything outside ACGT to N defensively so it is safe to call
        on a raw slice.
    offset
        1-based contig coordinate of ``seq[0]``.  Returned coordinates are 1-based
        inclusive **contig** coordinates.
    min_units, min_repeat, max_repeat
        The spec's array definition (N6b/L2b).  All [UNDEFENDABLE].

    Returns
    -------
    Arrays sorted by start, non-overlapping (best-first resolution on overlap).
    An empty list is a *measured* negative -- this function never raises on ordinary input.

    Notes
    -----
    Does **not** fire on vrRNA arrays: see the three guards in the module docstring.
    """
    if seed_k > min_repeat:
        raise ValueError(f"seed_k={seed_k} must be <= min_repeat={min_repeat}")
    if min_repeat > max_repeat:
        raise ValueError("min_repeat > max_repeat")
    if min_units < 2:
        raise ValueError("min_units must be >= 2")

    s = "".join(c if c in _ACGT else "N" for c in seq.upper().replace("U", "T"))
    if len(s) < min_units * (min_repeat + min_spacer):
        return []

    lo = min_repeat + min_spacer
    hi = max_repeat + max_spacer

    idx = _index_seeds(s, seed_k)
    candidates: list[CrisprArray] = []
    seen: set[tuple[int, int, int]] = set()

    for kmer, positions in idx.items():
        if len(positions) < min_units or len(positions) > MAX_SEED_OCCURRENCES:
            continue
        # A seed that is itself short-periodic can only anchor a periodic tract.  The cap
        # tracks min_primitive_period so that relaxing the guard actually relaxes it --
        # otherwise this pre-filter silently makes the guard un-ablatable and the vrRNA
        # negative results untestable (caught by test_the_guards_are_what_reject_...).
        if _primitive_period(kmer, min(5, int(min_primitive_period) - 1)) is not None:
            continue
        for chain in _chains(positions, lo, hi, min_units):
            left, right = _extend(s, chain, seed_k, max_repeat, min_spacer)
            starts0 = [p - left for p in chain]
            if starts0[0] < 0:
                continue
            rep_len = seed_k + left + right
            if min_repeat <= rep_len <= max_repeat:
                starts0 = _extend_units(
                    s,
                    starts0,
                    rep_len,
                    min_spacer=min_spacer,
                    max_spacer=max_spacer,
                    min_unit_identity=min_unit_identity,
                )
            key = (starts0[0], starts0[-1], rep_len)
            if key in seen:
                continue
            seen.add(key)
            arr = _build(
                s,
                starts0,
                rep_len,
                offset=offset,
                strand=strand,
                min_units=min_units,
                min_repeat=min_repeat,
                max_repeat=max_repeat,
                min_spacer=min_spacer,
                max_spacer=max_spacer,
                min_unit_identity=min_unit_identity,
                max_spacer_similarity=max_spacer_similarity,
                min_primitive_period=min_primitive_period,
            )
            if arr is not None:
                candidates.append(arr)

    # dedupe: best-first (most units, then longest repeat, then longest span), drop any
    # candidate overlapping an already-accepted one.
    candidates.sort(key=lambda a: (-a.n_units, -a.repeat_length, -a.length, a.start))
    accepted: list[CrisprArray] = []
    for c in candidates:
        if any(not (c.end < a.start or c.start > a.end) for a in accepted):
            continue
        accepted.append(c)
    accepted.sort(key=lambda a: (a.start, a.end))
    return accepted


def arrays_within(
    arrays: Iterable[CrisprArray], start: int, end: int, radius_bp: int
) -> list[CrisprArray]:
    """Arrays whose span intersects ``[start - radius_bp, end + radius_bp]``.

    ``start``/``end`` are 1-based inclusive, in the same frame as the arrays.  This is the
    N6 (radius 10 kb) / L2 (radius 5 kb) proximity test.  The radius is [UNDEFENDABLE];
    callers should report :func:`radius_sweep` alongside any single-radius verdict.
    """
    if end < start:
        start, end = end, start
    lo = start - radius_bp
    hi = end + radius_bp
    return [a for a in arrays if not (a.end < lo or a.start > hi)]


def radius_sweep(
    arrays: Iterable[CrisprArray],
    start: int,
    end: int,
    radii: Sequence[int] = RADIUS_SWEEP_BP,
) -> dict[int, int]:
    """{radius_bp: n_arrays_within}.  MODULE_SPEC §1.4/§4.2: report the radius as a sweep."""
    arrays = list(arrays)
    return {r: len(arrays_within(arrays, start, end, r)) for r in radii}


def crispr_evidence(
    arrays: Iterable[CrisprArray],
    start: int,
    end: int,
    *,
    gc: float | None,
    n6_radius_bp: int = N6_RADIUS_BP,
    l2_radius_bp: int = L2_RADIUS_BP,
    radii: Sequence[int] = RADIUS_SWEEP_BP,
) -> dict:
    """Build the evidence sub-dict for a candidate span. **This is the integration point.**

    ``locus.py:1265`` already reads ``evidence['crispr_array_within_5kb']`` and no module
    ever wrote it, so ``crispr_exception`` was False on every locus ever emitted
    (LOOP1_FINDINGS CRITICAL #1).  Merging this dict into a ComponentCall's evidence
    satisfies that consumer without changing its code, and the extra keys let vipr report
    N6 as OBSERVED instead of UNEVALUATED.

    ``gc`` is required and passed through because `vhd.types` requires every evidence dict
    to carry the per-window GC; pass the GC of the window the call was made on, never the
    contig GC.
    """
    arrays = list(arrays)
    within_l2 = arrays_within(arrays, start, end, l2_radius_bp)
    within_n6 = arrays_within(arrays, start, end, n6_radius_bp)
    return {
        "gc": gc,
        "crispr_array_within_5kb": bool(within_l2),          # locus.py L2 consumer
        "crispr_array_within_10kb": bool(within_n6),         # vipr.py N6 consumer
        "crispr_n6_status": "OBSERVED",                      # no longer UNEVALUATED
        "crispr_n6_radius_bp": n6_radius_bp,
        "crispr_l2_radius_bp": l2_radius_bp,
        "crispr_n_arrays_in_scope": len(within_n6),
        "crispr_arrays": [a.to_dict() for a in within_n6],
        "crispr_radius_sweep": {str(r): v for r, v in radius_sweep(arrays, start, end, radii).items()},
        "crispr_detector": "vhd.crispr (pure-Python; minced absent, MODULE_SPEC 1.2)",
        "crispr_provenance": PROVENANCE,
    }


def score(seq: str, *, offset: int = 1, **kw) -> list[CrisprArray]:
    """Repo-convention entry point (BUILD_BRIEF 'Code conventions'). Alias of find_arrays."""
    return find_arrays(seq, offset=offset, **kw)


# ---------------------------------------------------------------------------------------
# __main__ smoke test
# ---------------------------------------------------------------------------------------


def _smoke() -> int:
    from . import seqio

    root = Path(__file__).resolve().parents[2]
    out: dict[str, object] = {"thresholds": {k: v for k, v in PROVENANCE.items()}}

    ten = seqio.read_fasta_dict(root / "data/raw/ten.fna")
    per_contig = {}
    for cid, rec in ten.items():
        arrs = find_arrays(rec.seq)
        per_contig[cid.split("|")[1]] = [a.to_dict() for a in arrs]
        print(f"{cid.split('|')[1]:>12}  len={rec.length:>7}  arrays={len(arrs)}")
        for a in arrs:
            print(
                f"               {a.start}-{a.end} n_units={a.n_units} "
                f"rep={a.repeat_length} gc={a.gc:.3f} spsim={a.max_spacer_similarity:.2f}"
            )
    out["ten_fna"] = per_contig

    phi = seqio.read_fasta_dict(root / "data/raw/testgenomes/phiSUSP1_NC_028808.2.fna")
    rec = next(iter(phi.values()))
    # The bare 60-80 bp arrays are shorter than min_units*(min_repeat+min_spacer) and would
    # return [] for trivial reasons, so the negative control is run IN CONTEXT: +/-3 kb, both
    # strands, and over the whole 90,743 bp genome.
    whole = find_arrays(rec.seq)
    for name, (s, e) in {"vrRNA-A": (27890, 27969), "vrRNA-B": (29170, 29229)}.items():
        lo, hi = s - 3000, e + 3000
        sub = rec.subseq(lo, hi)
        fwd = find_arrays(sub, offset=lo)
        rev = find_arrays(seqio.revcomp(sub), offset=1)
        on_array = [a for a in fwd if not (a.end < s or a.start > e)]
        genome_hits = [a for a in whole if not (a.end < s or a.start > e)]
        print(
            f"phiSUSP1 {name} {s}-{e} +/-3kb: fwd={len(fwd)} rev={len(rev)} "
            f"overlapping_the_array={len(on_array)} whole_genome_overlaps={len(genome_hits)}"
            "   (all must be 0)"
        )
        out[f"phiSUSP1_{name}"] = {
            "fwd_3kb": len(fwd),
            "rev_3kb": len(rev),
            "overlapping_array": len(on_array),
            "whole_genome_overlaps": len(genome_hits),
        }
    print(f"phiSUSP1 whole genome ({rec.length} bp): {len(whole)} crispr arrays")
    out["phiSUSP1_whole_genome_arrays"] = len(whole)

    dest = root / "reports" / "crispr_smoke.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(_smoke())
