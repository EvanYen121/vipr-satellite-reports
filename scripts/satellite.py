"""Anchor-free vrRNA locus detector.

`find_vrrna_loci(seq)` finds vrRNA (viprRNA) loci **without any `vipr` gene, protein
profile, or gene-neighbourhood anchor**.  That is the whole point: the three known
satellite-carrying *E. coli* genomes have 0 `vipr` hits across 13,236 ORFs, so every
vipr-anchored method is blind to satellite-borne vrRNAs by construction.

The composite signature
-----------------------
1. **Period-5 array.**  A *unit* is 5 bp with a pyrimidine (Y = C/T) at position 1 and
   G at position 5 -- the `YNNGG` / `YNNNG` spec of `docs/SATELLITE_HUNT_BRIEF.md` §2.
   An *array* is a maximal run of consecutive in-frame units.  Both strands are scanned
   by literally reverse-complementing (revcomp(YNNNG) = CNNNR, so a plus-only scan loses
   half of all arrays).  `bridge=1` lets a single isolated non-conforming unit that is
   flanked by conforming units not break the run (`n_units` still counts only conforming
   units); this is what recovers the annotated 80 bp extent of phiSUSP1 27,890.

   The array **alone is useless**: the published `x>=4` criterion produces 563 loci/Mb of
   real *E. coli* and 580/Mb in its own dinucleotide shuffle (`reports/vrrna_floor`).

2. **The conserved `vipr tail`.**  A 32 bp element abutting the array's 3' end *on the
   array's own strand*.  Three families are known and all three are hairpins in the same
   register -- they conserve structure and an AT-rich loop, not stem sequence:

       fam1  GTGGATGGTAGTAGCCACATTAAAAATCTACC   stem cols  7-11 / 28-32  (5 bp)
       fam2  AAGGATGGCAGTAGCCTTATAAAAAATCTGCC   stem cols  7-11 / 28-32  (5 bp)
       fam3  GTAGTTAGTCTCAGCTACATTAAAATGAGACT   stem cols  7-13 / 26-32  (7 bp)

   fam3 is not in the brief; it is what sits under phiSUSP1 27,890 and it is required to
   reach 3/3 ground-truth recovery (`reports/vrrna_floor/README.md` §5).

3. **Geometry.**  The tail 32-mer must start within `[-5, +40]` bp of the array's 3' end,
   on the array's own strand.  In both cases where the tail position is annotated the gap
   is exactly 0.

Additional features that are *reported but not required* (their measured contribution is
in `reports/satellite_detector/README.md`):

* `stem_bp` -- complementary base pairs in the tail hairpin stem, in either register.
* `downstream_hairpin` -- the `GGACTCC ... GGAGTCC` inverted repeat that follows the tail
  in `NZ_CP053245`, `AP026754` and *E. albertii* `GCF_000759775.1`.
* `in_satellite` -- whether the locus falls inside a `CAATGACCCTTGA`-bounded element
  (the serine-integrase crossover core of the *yciI*/*tonB* satellites; see
  `reports/satellite_structure/`).  Optional third axis, off by default.

Guide output
------------
Every call carries the NN guide series in the **validated** convention, so a hit can be
pushed straight into a target search with the frame-reduce matcher:

    NN = positions 2-3 of each unit, read 5'->3' on the array's own strand.

The periodic target pattern is `.NN.NN.NN...` (skip base at codon position 1, the NN
matched directly at positions 2-3).  Reproduced end-to-end here against the lab's own
`viprRNA_hit` annotations:

    phiSUSP1 27,619-27,683(-)  ->  NZ_CP053245 satellite 17,765-17,796   11/11 NN
    phiSUSP1 29,170-29,239(-)  ->  NZ_CP012379 satellite 10,644-10,672   10/10 NN
    phiSUSP1 27,890-27,949(-)  ->  NZ_CP012379 satellite 12,098-12,126   10/10 NN

`guide_reduced` is the codon-frame-reduced fixed string (`"".join(nn)`) that `grep -F`
matches after `reduce` drops the skip base; `guide_pattern` is the equivalent regex.

Scoring
-------
`score = array_llr + tail_llr`, both log2 likelihood ratios:

    array_llr = n_units * log2(p_unit_model / p_unit_bg(gc)),  p_unit_model = 0.95
    p_unit_bg(gc) = P(Y) * P(G) = 0.5 * gc/2 = gc/4      (GC-corrected by construction)
    tail_llr  = m * log2(0.90/0.25) + (32-m) * log2(0.0333/0.25),  m = matches to the
                best-matching family consensus

The score is a *ranking* statistic.  The false-positive rate that is quoted anywhere is
the rate of the **calling rule** (`min_units`, `max_tail_hamming`, `tail_window`),
measured on composition-matched negatives and stratified by GC -- see
`reports/satellite_detector/README.md`.

Default calling rule and its measured cost
------------------------------------------
`min_units=8`, `max_tail_hamming=8`, `tail_window=(-5, 40)`:
0 false positives in 19.3 Mb of real *E. coli* and 0 in 3,550 Mb of Enterobacteriaceae
(`reports/vrrna_floor`), 3/3 ground-truth arrays recovered.

This module owns no other file in `src/vhd/`; it is self-contained (numpy only).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "TAIL_FAMILIES",
    "VrrnaLocus",
    "find_vrrna_loci",
    "find_arrays",
    "scan_arrays_both_strands",
    "tail_hits",
    "nn_series_of",
    "dinuc_shuffle",
    "read_fasta",
    "revcomp",
    "ATT_CORE",
    "find_att_elements",
]

# --------------------------------------------------------------------------- alphabet
CODE = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    CODE[ord(_c)] = _i
    CODE[ord(_c.lower())] = _i
COMP_CODE = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
_COMP_TT = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def encode(s: str) -> np.ndarray:
    return CODE[np.frombuffer(s.encode(), dtype=np.uint8)]


def decode(a: np.ndarray) -> str:
    return "".join("ACGTN"[int(x)] for x in a)


def revcomp(s: str) -> str:
    return s.translate(_COMP_TT)[::-1]


def revcomp_codes(a: np.ndarray) -> np.ndarray:
    return COMP_CODE[a[::-1]]


def read_fasta(path: str) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    name: Optional[str] = None
    buf: List[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(buf)
                name = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
    if name is not None:
        seqs[name] = "".join(buf)
    return seqs


# ----------------------------------------------------------------------- tail model
# Consensus 32-mers.  fam1/fam2 from SATELLITE_HUNT_BRIEF.md §4 (fam2 realigned with the
# single leading gap filled from the phage set); fam3 from reports/vrrna_floor/ §5.
TAIL_FAMILIES: List[Dict[str, object]] = [
    {
        "name": "fam1",
        "consensus": "GTGGATGGTAGTAGCCACATTAAAAATCTACC",
        "stem": (6, 11, 27, 32),  # 0-based half-open: 5' arm, 3' arm
        "source": "satellite NZ_CP053245 8,461-8,500(-); phiSUSP1 29,170; AP026754",
    },
    {
        "name": "fam2",
        "consensus": "AAGGATGGCAGTAGCCTTATAAAAAATCTGCC",
        "stem": (6, 11, 27, 32),
        "source": "phiSUSP1 27,619",
    },
    {
        "name": "fam3",
        "consensus": "GTAGTTAGTCTCAGCTACATTAAAATGAGACT",
        "stem": (6, 13, 25, 32),
        "source": "phiSUSP1 27,890 + >=6 further Escherichia phages",
    },
]
TAIL_W = 32

# `GGACTCC ... GGAGTCC` inverted repeat seen ~5-30 bp 3' of the fam1 tail.
DOWNSTREAM_IR = ("GGACTCC", "GGAGTCC")

# serine-integrase crossover core bounding the yciI/tonB satellites
ATT_CORE = "CAATGACCCTTGA"

_P_TAIL_MATCH = 0.90
_P_UNIT_MODEL = 0.95
_LO_MATCH = math.log2(_P_TAIL_MATCH / 0.25)
_LO_MISS = math.log2(((1.0 - _P_TAIL_MATCH) / 3.0) / 0.25)

_PWM_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "reports",
    "tail_motif",
    "tail_pwm.json",
)
_PWM_CACHE: Dict[str, Optional[np.ndarray]] = {}


def _tail_pwm() -> Optional[np.ndarray]:
    """log-odds matrix (4, 32) of the 10-instance census tail PWM, or None."""
    if "m" not in _PWM_CACHE:
        m = None
        try:
            with open(_PWM_PATH) as fh:
                d = json.load(fh)
            if int(d.get("width", 0)) == TAIL_W:
                m = np.asarray(d["log_odds"], dtype=np.float32).T  # (4, W)
        except Exception:
            m = None
        _PWM_CACHE["m"] = m
    return _PWM_CACHE["m"]


_FAM_CODES = [encode(f["consensus"]) for f in TAIL_FAMILIES]


def tail_hits(window: str) -> Dict[str, object]:
    """Best family match for a single 32-mer.  Returns hamming/family/identity/stem_bp."""
    w = window.upper()
    if len(w) != TAIL_W:
        return {"family": None, "hamming": TAIL_W, "matches": 0, "stem_bp": 0}
    c = encode(w)
    best = (TAIL_W, None)
    for f, fc in zip(TAIL_FAMILIES, _FAM_CODES):
        h = int(np.sum((c != fc) | (c == 4)))
        if h < best[0]:
            best = (h, f)
    fam = best[1]
    stem_bp = _stem_bp(w)
    return {
        "family": fam["name"] if fam else None,
        "hamming": best[0],
        "matches": TAIL_W - best[0],
        "stem_bp": stem_bp,
    }


def _stem_bp(w: str) -> int:
    """Max complementary base pairs over the two known hairpin registers."""
    best = 0
    for a0, a1, b0, b1 in ((6, 11, 27, 32), (6, 13, 25, 32)):
        arm5 = w[a0:a1]
        arm3 = w[b0:b1]
        if len(arm5) != len(arm3):
            continue
        rc3 = revcomp(arm3)
        best = max(best, sum(1 for x, y in zip(arm5, rc3) if x == y and x in "ACGT"))
    return best


def _pwm_bits(w: str) -> Optional[float]:
    m = _tail_pwm()
    if m is None or len(w) != TAIL_W:
        return None
    c = encode(w)
    if np.any(c == 4):
        return None
    return float(sum(m[int(c[j]), j] for j in range(TAIL_W)))


# --------------------------------------------------------------------------- arrays
def _unit_ok(a: np.ndarray) -> np.ndarray:
    L = len(a)
    if L < 5:
        return np.zeros(0, dtype=bool)
    isY = (a == 1) | (a == 3)
    isG = a == 2
    return isY[: L - 4] & isG[4:]


def _runs_true(v: np.ndarray) -> List[Tuple[int, int]]:
    if v.size == 0:
        return []
    d = np.diff(np.concatenate(([0], v.view(np.int8), [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), (ends - starts).tolist()))


def find_arrays(a: np.ndarray, min_units: int = 8, bridge: int = 0) -> List[dict]:
    """Maximal in-frame period-5 arrays on an already-oriented code array.

    Returns dicts with 0-based half-open [start, end) coordinates in `a`.
    """
    ok = _unit_ok(a)
    out = []
    for f in range(5):
        v = ok[f::5]
        if v.size == 0:
            continue
        if bridge:
            vb = v.copy()
            if v.size > 2:
                iso = (~v[1:-1]) & v[:-2] & v[2:]
                vb[1:-1] |= iso
        else:
            vb = v
        for j, n in _runs_true(vb):
            nconf = int(v[j : j + n].sum())
            if nconf < min_units:
                continue
            out.append(
                dict(
                    start=f + 5 * j,
                    end=f + 5 * (j + n - 1) + 5,
                    n_units=nconf,
                    span_units=n,
                    frame=f,
                )
            )
    out.sort(key=lambda d: d["start"])
    return out


def scan_arrays_both_strands(a: np.ndarray, min_units: int = 8, bridge: int = 0) -> List[dict]:
    """Arrays on both strands; coordinates on the plus strand, 0-based half-open."""
    L = len(a)
    res = [dict(d, strand="+") for d in find_arrays(a, min_units, bridge)]
    rc = revcomp_codes(a)
    for d in find_arrays(rc, min_units, bridge):
        res.append(
            dict(
                start=L - d["end"],
                end=L - d["start"],
                n_units=d["n_units"],
                span_units=d["span_units"],
                frame=d["frame"],
                strand="-",
                rc_start=d["start"],
                rc_end=d["end"],
            )
        )
    res.sort(key=lambda d: (d["start"], d["end"]))
    return res


def nn_series_of(array_seq: str) -> List[str]:
    """NN guide dinucleotides: positions 2-3 of each 5 bp unit, 5'->3' on the array's
    own strand.  Validated convention -- see module docstring."""
    s = array_seq.upper()
    return [s[i + 1 : i + 3] for i in range(0, len(s) - 4, 5)]


# ------------------------------------------------------------------------ result type
@dataclass
class VrrnaLocus:
    seq_id: str
    start: int  # 1-based inclusive, plus strand
    end: int  # 1-based inclusive, plus strand
    strand: str
    n_units: int
    span_units: int
    frame: int
    array_seq: str  # on the array's own strand
    units: List[str]
    nn_series: List[str]
    guide_pattern: str  # regex, skip base at codon position 1
    guide_reduced: str  # frame-reduced fixed string for grep -F
    tail_seq: Optional[str]
    tail_start: Optional[int]  # 1-based inclusive, plus strand
    tail_end: Optional[int]
    tail_family: Optional[str]
    tail_hamming: int
    tail_matches: int
    tail_pwm_bits: Optional[float]
    tail_gap: Optional[int]  # bp between array 3' end and tail 5' start, own strand
    stem_bp: int
    downstream_hairpin: bool
    local_gc: float
    array_llr: float
    tail_llr: float
    score: float
    passes: bool
    in_satellite: Optional[bool] = None
    notes: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------- the detector
def _local_gc(a: np.ndarray, s: int, e: int, win: int = 1000) -> float:
    lo = max(0, (s + e) // 2 - win // 2)
    hi = min(len(a), lo + win)
    sub = a[lo:hi]
    good = sub < 4
    n = int(good.sum())
    if n == 0:
        return 0.5
    return float(np.sum((sub == 1) | (sub == 2)) / n)


_FAM_MAT = np.stack(_FAM_CODES)  # (nfam, 32)


def _best_tail(a: np.ndarray, s_str: str, e: int, g0: int, g1: int):
    """Best-matching tail 32-mer for an array whose 3' end is at offset `e`.

    Scans offsets g in [g0, g1] vectorised; ties broken by |g| (gap 0 preferred).
    Returns (ts, window_str, hamming, family_name, gap) or None.
    """
    L = len(a)
    lo = max(0, e + g0)
    hi = min(L, e + g1 + TAIL_W)
    n = hi - lo - TAIL_W + 1
    if n <= 0:
        return None
    # (n, 32) matrix of candidate windows
    idx = np.arange(n)[:, None] + np.arange(TAIL_W)[None, :]
    win = a[lo + idx]
    # hamming to each family, N counts as mismatch
    ham = np.empty((len(_FAM_MAT), n), dtype=np.int32)
    for k in range(len(_FAM_MAT)):
        ham[k] = np.sum((win != _FAM_MAT[k][None, :]) | (win == 4), axis=1)
    fam_idx = np.argmin(ham, axis=0)
    best_h = ham[fam_idx, np.arange(n)]
    gaps = np.abs(lo + np.arange(n) - e)
    order = np.lexsort((gaps, best_h))
    j = int(order[0])
    ts = lo + j
    return ts, s_str[ts : ts + TAIL_W], int(best_h[j]), TAIL_FAMILIES[int(fam_idx[j])]["name"], ts - e


def _scan_oriented(
    a: np.ndarray,
    s_str: str,
    min_units: int,
    bridge: int,
    tail_window: Tuple[int, int],
    max_tail_hamming: int,
) -> List[dict]:
    """Array + tail on one already-oriented sequence.  Coords are in that orientation."""
    out = []
    g0, g1 = tail_window
    for d in find_arrays(a, min_units, bridge):
        e = d["end"]  # 0-based half-open end == array 3' end on this strand
        best = _best_tail(a, s_str, e, g0, g1)
        rec = dict(d)
        if best is None:
            rec.update(
                tail_start=None, tail_seq=None, tail_hamming=TAIL_W, tail_matches=0,
                tail_family=None, tail_gap=None, stem_bp=0,
            )
        else:
            ts, w, h, fam, g = best
            rec.update(
                tail_start=ts,
                tail_seq=w,
                tail_hamming=h,
                tail_matches=TAIL_W - h,
                tail_family=fam,
                tail_gap=g,
                stem_bp=_stem_bp(w),
            )
        rec["downstream_hairpin"] = False
        if rec["tail_start"] is not None:
            ds = s_str[rec["tail_start"] + TAIL_W : rec["tail_start"] + TAIL_W + 60]
            rec["downstream_hairpin"] = (DOWNSTREAM_IR[0] in ds) and (DOWNSTREAM_IR[1] in ds)
        rec["passes"] = rec["tail_hamming"] <= max_tail_hamming
        out.append(rec)
    return out


def find_vrrna_loci(
    seq: str,
    seq_id: str = "seq",
    min_units: int = 8,
    bridge: int = 0,
    max_tail_hamming: int = 8,
    tail_window: Tuple[int, int] = (-5, 40),
    require_tail: bool = True,
    satellite_context: bool = False,
) -> List[VrrnaLocus]:
    """Find vrRNA loci in `seq` with **no vipr anchor**.

    Parameters
    ----------
    seq : plain nucleotide string (case-insensitive, non-ACGT tolerated).
    min_units : minimum conforming period-5 units.  Default 8 (the operating point with
        0 measured FP in 3,550 Mb of Enterobacteriaceae; 12 is the sensitivity ceiling
        set by phiSUSP1 27,890).
    bridge : 1 allows one isolated non-conforming unit inside a run.
    max_tail_hamming : maximum Hamming distance from the best-matching tail family
        consensus.  8 = 75% identity over 32 bp.
    tail_window : (min, max) offset of the tail 5' start relative to the array 3' end,
        on the array's own strand.  Known tails sit at gap 0.
    require_tail : if False, arrays without a qualifying tail are returned too (with
        `passes=False`); useful for measuring what the tail buys.
    satellite_context : also test whether each locus falls inside a `CAATGACCCTTGA`-
        bounded element and set `in_satellite`.  Off by default -- it is a third,
        independent axis, not part of the calling rule.

    Returns
    -------
    list of `VrrnaLocus`, sorted by descending `score`.  Coordinates are **1-based
    inclusive on the plus strand of `seq`**.

    Note: calls are per strand x frame, exactly as the false-positive rates in
    `reports/satellite_detector/README.md` were measured.  Two calls can overlap when a
    long run in one frame is shadowed by a shorter run in another; collapse them yourself
    if you need distinct genomic loci rather than calls.
    """
    s = seq.upper()
    a = encode(s)
    L = len(a)
    rc_s = revcomp(s)
    rc_a = revcomp_codes(a)

    recs: List[Tuple[dict, str]] = []
    for d in _scan_oriented(a, s, min_units, bridge, tail_window, max_tail_hamming):
        recs.append((d, "+"))
    for d in _scan_oriented(rc_a, rc_s, min_units, bridge, tail_window, max_tail_hamming):
        recs.append((d, "-"))

    elements = find_att_elements(s) if satellite_context else None

    loci: List[VrrnaLocus] = []
    for d, strand in recs:
        if require_tail and not d["passes"]:
            continue
        if strand == "+":
            p_start, p_end = d["start"], d["end"]
            arr = s[d["start"] : d["end"]]
            if d["tail_start"] is not None:
                t_start, t_end = d["tail_start"], d["tail_start"] + TAIL_W
            else:
                t_start = t_end = None
        else:
            p_start, p_end = L - d["end"], L - d["start"]
            arr = rc_s[d["start"] : d["end"]]
            if d["tail_start"] is not None:
                t_start, t_end = L - (d["tail_start"] + TAIL_W), L - d["tail_start"]
            else:
                t_start = t_end = None

        nn = nn_series_of(arr)
        units = [arr[i : i + 5] for i in range(0, len(arr) - 4, 5)]
        gc = _local_gc(a, p_start, p_end)
        p_bg = max(min(gc / 4.0, 0.24), 1e-3)
        array_llr = d["n_units"] * math.log2(_P_UNIT_MODEL / p_bg)
        m = d["tail_matches"]
        tail_llr = m * _LO_MATCH + (TAIL_W - m) * _LO_MISS

        in_sat = None
        if elements is not None:
            in_sat = any(es <= p_start and p_end <= ee for es, ee in elements)

        loci.append(
            VrrnaLocus(
                seq_id=seq_id,
                start=p_start + 1,
                end=p_end,
                strand=strand,
                n_units=d["n_units"],
                span_units=d["span_units"],
                frame=d["frame"],
                array_seq=arr,
                units=units,
                nn_series=nn,
                guide_pattern="".join("." + x for x in nn),
                guide_reduced="".join(nn),
                tail_seq=d["tail_seq"],
                tail_start=(t_start + 1) if t_start is not None else None,
                tail_end=t_end,
                tail_family=d["tail_family"],
                tail_hamming=d["tail_hamming"],
                tail_matches=m,
                tail_pwm_bits=_pwm_bits(d["tail_seq"]) if d["tail_seq"] else None,
                tail_gap=d["tail_gap"],
                stem_bp=d["stem_bp"],
                downstream_hairpin=bool(d["downstream_hairpin"]),
                local_gc=round(gc, 4),
                array_llr=round(array_llr, 2),
                tail_llr=round(tail_llr, 2),
                score=round(array_llr + tail_llr, 2),
                passes=bool(d["passes"]),
                in_satellite=in_sat,
            )
        )

    loci.sort(key=lambda x: (-x.score, x.start))
    return loci


# ------------------------------------------------------- optional satellite context
def find_att_elements(
    seq: str, min_len: int = 4000, max_len: int = 30000, core: str = ATT_CORE
) -> List[Tuple[int, int]]:
    """Elements bounded by two same-strand copies of the att crossover core.

    Returns 0-based half-open (start, end) spans.  From `reports/satellite_structure/`:
    18/18 precision and 19/20 sensitivity on 600 complete *E. coli* genomes, 0 false
    candidates in ~275 Mb of composition-matched negatives.
    """
    out: List[Tuple[int, int]] = []
    s = seq.upper()
    for c in (core, revcomp(core)):
        pos = []
        i = s.find(c)
        while i != -1:
            pos.append(i)
            i = s.find(c, i + 1)
        for x, y in zip(pos, pos[1:]):
            if min_len <= (y + len(c) - x) <= max_len:
                out.append((x, y + len(c)))
    return sorted(set(out))


# --------------------------------------------------------------------- shuffle (null)
def dinuc_shuffle(codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Altschul-Erikson dinucleotide-preserving shuffle (exact mono- and di-counts)."""
    n = len(codes)
    if n < 4:
        return codes.copy()
    succ: List[List[int]] = [[] for _ in range(4)]
    for u, v in zip(codes[:-1], codes[1:]):
        succ[u].append(int(v))
    last = int(codes[-1])
    first = int(codes[0])
    for _ in range(1000):
        lastedge: Dict[int, int] = {}
        ok = True
        for u in range(4):
            if u == last or not succ[u]:
                continue
            lastedge[u] = succ[u][rng.integers(len(succ[u]))]
        for u in range(4):
            if u == last or not succ[u]:
                continue
            seen, cur = set(), u
            while cur != last:
                if cur in seen or cur not in lastedge:
                    ok = False
                    break
                seen.add(cur)
                cur = lastedge[cur]
            if not ok:
                break
        if ok:
            break
    else:
        raise RuntimeError("could not find connected last-edge set")
    new = []
    for u in range(4):
        lst = succ[u][:]
        if u in lastedge:
            lst.remove(lastedge[u])
        rng.shuffle(lst)
        if u in lastedge:
            lst.append(lastedge[u])
        new.append(lst)
    ptr = [0, 0, 0, 0]
    out = np.empty(n, dtype=np.uint8)
    out[0] = first
    cur = first
    for i in range(1, n):
        nxt = new[cur][ptr[cur]]
        ptr[cur] += 1
        out[i] = nxt
        cur = nxt
    return out


def windowed_dinuc_shuffle(
    codes: np.ndarray, rng: np.random.Generator, win: int = 10000
) -> np.ndarray:
    """Dinucleotide shuffle inside consecutive `win`-bp windows (preserves local GC)."""
    out = codes.copy()
    for s in range(0, len(codes), win):
        e = min(s + win, len(codes))
        blk = out[s:e]
        good = blk < 4
        if int(good.sum()) < 10:
            continue
        blk[good] = dinuc_shuffle(blk[good], rng)
        out[s:e] = blk
    return out


# ---------------------------------------------------------------------------- CLI
def _main(argv: Sequence[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="anchor-free vrRNA locus detector")
    ap.add_argument("fasta", nargs="+")
    ap.add_argument("--min-units", type=int, default=8)
    ap.add_argument("--bridge", type=int, default=0)
    ap.add_argument("--max-tail-hamming", type=int, default=8)
    ap.add_argument("--no-require-tail", action="store_true")
    ap.add_argument("--satellite-context", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    allloci = []
    for path in args.fasta:
        for name, seq in read_fasta(path).items():
            allloci += [
                l
                for l in find_vrrna_loci(
                    seq,
                    seq_id=name,
                    min_units=args.min_units,
                    bridge=args.bridge,
                    max_tail_hamming=args.max_tail_hamming,
                    require_tail=not args.no_require_tail,
                    satellite_context=args.satellite_context,
                )
            ]
    allloci.sort(key=lambda x: -x.score)
    if args.json:
        print(json.dumps([l.as_dict() for l in allloci], indent=1))
    else:
        for l in allloci:
            print(
                f"{l.seq_id}\t{l.start}-{l.end}({l.strand})\t{l.n_units}u\t"
                f"score={l.score}\ttail={l.tail_family}/h{l.tail_hamming}/gap{l.tail_gap}"
                f"\tstem={l.stem_bp}\tNN={','.join(l.nn_series)}"
            )
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
