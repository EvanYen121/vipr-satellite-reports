"""vrRNA module: localized tract detection from a CNN ensemble + a periodic-register baseline.

WHAT THIS IS
------------
A windowed, local detector for VIPR RNA (vrRNA) period-5 tandem repeat tracts. It combines

1. the trained RC-equivariant dilated CNN (``src/model.VrRNANet``, weights
   ``reports/vrrna_fold{0..4}.pt``) run as a **5-fold ensemble in a sliding 2,048 nt window**
   with per-nucleotide logits stitched into a contig-length track, and
2. the classical periodic-register baseline (``src/vrrna_periodic.longest_run`` over all four
   registers YNNGG / NNNGG / YNNNG / NNNNG) plus the period-5 column architecture, NN-track
   complexity and a dinucleotide-shuffle null,
3. an indel-aware unit parse (``src/vrrna_unit_hmm.parse_units``) run on both strands to
   recover orientation intrinsically.

SEVEN CONSTRAINTS THAT ARE NOT NEGOTIABLE
-----------------------------------------
1. **ALL SCORING IS WINDOWED AND LOCAL.** The identical architecture scores 0/664 = 0.00% on a
   whole +-3 kb flank and 190/664 = 28.61% in a 75 nt window. Every score here is computed on a
   <= 2,048 nt window, and every *tract* feature on a <= ``CONTEXT_NT`` (150 nt) neighbourhood.
   Nothing is aggregated over a flank. (BUILD_BRIEF non-negotiable #2.)
2. **The weights are uncalibrated.** ``reports/vrrna_fold{0..4}.pt`` load only with
   ``VrRNANet(ch=32, dilations=(1,1,5,5,10,25,25), kernel=5)`` and have NO verified held-out
   score (the reconstructed fold map does not reproduce ``reports/vrrna_cv_c32.json``; re-scoring
   comes out ~0.023 HIGH, i.e. probably leak-inflated). There is no calibrator, threshold or
   temperature anywhere in ``reports/``. ``sigmoid(12.2) = 0.999996``.
   So ``CALIBRATED = False``, ``confidence = None``, raw combined score in ``score``.
3. **Never gate on >= 4 units.** The published >=4-unit criterion has TPR 0.993 / FPR 0.990 on
   composition-matched shuffles (M1, measured with ``vrrna_periodic.scan``, i.e. the MAX over
   all four registers). Reproduced and sharpened here on 2,048 nt windows:

       criterion                      pos_window   within-genome   mono-shuf   dinuc-shuf
       any register (NNNNG) run >=4      1.000         1.000         1.000       1.000
       canonical YNNGG run >=4           0.380         0.017         0.013       0.007
       canonical YNNGG run >=12          0.132         0.001         0.000       0.000

   So the register-max form of the criterion is *literally satisfied by every window of
   dinucleotide-shuffled DNA* -- which is exactly the criterion this module uses to enumerate
   candidates, and exactly why ``MIN_SEED_UNITS = 4`` is a reporting floor and never a call.
   (The canonical-YNNGG form is far more specific than M1's register-max number suggests, but
   it also misses 62% of positive windows, and YNNGG is the weakest register by AUC.) Unit
   counts enter the score only as composition-conditional z-scores, and the call threshold is
   set from a measured dinucleotide-shuffle null.
4. **Strand is recovered from the sequence.** Every array-metadata strand field in this project is
   constant and carries zero information (M6). The CNN is exactly RC-equivariant so it cannot
   supply strand either. Two intrinsic signals are reconciled: the strand the period-5 register
   was found on (NNNNG is not strand-symmetric -- its reverse complement is CNNNN) and the
   ``parse_units`` clean-fraction comparison between the tract and its reverse complement.
   Disagreement, or a parse delta < 0.02, emits ``strand="."`` with
   ``evidence["orientation"] = "ambiguous"``.
5. **GC is never an input to the score, and the raw register counts are not either.** GC is
   absent from :data:`FEATURES` by construction. More importantly, the *raw* periodicity
   statistics had to be removed as well: measured over 6,085 negative windows they are strongly
   monotone in GC within the negative class (``run_NNNNG`` rho = +0.657, ``ic_max`` +0.657,
   ``nn_gc`` +0.528, ``nn_entropy`` +0.393, ``run_YNNGG`` +0.274), and a discriminant containing
   them measured pooled score-vs-GC rho **+0.175, failing the |rho| < 0.10 gate**. Replacing each
   with its z-score against a dinucleotide-preserving shuffle of its own 150 nt context brought
   the pooled rho to **+0.066 (passes)** at no cost in AUC. The raw counts are still reported in
   ``evidence`` (:data:`EVIDENCE_ONLY`).

   **THE GC RANGE THE GATE WAS MEASURED OVER, AND WHERE IT STOPS HOLDING.** That +0.066 was
   measured inside the training negatives' own GC range, whose mean is 0.534 and whose IQR is
   0.444-0.621. It does NOT generalize. Re-measured in Cycle 20 on an **equal-count
   GC-stratified panel** -- one 2,048 nt window per record, nine 0.05-wide GC bins from 0.30
   to 0.75, up to 45 windows per bin, one homogeneous source per panel so source and GC are
   not confounded -- via ``evalkit.gc_stratified_report``
   (reports/vrrna_module_eval.json ``/gc_gate_by_range``):

       panel (negatives)   GC range   rho(score, WINDOW gc)   rho(score, TRACT gc)   gate
       neg_dinuc_shuffle   0.300-0.732        +0.1481                +0.0388      FAILS / passes
       neg_within_genome   0.301-0.726        +0.1039                +0.0356      FAILS / passes

   So, stated plainly: **against WINDOW GC over the widened range 0.30-0.73 the shipped score
   FAILS the |rho| < 0.10 gate** (+0.148 / +0.104); against **TRACT GC -- the GC reported
   alongside every call, and the one the abstention keys on -- it passes** (+0.039 / +0.036).
   The Loop-1 reviewer measured a larger +0.311 over 0.25-0.80 on synthetic i.i.d. random DNA;
   on real and composition-matched sequence over 0.30-0.73 the effect is a third of that, but
   it is still there and it is still above the gate on one of the two GC definitions.

   This remains a **SCOPE CAVEAT rather than a GC shortcut**, for three reasons that are
   themselves measured, not asserted: the relationship is **not monotone** (mean score by GC
   bin is unimodal at the training mean: 0.25 -2.170 | 0.40 -2.512 | 0.55 -0.993 peak |
   0.65 -1.262 | 0.75 -1.561 | 0.80 -1.828); the per-GC-decile AUC stays flat across the
   WIDENED range too -- 0.932-0.995 over the dinuc panel and 0.938-0.993 over the
   within-genome panel, a spread of 0.06 against a pooled 0.971, so no decile is carried by
   GC; and it produces no high-GC false calls (1 present call in 288 kb
   of GC 0.25-0.80 random sequence, and that one at GC 0.551). The honest summary is:
   **the |rho| < 0.10 claim is made only over the training negatives' IQR, GC 0.44-0.63.**
   Outside it, read the per-decile AUC, not the pooled rho. Above GC 0.70 the module abstains
   outright (:data:`ABSTAIN_GC_ABOVE`).

6. **NOTHING IN THE SCORE MAY DEPEND ON A COORDINATE.** The dinucleotide null used to be
   seeded from the tract's plus-strand start offset, which made the tool answer differently
   depending on which strand the assembler deposited: reverse-complementing the input FASTA
   changed the set of ``present=True`` calls on 17/120 records (git HEAD bf4dcc7, measured;
   the Loop-1 reviewer measured 21/120 on their own sample). Every RNG seed, every sort key
   and every window aggregate in this module is now derived from **sequence content**
   (:func:`_content_seed`, ``blake2b(min(tract, revcomp(tract)))``) or from a
   revcomp-invariant reduction over the tract span. Forward and reverse-complemented reads of
   the same contig now produce the **identical span set and the identical present-call set**
   (0/120 records disagreeing on 2 kb windows, 0/13 on multi-window contigs up to 90,743 bp).
   The only residual is float32 arithmetic inside the CNN and the stitched track: measured
   max |dscore| was exactly 0.0 on the 120-record sample, 3.3e-07 on a different 12-record
   sample, and 1e-06 on the multi-window set -- four to seven orders of magnitude below the
   0.1545 / 0.8005 call thresholds. Bit-identity is therefore a measurement, not a guarantee;
   the guarantee is that nothing coordinate-derived enters the score. See
   ``reports/vrrna_module_eval.json /reproducibility``.

7. **R7b IS A GATE.** A tract overlapping a called CDS is emitted ``present=False`` with
   ``evidence["call_blocked_by"] = "R7b_cds_overlap"``. R7a (distance to a vipr anchor) is a
   reported graded prior and is deliberately NOT a gate. See :data:`R7B_ENFORCED` for the
   measured cost (0/2 verified arrays, 2/7 unverified curated candidates, 4/80
   gold-contig calls).

MEASURED PERFORMANCE (reports/vrrna_module_eval.json; task = pos_window.fna vs
neg_within_genome.fna, GroupKFold(5) over the 176 homology groups of locus_groups.json)

    variant                                  n_feat   grouped-OOF AUC   fold sd
    shipped discriminant                        9         0.9724        0.0088
    CNN window logit ALONE                      1         0.9737        0.0094
    both CNN features                           2         0.9730        0.0097
    tract-local (no window logit)               8         0.9592        0.0123
    classical only (no CNN at all)              7         0.9188        0.0238
    the paper's literal YNNGG x>=4              --        0.5986 (TPR 0.199)

    THE HEADLINE NEGATIVE RESULT: the seven periodicity/architecture features add
    -0.0013 AUC over the CNN window logit on its own. On this task they are not merely
    weak, they are not additive at all. They are retained because (a) they are the only
    features that localize -- ``cnn_logit`` is constant across every tract in a window
    and cannot pick between them -- and (b) they are the only features whose weights were
    not trained on these positives. Both CNN variants are LEAK-INFLATED by an unknown
    amount and none of these is a clean held-out number (see WHY UNCALIBRATED).

    Window-level call rate at CALL_THRESHOLD (dinuc-shuffle p99) with the AND gate, before
    and after the enforced GC-0.70 abstention:
        before:  pos 0.829 | within-genome 0.019 | mono-shuf 0.009 | dinuc-shuf 0.0073
        after :  pos 0.633 | within-genome 0.017 | mono-shuf 0.006 | dinuc-shuf 0.0060
    GC-decile-conditional AUC stays in 0.942-0.985 across all ten deciles, so the
    discrimination is not GC doing the work.

    Contig-level, running ``score()`` end to end (reports/vrrna_module_contig_calls.tsv):
    see ``contig_level`` in reports/vrrna_module_eval.json. Real vipr-locus contigs
    (viral_novel.fna) separate from composition-matched shuffles by more than an order of
    magnitude in calls per Mb.

    FALSE-CALL RATE, re-run after every Cycle-20 change, 125 contigs per set capped at 30 kb
    with pyrodigal ORFs supplied so the R7b gate is live
    (reports/vrrna_module_eval.json ``/false_call_rate_after_cycle20``):

        set                 contigs   Mbp     contigs with a call   calls/Mbp
        neg_mono_shuffle      125    1.791       2  (0.016)           1.117
        neg_dinuc_shuffle     125    1.791       1  (0.008)           0.558
        decoy.fna (REAL)      125    0.737       0  (0.000)           0.000

    Against the comparator that matters -- the bare published YNNGG x>=4 criterion, whose
    FPR on composition-matched shuffles is **0.990** (M1) -- the module calls a contig at
    0.008-0.016, i.e. **62x to 124x lower**, and 0 in 0.74 Mbp of real non-VIPR sequence.

    THE MANDATED PERMANENT BASELINE ROW (MODULE_SPEC 6.1 / M9), added in Cycle 20. Every row
    below is on the IDENTICAL subset and folds -- n=2,412 windows, 176 groups,
    GroupKFold(5) -- and the GBM is the same model and feature set
    (``HistGradientBoostingClassifier(max_iter=300, lr=0.08)`` over
    ``src/features.featurize``) that produced M9's 0.940:

        row                                     n_feat   AUC      fold sd
        all-features GBM -- THE BAR (M9 0.940)    110    0.9378   0.0202
        shipped 9-feature discriminant              9    0.9730   0.0099
        the 2 CNN features alone                    2    0.9737   --
        classical only, 7 z-features, NO CNN        7    0.7718   --
        periodicity only (24 feat)                 24    0.8894   0.0228
        GC + length only (the trivial floor)        2    0.5096   0.0160

    The bar reproduces (0.9378 against M9's recorded 0.940). Fold-paired Nadeau-Bengio
    against it -- never the naive t-test, which in Cycle 14 would have licensed the opposite
    conclusion (naive p 0.0049 vs corrected p 0.1487):

        shipped 9-feat vs bar    +0.0352  5/5 wins  p_corrected 0.0192  CI [+0.0094, +0.0609]
        CNN 2-feat   vs bar      +0.0360  5/5 wins  p_corrected 0.0283  CI [+0.0063, +0.0657]
        classical 7-feat vs bar  -0.1660  0/5 wins  p_corrected 0.0010  CI [-0.2192, -0.1128]

    **AND THAT APPARENT WIN IS VOID, FOR THE REASON MODULE_SPEC 6.1 PUTS THE LABEL-TRANSFER
    PROBE ON EVERY SPLIT.** ``evalkit.label_transfer_probe`` (1-NN, grouped, 100 label
    permutations) measures:

        feature set                    nn_auc   permuted p95
        the 2 CNN features               0.9034     0.5179
        all 9 shipped features           0.8918     0.5187
        the 110 GBM features             0.7778     0.5167
        the 7 classical z-features       0.6352     0.5142

    A 1-NN on the CNN features alone reaches 0.903 against the model's 0.973. That is the
    stated void condition ("if it approaches the model, the split is leaky and every other
    number is void"), and the mechanism is known and declared: the shipped checkpoints were
    trained on exactly these positives with an unrecoverable fold map, so ``cnn_logit`` is an
    IN-SAMPLE prediction at every row here. The entire +0.035 over the bar is carried by
    those two features; the module's own CNN-free half sits **0.166 BELOW the bar** and
    significantly so.

    SO THE STANDING RESULT IS UNCHANGED AND IT IS NEGATIVE: Cycle 14's fold-honest comparison
    (CNN retrained inside each fold) gave +0.0107 at Nadeau-Bengio p = 0.1487, CI
    [-0.0043, +0.0256] -- **the CNN does not significantly beat the 110-feature GBM
    baseline**. Nothing measured in Cycle 20 overturns that, because this split cannot test
    the CNN at all. Do not quote the 0.9730 as a gain over 0.940.

THE NAMED REGRESSION TEST (MODULE_SPEC 6.2, contig 3300045136) AND WHAT IT COST
------------------------------------------------------------------------------
Without the GC abstention this module **reproduced the artifact**: all 8 present calls on
3300045136 landed on its documented spurious arrays, tract GC 0.733-0.829 inside a 0.651-GC
genome, scoring +7.2 to +9.2 with 5-17 units. That is the exact failure this project exists to
stop, and it happened because the discriminant is dominated by the window-level CNN logit and
3300045136 *is* a genuine vipr locus, so every tract in it inherits a high window score.

:data:`ABSTAIN_GC_ABOVE` = 0.70 fixes it in the way MODULE_SPEC 6.3 prescribes -- those tracts
are now emitted with ``present=False`` and ``status="UNEVALUATED"``, an **abstention, not a
negative call**. Report it as such. The cost is measured and it is large: the abstention rate
is 0.224 on positives and 0.232 on dinucleotide shuffles (i.e. it is *not* a discriminative
filter, it is an honesty gate on a GC region where only n=42 real observations exist), and it
costs 20 points of TPR. Set ``config["vrrna_abstain_gc"] = 1.0`` to get the raw calls back.

R7b AS A GATE, AND WHAT IT COST (Cycle 20; MODULE_SPEC R7 / :data:`R7B_ENFORCED`)
---------------------------------------------------------------------------------
See :data:`R7B_ENFORCED` for the full statement. Headline: on the ten gold contigs the gate
turns **4 of 80** emitted calls from present=True to present=False (21 -> 17 present calls),
and phiSUSP1's two verified arrays are untouched (IoU 0.9412 / 0.9231 with the gate ON and
OFF, identical to four decimals) because its architecture is array-GENE-array.

**THE COST IS NOT ZERO AND IT IS NOT HIDDEN HERE.** Two of the four blocked calls do overlap
a curated ``vrRNA_candidate`` row -- ``3300037137`` call 6047-6101 vs annotation 6046-6066,
and ``3300032020`` call 40477-40536 vs annotation 40436-40506 -- so applying R7b costs
coverage of 2 curated candidates. That is reported rather than absorbed, with the two
qualifications that decide it: (a) all 7 gold ``vrRNA_candidate`` rows are annotated
"unverified / possible GC artifact" and are explicitly NOT labels in either direction, and
(b) both annotations lie inside a pyrodigal-called CDS, which is precisely the configuration
MODULE_SPEC calls "a category error, not a weak call" -- so the disagreement is between the
gate and an unverified annotation, not between the gate and ground truth. Per-annotation
numbers are in reports/vrrna_module_eval.json ``/r7_gate/curated_annotation_coverage``.
Set ``config["vrrna_enforce_r7b"] = False`` to reproduce the ungated numbers.

CURATED HARD NEGATIVES (10 gold contigs, data/processed/gold_annotations.tsv)
    12 curated CRISPR arrays, the intended hard negatives: 11/12 not called. The one that is
    called sits on 3300031227, the Ace Lake vap->vipr->array cassette, i.e. an array that
    really is inside a vipr locus -- report it as the named exception class (vipr N6), not
    silently. Wilson 95% CI on 11/12 is [0.65, 0.99]; n=12 cannot establish a rate.
    7 'vrRNA_candidate' features are ALL annotated "unverified / possible GC artifact" and are
    NOT labels in either direction. The single one MODULE_SPEC calls credible (101 bp,
    20 units, 3300027874:12735-12836) scores highest of the seven and is called; the
    highest-GC one (76%) is not called.

    Re-measured in Cycle 20 with pyrodigal ORFs supplied (per-annotation table in
    reports/vrrna_module_eval.json /r7_gate/curated_annotation_coverage):
        curated feature      n    covered by a present call, R7b OFF -> ON
        vrRNA_candidate      7            4 -> 2
        crispr_array        12            1 -> 1   (the Ace Lake cassette, 3300031227:7095-7490)
    So the R7b gate costs coverage of 2 unverified candidates and changes the CRISPR-array
    hard-negative result not at all. 11/12 arrays still correctly uncalled.

WHY UNCALIBRATED (constraint 2, in one place): the CNN checkpoints were trained on exactly
these positives with an unrecoverable fold map, so even the grouped-OOF probability of the
combined discriminant is not a held-out probability. ``calibrated=False``, ``confidence=None``.

COORDINATES
-----------
Every ``start``/``end`` this module emits is **1-based inclusive plus-strand contig
coordinates**. ``vrrna_periodic`` and the CNN track are 0-based internally; conversion happens
once, at ``_tract_to_call``. Validated end-to-end on phiSUSP1 (NC_028808.2), whose two arrays
have coordinates established by array verification rather than by this pipeline: the top two
calls are the two arrays, both correctly on the minus strand.

**THE ONE-BASE FRAME OFFSET, STATED PRECISELY** (Loop-1 MINOR; the earlier wording "splits
exactly at the documented broken unit" was off by one and overstated the agreement). The
vrRNA-A call splits into ``27886-27915`` and ``27921-27970``, so the un-called gap is
**27916-27920**, which is **within one base of** -- not identical to -- the documented broken
unit ``TTTTG`` at **27915-27919**. Read out:

    documented broken unit   plus 27915-27919 = CAAAA   minus-strand read = TTTTG
    gap between the calls    plus 27916-27920 = AAAAC   minus-strand read = GTTTT

This is a REGISTER PHASE difference, not a coordinate bug. The module seeds on NNNNG, whose
unit boundary sits one base off the paper's YNNGG boundary, and the region carries a GG
doublet on the minus strand that makes both frames legal. Every call therefore reports
``evidence["register_phase"]`` = ``start0 % 5``, the 0-based phase of the tract start in the
plus-strand period-5 scanning frame, so the offset is explicit rather than looking like an
error. The same one-base phase shift is why vrRNA-B is reported as 29166-29230 (13 units,
phase 0) against a verified truth of 29170-29229 (12 units): 4 bp of the reported span are the
extra leading unit the NNNNG frame admits.

Measured IoU against the two verified arrays (``PYTHONPATH=src .venv/bin/python -m
vhd.test_vrrna``): vrRNA-A **0.9412** (union of the two split calls), vrRNA-B **0.9231** --
unchanged to four decimals by the Cycle-20 revcomp fix and by the R7b gate.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .types import (
    STATUS_CENSORED,
    STATUS_OBSERVED,
    STATUS_UNEVALUATED,
    ComponentCall,
    ContigSeq,
    OrfRecord,
)

__all__ = [
    "MODULE_NAME",
    "CALIBRATED",
    "FEATURES",
    "EVIDENCE_ONLY",
    "CALL_THRESHOLD",
    "CALL_THRESHOLD_LOCAL",
    "ABSTAIN_GC_ABOVE",
    "R7B_ENFORCED",
    "R7A_MAX_ANCHOR_BP",
    "N_DINUC_SHUFFLES",
    "load",
    "score",
    "window_features",
]

MODULE_NAME = "vrrna"

#: False, and it must stay False until a calibrator with a verified held-out score exists.
#: See constraint 2 in the module docstring.
CALIBRATED = False

# --------------------------------------------------------------------------------------
# Geometry / thresholds
# --------------------------------------------------------------------------------------

#: CNN scan window. 2,048 nt is the training window size (MEASURED_REVISIONS M10). The CNN's
#: *background* logit drifts upward on longer windows (-2.0 at 2 kb -> +0.38 at 10 kb), so
#: whole-contig forward passes are off the training distribution as well as being the
#: localization bug.
WINDOW_SIZE = 2048
WINDOW_STEP = 512

#: Measured receptive field of the shipped architecture (kernel 5, dilations 1,1,5,5,10,25,25).
#: BUILD_BRIEF says 337; the built model reports 293. Contigs below this are CENSORED.
RECEPTIVE_FIELD = 293

#: R2: all tract-level features are computed on a local neighbourhood of at most this many nt.
CONTEXT_NT = 150

#: Candidate-generation floor ONLY. NOT a call. See constraint 3.
MIN_SEED_UNITS = 4

#: Cap on candidate tracts fully featurized per window. Ranking is COEFFICIENT-FREE (unit
#: count, then local CNN elevation) so that refitting the discriminant cannot silently change
#: which tracts were ever considered.
MAX_SEEDS_PER_WINDOW = 12

#: Dinucleotide-preserving shuffles of the tract context, used for every ``z_*`` feature.
#: A FEATURE, never a veto -- it was implemented once as a veto (vrrna_discriminator.py:56-71)
#: and left dead because it wrongly rejected real vrRNAs.
#:
#: RAISED FROM 20 TO 200 IN CYCLE 20 (Loop-1 MAJOR, reverse-complement instability). At 20
#: shuffles the Monte-Carlo noise in the six ``z_*`` features put a measured **seed-to-seed sd
#: of 0.412 log-odds on the combined score** (max 0.994 over 14 real tracts x 24 RNG seeds),
#: which was large enough that 2.5% of tracts changed their present-call purely with the RNG
#: seed. Measured (scratch harness, quoted in reports/vrrna_module_eval.json
#: /reproducibility/dinuc_null_shuffle_count_sweep):
#:
#:     N     mean sd(score)   max sd(score)   mean sd(local)   ms/tract
#:     20       0.4118          0.9941           0.1996           4.2
#:     50       0.2419          0.5143           0.1195           9.1
#:    100       0.1651          0.3034           0.0820          17.4
#:    200       0.1255          0.2176           0.0596          34.0
#:    400       0.0907          0.1822           0.0436          70.0
#:    800       0.0626          0.1206           0.0306         133.5
#:
#: 200 is the operating point: the sd falls to 0.126 log-odds, which is 4.7x smaller than the
#: 0.591 log-odds that separates the shipped CALL_THRESHOLD (dinuc-shuffle p99 = 0.1545) from
#: the next sweep point (p99.5 = 0.7460) -- i.e. the residual MC noise is well inside the
#: granularity at which the threshold itself is defined -- and the cost is ~30 ms per tract.
#: 200 also brings the module into conformance with MODULE_SPEC R1c, which requires **>= 150**
#: composition-preserving shuffles and which N=20 violated.
#: Noise is not the same as bias, and the distinction was checked rather than assumed: over
#: 240 paired real tracts the mean score moves by only **+0.0872 log-odds** (N=20 mean
#: -2.0030 -> N=200 mean -1.9158), which is **0.044** of the score's own sd -- while the sd
#: itself falls from 1.970 to 1.520 as the MC noise comes out. So the shipped coefficients
#: and thresholds, fitted at N=20, still apply; what changed is the variance, not the centre.
N_DINUC_SHUFFLES = 200

#: Order-shuffles of the NN track for the ``adjacent_nn_mi_z`` null.
N_MI_PERMUTATIONS = 100

#: Reporting floor on the combined score: calls below this are not returned at all.
REPORT_FLOOR = -6.0

#: ENFORCED ABSTENTION above this tract GC (MODULE_SPEC 6.3: "enforced abstention above
#: GC 0.70 where only n = 42 real observations exist"). A tract above it is emitted with
#: ``present=False`` and ``status="UNEVALUATED"`` -- an ABSTENTION, explicitly not a negative
#: call. This is what makes the named regression contig 3300045136 behave: without it, all
#: eight calls on that contig are its documented GC-artifact arrays (tract GC 0.73-0.83 inside
#: a 0.65-GC genome) and every one is present=True. MEASURED COST, on best-candidate tracts:
#: 22.4% of pos_window windows abstain (call rate 0.829 -> 0.633) against 23.2% of
#: dinucleotide shuffles (0.0073 -> 0.0060) -- i.e. it is expensive and it is NOT a
#: discriminative filter; it is an honesty gate on a region where the model has no evidence.
#: Override with ``config["vrrna_abstain_gc"]``; set to 1.0 to disable and get the raw calls.
ABSTAIN_GC_ABOVE = 0.70

#: R7b IS A GATE (Cycle 20). MODULE_SPEC R7 verbatim: the tract "DOES NOT OVERLAP a called
#: CDS", tagged **[MEASURED]** at MODULE_SPEC:310 -- "removes the 133 vrRNA_dist == 0 loci --
#: for an intergenic ncRNA that is a category error, not a weak call". Until Cycle 20 this
#: module computed ``overlaps_cds``, printed it in ``evidence``, asserted it in
#: ``_overlaps_cds``'s docstring, and then ignored it: 4/80 emitted calls on the ten gold
#: contigs were present=True while sitting inside a called CDS (the Loop-1 reviewer counted
#: 3 with their own ORF set).
#:
#: MEASURED COST OF TURNING IT ON, before it was turned on (see
#: reports/vrrna_module_eval.json /r7_gate):
#:   * phiSUSP1, the flagship: **zero**. Its architecture is array-GENE-array -- CDS
#:     YP_009199429.1 at 28,474-29,061 sits BETWEEN vrRNA-A and vrRNA-B -- so neither
#:     verified array overlaps a CDS and both IoUs are unchanged to 4 decimals.
#:   * the ten gold contigs (data/raw/ten.fna), pyrodigal ORFs supplied: **4 of 80 emitted
#:     calls flip present True -> False** (21 -> 17 present; present-and-CDS-overlapping goes
#:     4 -> 0). The Loop-1 reviewer counted 3 with their own ORF set; the extra one is an
#:     ORF-calling difference, not a threshold difference.
#:   * TWO of those four overlap a curated ``vrRNA_candidate`` row (3300037137 6047-6101 vs
#:     annotation 6046-6066; 3300032020 40477-40536 vs annotation 40436-40506), so the gate
#:     DOES cost coverage of 2 curated candidates. Both annotations themselves sit inside a
#:     pyrodigal-called CDS, and all 7 gold vrRNA_candidate rows are annotated "unverified /
#:     possible GC artifact" and are not labels in either direction -- so this is the gate
#:     disagreeing with an unverified annotation, not with ground truth. Reported, not
#:     absorbed: reports/vrrna_module_eval.json /r7_gate/curated_annotation_coverage.
#:   * the one curated array MODULE_SPEC calls credible (3300027874:12736-12836) is NOT
#:     affected.
#: So the measured recall cost on the two INDEPENDENTLY VERIFIED arrays is 0/2, and on the
#: seven UNVERIFIED curated candidates it is 2/7. Both numbers are reported; neither is
#: rounded away.
#:
#: R7a (<= 3,000 bp to a vipr anchor) is deliberately NOT a gate: it is [UNDEFENDABLE] at
#: MODULE_SPEC:309 ("a code constant appearing in neither preprint"), the empirical distance
#: mass has p90 = 4,466 bp, and gating on it would make every standalone run -- one with no
#: vipr anchors passed in at all -- return nothing. It is emitted as the graded prior
#: ``dist_anchor`` plus ``r7a_within_3kb`` (tri-state: None when no anchor was supplied).
R7B_ENFORCED = True

#: R7a ceiling, reported never gated. [UNDEFENDABLE] (MODULE_SPEC:309).
R7A_MAX_ANCHOR_BP = 3000

# --------------------------------------------------------------------------------------
# The score
# --------------------------------------------------------------------------------------

#: The 9-dimensional per-tract feature vector, in order. GC is deliberately ABSENT, and so is
#: every raw periodicity count (constraint 5). Every entry is graded; none is thresholded
#: inside the model. Single-feature AUCs on the honest task, measured here:
#:   cnn_logit 0.974 | cnn_track_max 0.805 | z_run_NNNNG 0.728 | z_ic_max 0.721
#:   z_arch 0.689 | z_run_YNNNG 0.688 | z_run_NNNGG 0.671 | z_run_YNNGG 0.635
#:   adjacent_nn_mi_z 0.547
FEATURES = (
    "cnn_logit",            # ensemble window logit of the containing 2,048 nt window
    "cnn_track_max",        # max of the ensemble per-nucleotide track over the tract
    "z_run_YNNGG",          # canonical register -- the WEAKEST of the four, raw AUC 0.644 here
    "z_run_NNNGG",          # raw AUC 0.691
    "z_run_YNNNG",          # raw AUC 0.684
    "z_run_NNNNG",          # most permissive register, STRONGEST: raw AUC 0.769
    "z_ic_max",             # strongest period-5 column IC (the G-anchor, R3), vs the null
    "z_arch",               # architecture score (conserved IC - variable IC, R3/R4) vs the null
    "adjacent_nn_mi_z",     # z of MI(NN_i, NN_i+1) vs an NN-order-shuffle null
)
# The measured register ordering reproduces MEASURED_REVISIONS M2 independently: raw
# longest-run AUCs here are YNNGG 0.644 / NNNGG 0.691 / YNNNG 0.684 / NNNNG 0.769 against the
# recorded 0.629 / 0.631 / 0.759 / 0.769. The paper's canonical YNNGG really is the weakest
# available signal and the most permissive NNNNG the strongest, which is why candidates are
# seeded from NNNNG and the register label is reported rather than gated on.

#: Reported in ``evidence`` but deliberately NOT inputs to the score: measured over 6,085
#: negative windows each is monotone in GC within the negative class -- run_NNNNG +0.657,
#: ic_max +0.657, nn_gc +0.528, nn_entropy +0.393, run_NNNGG +0.278, run_YNNGG +0.274,
#: run_YNNNG +0.250 -- so including them made the score GC-monotone (pooled rho +0.175,
#: failing the <0.10 gate). Their composition-conditional z-scored counterparts are in
#: :data:`FEATURES` instead and measure |rho| <= 0.16 individually, +0.066 pooled on the score.
EVIDENCE_ONLY = (
    "run_YNNGG", "run_NNNGG", "run_YNNNG", "run_NNNNG",
    "ic_max", "arch_score", "nn_entropy", "nn_gc", "nn_top_dinuc",
)

# Fitted by scripts/fit (see reports/vrrna_module_eval.json, key "logistic_fit").
# Group-held-out logistic regression, GroupKFold over the 176 homology groups in
# data/processed/locus_groups.json, task = pos_window.fna vs neg_within_genome.fna.
# The DECISION FUNCTION of this fit is the module's raw score; the fit's *probability* is NOT
# shipped, because feature 1-2 (the CNN) was trained on these very windows with an unrecoverable
# fold map, so the out-of-fold probability is leak-inflated (recon 2.4). Hence CALIBRATED=False.
_FIT_MEAN = np.array(
    [
     3.2564, 4.6823, 2.6328,
     2.8217, 0.5332, 4.1965,
     1.9213, 1.0540, 0.0394,
    ],
    dtype=np.float64,
)
_FIT_SCALE = np.array(
    [
     5.7549, 5.9039, 7.0628,
     6.0279, 4.3478, 4.6701,
     0.9915, 1.4987, 0.9027,
    ],
    dtype=np.float64,
)
_FIT_COEF = np.array(
    [
     4.9660, 0.1384, 0.3403,
     0.1033, -0.7213, -0.3407,
     0.3990, 0.0716, 0.0350,
    ],
    dtype=np.float64,
)
_FIT_INTERCEPT = 1.6723

# The TRACT-LOCAL discriminant: the same fit with `cnn_logit` dropped. cnn_logit is a
# property of the 2,048 nt WINDOW and is identical for every candidate tract inside it, so it
# cannot localize -- without this second gate every tract in a vipr-locus window inherits the
# window's score and is called present. Grouped-OOF AUC 0.9592 (vs 0.9724 with the window
# logit). A tract must clear BOTH thresholds.
_LOCAL_FEATURES = tuple(f for f in FEATURES if f != "cnn_logit")
_LOCAL_MEAN = np.array(
    [
     6.2060, 2.7476, 2.7026,
     2.8628, 4.4328, 1.8664,
     1.7411, -0.0515,
    ],
    dtype=np.float64,
)
_LOCAL_SCALE = np.array(
    [
     5.6273, 7.9508, 6.5670,
     6.1260, 5.1890, 1.0995,
     1.7066, 0.8811,
    ],
    dtype=np.float64,
)
_LOCAL_COEF = np.array(
    [
     3.8195, 0.3280, 0.0049,
     -0.3130, 0.0378, 0.3043,
     0.2585, -0.0870,
    ],
    dtype=np.float64,
)
_LOCAL_INTERCEPT = 1.0404

#: Call threshold on the combined score: the 99th percentile of the score on length-matched
#: 2,048 nt windows of data/processed/neg_dinuc_shuffle.fna -- a target window-level false-call
#: rate of 1% on EXACTLY composition-matched sequence. Measured operating point at this value:
#: TPR 0.872 on pos_window, 0.024 on neg_within_genome, 0.012 mono-shuffle, 0.010 dinuc-shuffle;
#: with the tract-local AND gate, 0.829 / 0.019 / 0.009 / 0.007.
#: Full sweep in reports/vrrna_module_eval.json key "threshold_sweep".
CALL_THRESHOLD = 0.1545

#: Second, tract-local threshold. Same rule, applied to the tract-local discriminant.
CALL_THRESHOLD_LOCAL = 0.8005


# --------------------------------------------------------------------------------------
# Lazy imports of the existing src/ modules (never edited, only imported)
# --------------------------------------------------------------------------------------

_SRC_DIR = Path(__file__).resolve().parent.parent
_MODCACHE: dict[str, Any] = {}


def _sib(name: str) -> Any:
    """Import ``src/<name>.py`` regardless of how this package was put on sys.path.

    ``src/vhd`` is importable both as ``vhd`` (PYTHONPATH=src) and as ``src.vhd``
    (PYTHONPATH=repo root), so neither a relative nor an absolute import works in both
    cases. Loading by file path does.
    """
    if name in _MODCACHE:
        return _MODCACHE[name]
    spec = importlib.util.spec_from_file_location(f"_vhd_sib_{name}", _SRC_DIR / f"{name}.py")
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load src/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    # Register before exec: vrrna_periodic defines a @dataclass, and dataclasses resolves
    # annotations through sys.modules[cls.__module__].
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _MODCACHE[name] = mod
    return mod


# --------------------------------------------------------------------------------------
# Sequence helpers (vectorized; src.features.encode is the shared LUT)
# --------------------------------------------------------------------------------------

_B2I = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate("ACGT"):
    _B2I[ord(_b)] = _i
    _B2I[ord(_b.lower())] = _i
_EYE5 = np.eye(5, dtype=np.float32)
_COMP = str.maketrans("ACGTN", "TGCAN")

#: (must-be-pyrimidine positions, must-be-G positions) within a 5-mer -- same as
#: src.features.REGISTERS. NNNNG is the SUPERSET of the other three, which is why candidate
#: tracts are seeded from it: YNNGG < NNNGG < NNNNG and YNNGG < YNNNG < NNNNG.
_REGISTERS = {
    "YNNGG": ((0,), (3, 4)),
    "NNNGG": ((), (3, 4)),
    "YNNNG": ((0,), (4,)),
    "NNNNG": ((), (4,)),
}
_SEED_REGISTER = "NNNNG"

#: Higher == more specific (fewer 5-mers match). Used only for tie-breaking the reported
#: register label, never for scoring.
_REGISTER_SPECIFICITY = {"YNNGG": 3, "NNNGG": 2, "YNNNG": 1, "NNNNG": 0}


def _encode(seq: str) -> np.ndarray:
    """uint8 codes A=0 C=1 G=2 T=3, everything else 4."""
    return _B2I[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]


def _onehot_batch(seqs: Sequence[str]) -> Any:
    """(B, 5, L) float32 torch tensor. Vectorized replacement for src.model.encode_onehot.

    ``encode_onehot`` is a per-character Python loop and is the throughput bottleneck for a
    genome-scale scan; this produces a bit-identical tensor (verified in the smoke test).
    """
    import torch

    L = len(seqs[0])
    codes = _B2I[np.frombuffer("".join(seqs).encode("ascii", "replace"), dtype=np.uint8)]
    codes = codes.reshape(len(seqs), L)
    return torch.from_numpy(np.ascontiguousarray(_EYE5[codes].transpose(0, 2, 1)))


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _canonical(seq: str) -> str:
    """``min(seq, revcomp(seq))`` -- the strand-agnostic identity of a piece of DNA.

    A tract and its reverse complement are the *same physical object* read from the two
    ends, so anything derived from a tract's identity must be invariant under revcomp or the
    tool's answer depends on which strand the assembler happened to deposit.
    """
    rc = _revcomp(seq)
    return seq if seq <= rc else rc


def _content_seed(seq: str, salt: int = 0) -> int:
    """A deterministic RNG seed derived from the tract's own sequence CONTENT.

    WHY THIS EXISTS (Loop-1 MAJOR on this module). The dinucleotide null used to be seeded
    from ``s0``, the tract's plus-strand start OFFSET. An offset is a property of the
    coordinate system, not of the sequence, so reverse-complementing the input FASTA gave
    every tract a different null and therefore a different score: 21/120 records changed
    their set of ``present=True`` calls under an operation that changes no biology at all.

    Seeding from ``blake2b(canonical(tract))`` fixes it *by construction* rather than
    statistically: the canonical form is invariant under revcomp (:func:`_canonical`), so the
    forward and reverse-complemented reads of one tract draw the identical shuffles, and the
    scores are bit-identical -- not merely close. ``salt`` exists only so that a test or a
    reproducibility experiment can ask for a second independent draw; it is never derived
    from a coordinate.

    ``hash()`` must not be used here: it is randomly salted per interpreter process (PEP 456),
    so it would make the module irreproducible across runs.
    """
    h = hashlib.blake2b(
        _canonical(seq).encode("ascii", "replace"),
        digest_size=8,
        salt=int(salt & 0xFFFF).to_bytes(2, "little"),
    ).digest()
    return int.from_bytes(h, "big") & 0x7FFF_FFFF


def _gc(seq: str) -> float | None:
    a = seq.count("A") + seq.count("T")
    g = seq.count("G") + seq.count("C")
    return (g / (a + g)) if (a + g) else None


def _register_mask(code: np.ndarray, reg: tuple) -> np.ndarray:
    n = len(code) - 4
    if n <= 0:
        return np.zeros(0, dtype=bool)
    ypos, gpos = reg
    ok = np.ones(n, dtype=bool)
    for p in ypos:
        b = code[p : p + n]
        ok &= (b == 1) | (b == 3)
    for p in gpos:
        ok &= code[p : p + n] == 2
    return ok


def _maximal_runs(mask: np.ndarray, min_units: int) -> list[tuple[int, int]]:
    """All maximal runs of consecutive in-frame matches, over all 5 frames.

    Returns ``(start0, n_units)`` in coordinates of the sequence the mask was built from.
    Stride 5 is what makes this a *tandem* measure: adjacent matches must be exactly one
    repeat unit apart, not merely nearby.
    """
    out: list[tuple[int, int]] = []
    for frame in range(5):
        sub = mask[frame::5]
        if sub.size == 0:
            continue
        padded = np.concatenate(([False], sub, [False]))
        idx = np.flatnonzero(padded[1:] != padded[:-1])
        for s, e in zip(idx[::2], idx[1::2]):
            n = int(e - s)
            if n >= min_units:
                out.append((frame + 5 * int(s), n))
    return out


def _longest_run_units(seq: str, reg: tuple) -> int:
    mask = _register_mask(_encode(seq), reg)
    runs = _maximal_runs(mask, 1)
    return max((n for _, n in runs), default=0)


# --------------------------------------------------------------------------------------
# Period-5 column architecture (R3 / R4 / R5)
# --------------------------------------------------------------------------------------


def _column_ic(units: np.ndarray) -> np.ndarray:
    """Small-sample-corrected information content, in bits, of each of the 5 phase columns.

    ``units`` is (n_units, 5) of uint8 codes. Non-ACGT positions are dropped from that
    column's denominator. The correction ``e(n) = 3 / (2 ln2 n)`` is the standard Schneider
    small-sample term -- without it a 4-unit tract reports ~2 bits everywhere and R3 becomes
    vacuous. Columns are returned SEPARATELY and are never pooled (spec 3.3).
    """
    n_units = units.shape[0]
    ics = np.zeros(5, dtype=np.float64)
    for j in range(5):
        col = units[:, j]
        col = col[col < 4]
        n = col.size
        if n == 0:
            ics[j] = 0.0
            continue
        p = np.bincount(col, minlength=4).astype(np.float64) / n
        nz = p[p > 0]
        h = float(-(nz * np.log2(nz)).sum())
        e = 3.0 / (2.0 * math.log(2) * n)
        ics[j] = max(0.0, 2.0 - h - e)
    return ics


def _pick_nn_columns(ics: np.ndarray) -> tuple[int, int]:
    """The ADJACENT column pair with the lowest summed IC -- the guide dinucleotide (R4).

    R4 requires >= 2 *adjacent* variable columns because the guide quantum is a dinucleotide
    (1-nt-skip pairing). Phase is cyclic across units, so (4,0) is a legal pair.
    """
    pairs = [(j, (j + 1) % 5) for j in range(5)]
    return min(pairs, key=lambda jk: ics[jk[0]] + ics[jk[1]])


def _nn_stats(units: np.ndarray, cols: tuple[int, int]) -> tuple[float, float | None, float, float]:
    """(entropy_bits, gc, top_dinuc_frac, adjacent_MI_z) over the NN guide track (R5)."""
    a, b = cols
    keep = (units[:, a] < 4) & (units[:, b] < 4)
    xa, xb = units[keep, a], units[keep, b]
    n = xa.size
    if n == 0:
        return 0.0, None, 1.0, 0.0
    states = (xa * 4 + xb).astype(np.int64)
    cnt = np.bincount(states, minlength=16).astype(np.float64)
    p = cnt / n
    nz = p[p > 0]
    entropy = float(-(nz * np.log2(nz)).sum())
    top = float(p.max())
    gc_bases = np.concatenate([xa, xb])
    gc = float(((gc_bases == 1) | (gc_bases == 2)).mean())
    mi_z = _adjacent_mi_z(states)
    return entropy, gc, top, mi_z


def _mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    n = x.size
    joint = np.bincount(x * 16 + y, minlength=256).astype(np.float64).reshape(16, 16) / n
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (px[:, None] * py[None, :])[nz])).sum())


def _adjacent_mi_z(states: np.ndarray, seed: int = 0) -> float:
    """z of MI(NN_i, NN_i+1) against an NN-ORDER-shuffle null.

    The strongest known artifact discriminator that does not depend on the scaffold at all
    (real 0.077 vs null 0.032, z = 17.4 in the corpus study): a GC artifact has composition
    but no positional ORDER, so its MI collapses to the null. At the 4-16 units of a single
    tract the raw MI estimate is badly upward-biased, which is exactly why it is reported as a
    z against a null with the identical marginal composition and the identical n.
    """
    if states.size < 4:
        return 0.0
    obs = _mutual_information(states[:-1], states[1:])
    rng = np.random.default_rng(seed)
    null = np.empty(N_MI_PERMUTATIONS, dtype=np.float64)
    perm = states.copy()
    for k in range(N_MI_PERMUTATIONS):
        rng.shuffle(perm)
        null[k] = _mutual_information(perm[:-1], perm[1:])
    sd = float(null.std(ddof=1))
    if sd < 1e-9:
        return 0.0
    return float((obs - null.mean()) / sd)


def _best_run_stats(seq: str) -> dict[str, float]:
    """Longest run per register, plus the column architecture of the best NNNNG run.

    Used both on a real tract's context and on its shuffles, so observed and null are
    computed by identical code.
    """
    code = _encode(seq)
    out: dict[str, float] = {}
    best_span = None
    for name, reg in _REGISTERS.items():
        runs = _maximal_runs(_register_mask(code, reg), 1)
        if runs:
            s0, n = max(runs, key=lambda t: t[1])
            out[name] = float(n)
            if name == _SEED_REGISTER:
                best_span = (s0, n)
        else:
            out[name] = 0.0
    if best_span is None:
        out["ic_max"] = 0.0
        out["arch"] = 0.0
        return out
    s0, n = best_span
    units = code[s0 : s0 + 5 * n].reshape(n, 5)
    ics = _column_ic(units)
    order = np.argsort(ics)
    out["ic_max"] = float(ics.max())
    out["arch"] = float(ics[order[-2:]].mean() - ics[order[:2]].mean())
    return out


def _null_z(context: str, observed: Mapping[str, float], seed: int = 0) -> dict[str, float]:
    """z of every periodicity statistic against a DINUCLEOTIDE-preserving shuffle of the context.

    WHY THE SCORE USES THESE AND NOT THE RAW COUNTS. Measured on 6,078 negative windows
    (reports/vrrna_module_eval.json, key ``feature_gc_spearman``), the raw statistics are
    strongly monotone in GC *within the negative class*: run_NNNNG rho = +0.654,
    ic_max +0.654, nn_entropy +0.397, run_YNNGG +0.321 -- GC-rich DNA is G-anchored-run-rich
    by composition alone, which is precisely the artifact this project exists to stop
    (BUILD_BRIEF non-negotiable #1). The same statistics z-scored against a
    dinucleotide-preserving shuffle of their own 150 nt context measure rho <= +0.09. The raw
    counts are still REPORTED in ``evidence``; they are just not inputs to the score.

    The dinucleotide null (Altschul-Erikson, via the unmodified
    ``src/negatives.shuffle_preserving_mask``) is the one that matters: GC-rich DNA is
    GG-dinucleotide-rich by composition alone, so a mononucleotide null would credit an
    artifact. This is a FEATURE, never a veto -- it was implemented once as a veto
    (vrrna_discriminator.py:56-71) and left dead because it wrongly rejected real vrRNAs.
    """
    neg = _sib("negatives")
    rng = random.Random(seed)
    keys = ("YNNGG", "NNNGG", "YNNNG", "NNNNG", "ic_max", "arch")
    null = {k: np.empty(N_DINUC_SHUFFLES, dtype=np.float64) for k in keys}
    for i in range(N_DINUC_SHUFFLES):
        st = _best_run_stats(neg.shuffle_preserving_mask(context, rng, mode="shuffle"))
        for k in keys:
            null[k][i] = st[k]
    z = {}
    for k in keys:
        sd = float(null[k].std(ddof=1))
        if sd < 1e-6:
            sd = 0.5 if k in ("YNNGG", "NNNGG", "YNNNG", "NNNNG") else 0.05
        z[k] = float((observed[k] - null[k].mean()) / sd)
    return z


# --------------------------------------------------------------------------------------
# The CNN ensemble
# --------------------------------------------------------------------------------------


class _Ensemble:
    """The 5-fold CNN ensemble. Built once by :func:`load`."""

    def __init__(self, models: list[Any], paths: list[str]):
        self.models = models
        self.paths = paths
        self.receptive_field = int(models[0].receptive_field)

    def __len__(self) -> int:
        return len(self.models)

    def run(self, seqs: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """(fold_logits (F,B), fold_tracks (F,B,L)) for a batch of equal-length windows."""
        import torch

        x = _onehot_batch(seqs)
        logits, tracks = [], []
        with torch.no_grad():
            for m in self.models:
                w, pos = m(x)
                logits.append(w.numpy().astype(np.float64))
                tracks.append(pos.numpy().astype(np.float32))
        return np.stack(logits), np.stack(tracks)


_DEFAULT_CKPTS = tuple(f"reports/vrrna_fold{k}.pt" for k in range(5))


def load(config: Mapping[str, Any] | None = None) -> Any:
    """Build the 5-model CNN ensemble.

    The checkpoints are bare ``OrderedDict`` state_dicts carrying **no hyperparameters, no
    fold map and no metrics**, and they are ``ch=32`` -- ``VrRNANet``'s module default
    ``ch=64`` fails ``load_state_dict`` with a size mismatch on ``stem.weight``. The four hard
    constraints on what may be done with the resulting scores are in the module docstring.
    """
    cfg = dict(config or {})
    root = Path(cfg.get("repo_root", _SRC_DIR.parent))
    paths = [str(Path(p) if Path(p).is_absolute() else root / p)
             for p in cfg.get("vrrna_checkpoints", _DEFAULT_CKPTS)]

    import torch

    torch.set_grad_enabled(False)
    model_mod = _sib("model")
    models = []
    for p in paths:
        sd = torch.load(p, map_location="cpu")
        m = model_mod.VrRNANet(ch=32, dilations=(1, 1, 5, 5, 10, 25, 25), kernel=5, dropout=0.0)
        m.load_state_dict(sd, strict=True)
        m.eval()
        models.append(m)
    return _Ensemble(models, paths)


def _handle(config: Mapping[str, Any] | None) -> _Ensemble:
    if config:
        h = (config.get("_handles") or {}).get(MODULE_NAME)
        if isinstance(h, _Ensemble):
            return h
    global _AUTO_HANDLE
    if _AUTO_HANDLE is None:
        _AUTO_HANDLE = load(config)
    return _AUTO_HANDLE


_AUTO_HANDLE: _Ensemble | None = None


# --------------------------------------------------------------------------------------
# Tract candidates and their features
# --------------------------------------------------------------------------------------


def _combine(feat: Mapping[str, float]) -> float:
    """The module's raw score: the decision function of the group-held-out logistic fit.

    Units are log-odds of the fitted pos_window-vs-within-genome-negative discriminant. It is
    NOT a calibrated probability of "a vrRNA is here" and must never be rendered as one.
    """
    x = np.array([float(feat[k]) for k in FEATURES], dtype=np.float64)
    return float(((x - _FIT_MEAN) / _FIT_SCALE) @ _FIT_COEF + _FIT_INTERCEPT)


def _combine_local(feat: Mapping[str, float]) -> float:
    """The tract-local score: the same discriminant with the window-level logit removed."""
    x = np.array([float(feat[k]) for k in _LOCAL_FEATURES], dtype=np.float64)
    return float(((x - _LOCAL_MEAN) / _LOCAL_SCALE) @ _LOCAL_COEF + _LOCAL_INTERCEPT)


def _tract_features(
    seq: str,
    start0: int,
    n_units: int,
    strand: str = "+",
    *,
    cnn_logit: float,
    track: np.ndarray | None,
    fold_tracks: np.ndarray | None,
    with_dinuc_z: bool = True,
    seed: int | None = None,
) -> dict[str, Any]:
    """Every model feature plus the reported evidence, for one candidate tract.

    ``start0``/``n_units`` are 0-based **plus-strand** offsets into ``seq``; ``strand`` is the
    strand the period-5 register was found on. All register / column / NN statistics are
    computed on the tract **in its own orientation** -- a minus-strand array is the same
    object read the other way, and NNNNG on the minus strand is CNNNN on the plus strand, so
    scanning only the plus strand silently loses half of all arrays (it lost both verified
    phiSUSP1 arrays in the first draft of this module).

    Everything is computed on the tract or on its <= ``CONTEXT_NT`` neighbourhood -- never on
    more (constraint 1).

    ``seed`` is a SALT, not the seed. The dinucleotide null is seeded from the tract's own
    canonical sequence (:func:`_content_seed`), never from its coordinate -- see constraint 6.
    Passing an int mixes it in so a caller can draw a second independent null for a
    reproducibility measurement; ``None`` (the default, and what both callers pass) means
    "content only".
    """
    end0 = start0 + 5 * n_units  # exclusive
    raw = seq[start0:end0]
    pad = max(0, (CONTEXT_NT - len(raw)) // 2)
    cs, ce = max(0, start0 - pad), min(len(seq), end0 + pad)
    raw_context = seq[cs:ce]
    tract = raw if strand == "+" else _revcomp(raw)
    context = raw_context if strand == "+" else _revcomp(raw_context)

    code = _encode(tract)
    units = code[: 5 * n_units].reshape(n_units, 5)
    ics = _column_ic(units)
    order = np.argsort(ics)
    arch = float(ics[order[-2:]].mean() - ics[order[:2]].mean())
    nn_cols = _pick_nn_columns(ics)
    nn_entropy, nn_gc, nn_top, mi_z = _nn_stats(units, nn_cols)

    # Per-register consecutive-unit counts, from the unmodified classical detector.
    periodic = _sib("vrrna_periodic")
    runs: dict[str, float] = {}
    for name, pat in periodic.REGISTERS.items():
        hit = periodic.longest_run(tract, pat)
        runs[name] = float(hit.n_units) if hit else 0.0
    runs[_SEED_REGISTER] = max(runs.get(_SEED_REGISTER, 0.0), float(n_units))

    observed = dict(runs)
    observed["ic_max"] = float(ics.max())
    observed["arch"] = arch
    # CONTENT-DERIVED, COORDINATE-FREE, REVCOMP-INVARIANT. Never seed from start0.
    null_seed = _content_seed(tract, salt=0 if seed is None else int(seed))
    z = (_null_z(context, observed, seed=null_seed) if with_dinuc_z
         else {k: 0.0 for k in ("YNNGG", "NNNGG", "YNNNG", "NNNNG", "ic_max", "arch")})

    if track is not None and end0 <= len(track):
        seg = track[start0:end0]
        tmax = float(seg.max()) if seg.size else float("nan")
        tmean = float(seg.mean()) if seg.size else float("nan")
        peak = int(start0 + int(np.argmax(seg))) if seg.size else -1
    else:
        tmax = tmean = 0.0
        peak = -1
    if fold_tracks is not None and end0 <= fold_tracks.shape[-1]:
        per_fold = fold_tracks[:, start0:end0].max(axis=-1)
        fold_sd = float(per_fold.std(ddof=1)) if per_fold.size > 1 else 0.0
    else:
        fold_sd = 0.0

    feat = {
        "cnn_logit": float(cnn_logit),
        "cnn_track_max": tmax,
        "z_run_YNNGG": z["YNNGG"],
        "z_run_NNNGG": z["NNNGG"],
        "z_run_YNNNG": z["YNNNG"],
        "z_run_NNNNG": z["NNNNG"],
        "z_ic_max": z["ic_max"],
        "z_arch": z["arch"],
        "adjacent_nn_mi_z": float(mi_z),
    }
    extra = {
        "start0": start0,
        "end0": end0 - 1,
        "n_units": n_units,
        "seed_strand": strand,
        "null_seed": int(null_seed),
        "n_dinuc_shuffles": int(N_DINUC_SHUFFLES) if with_dinuc_z else 0,
        # EVIDENCE_ONLY: reported, never scored (GC-monotone -- see _null_z).
        "run_YNNGG": runs["YNNGG"], "run_NNNGG": runs["NNNGG"],
        "run_YNNNG": runs["YNNNG"], "run_NNNNG": runs["NNNNG"],
        "ic_max": float(ics.max()),
        "arch_score": arch,
        "nn_entropy": float(nn_entropy),
        # Reported register = the longest run, ties broken toward the MORE SPECIFIC register.
        # Reported, never gated on: the canonical YNNGG is the weakest signal available
        # (AUC 0.629 vs 0.769 for NNNNG), so a YNNGG label is not a confidence upgrade.
        "register": max(_REGISTER_SPECIFICITY, key=lambda r: (runs[r], _REGISTER_SPECIFICITY[r])),
        "gc": _gc(tract),
        "gc_context": _gc(context),
        "ic_col1": float(ics[0]), "ic_col2": float(ics[1]), "ic_col3": float(ics[2]),
        "ic_col4": float(ics[3]), "ic_col5": float(ics[4]),
        "nn_columns": f"{nn_cols[0] + 1},{nn_cols[1] + 1}",
        "nn_gc": nn_gc,
        "nn_top_dinuc": float(nn_top),
        "cnn_track_mean": tmean,
        "cnn_fold_sd": fold_sd,
        "peak_offset0": peak,
        "tract_len": len(tract),
        "context_len": len(context),
    }
    extra["local_score"] = _combine_local(feat)
    return {"features": feat, "extra": extra, "score": _combine(feat)}


def _candidates(seq: str) -> list[tuple[int, int, str]]:
    """Seed tracts on BOTH strands: maximal NNNNG runs of >= MIN_SEED_UNITS units.

    Returns ``(start0, n_units, strand)`` with ``start0`` always in **plus-strand** 0-based
    coordinates. NNNNG is the superset register (see ``_REGISTERS``), so this loses no
    YNNGG / NNNGG / YNNNG tract on the strand it scans -- but the register is *not*
    strand-symmetric (revcomp(NNNNG) = CNNNN), so both strands must be scanned. Both
    verified phiSUSP1 arrays are on the minus strand.

    MIN_SEED_UNITS = 4 is the paper's floor, used here ONLY to enumerate candidates; on
    composition-matched shuffles it fires at FPR 0.990 and is never a call (constraint 3).
    """
    reg = _REGISTERS[_SEED_REGISTER]
    out: list[tuple[int, int, str]] = []
    out += [(s, n, "+") for s, n in _maximal_runs(_register_mask(_encode(seq), reg),
                                                  MIN_SEED_UNITS)]
    L = len(seq)
    rc = _revcomp(seq)
    out += [(L - (s + 5 * n), n, "-") for s, n in
            _maximal_runs(_register_mask(_encode(rc), reg), MIN_SEED_UNITS)]
    return out


def window_features(
    seq: str,
    *,
    ensemble: _Ensemble | None = None,
    config: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Score ONE window (<= ~2 kb) and return its candidate tracts with full evidence.

    This is the unit the module is fitted and evaluated on, and it shares
    :func:`_tract_features` with :func:`score`, so the training-time and inference-time
    feature computations are literally the same code path.

    Returns ``{"score", "features", "extra", "candidates", "n_candidates", "cnn_logit",
    "cnn_fold_sd_window"}``. ``candidates`` is every shortlisted tract, descending by score,
    so a refit of the discriminant can be evaluated without re-running the CNN.
    ``score = -inf`` and ``features = None`` when the window has no candidate tract at all.

    ``seed`` is a SALT for the dinucleotide null, not the seed: the null is seeded from each
    tract's own canonical sequence (:func:`_content_seed`). ``None`` -- the default, and the
    only value production uses -- means "content only". Passing an int draws a second,
    independent null, which is how the seed-to-seed spread reported in
    ``reports/vrrna_module_eval.json /reproducibility`` was measured.
    """
    ens = ensemble if ensemble is not None else _handle(config)
    fold_logits, fold_tracks = ens.run([seq])
    logits = fold_logits[:, 0]
    tracks = fold_tracks[:, 0, :]
    cnn_logit = float(logits.mean())
    win_sd = float(logits.std(ddof=1))
    track = tracks.mean(axis=0)

    cands = _candidates(seq)
    out: dict[str, Any] = {
        "score": float("-inf"),
        "features": None,
        "extra": None,
        "candidates": [],
        "n_candidates": len(cands),
        "cnn_logit": cnn_logit,
        "cnn_fold_sd_window": win_sd,
    }
    if not cands:
        return out

    cheap = []
    for s0, n, st in cands:
        seg = track[s0 : s0 + 5 * n]
        cheap.append((float(seg.max()) if seg.size else -99.0, n, s0, st))
    # Shortlist by unit count then local CNN elevation -- a COEFFICIENT-FREE ranking, so the
    # candidate set does not move when the discriminant is refitted.
    cheap.sort(key=lambda t: (t[1], t[0]), reverse=True)
    shortlist = cheap[:MAX_SEEDS_PER_WINDOW]

    scored = [
        _tract_features(seq, s0, n, st, cnn_logit=cnn_logit, track=track, fold_tracks=tracks,
                        with_dinuc_z=True, seed=seed)
        for _, n, s0, st in shortlist
    ]
    scored.sort(key=lambda d: d["score"], reverse=True)
    best = scored[0]
    out["score"] = best["score"]
    out["features"] = best["features"]
    out["extra"] = best["extra"]
    out["candidates"] = scored
    return out


# --------------------------------------------------------------------------------------
# Orientation (constraint 4)
# --------------------------------------------------------------------------------------


def _orientation(tract: str, seed_strand: str) -> tuple[str, str, float, float]:
    """(strand, orientation_label, clean_frac_plus, clean_frac_minus).

    TWO INDEPENDENT INTRINSIC SIGNALS, both from the sequence and neither from metadata
    (every array-strand metadata field in this project is constant -- M6):

    * ``seed_strand``: the strand the period-5 G-anchor register was found on. NNNNG is not
      strand-symmetric (its reverse complement is CNNNN), so this is real information.
    * the indel-aware YNNGG unit parse (``src/vrrna_unit_hmm.parse_units``, the
      ``orient_and_parse`` pattern from ``src/stage1_build_per_unit_table.py``): whichever
      orientation yields the higher conforming fraction.

    They are reconciled rather than one being trusted blindly. Disagreement, or a parse
    delta below 0.02, yields ``"."`` / ``"ambiguous"``.

    ``parse_units`` is O(L^2) pure Python (0.26 s at 500 nt), so it is called on the tract
    only -- never on a window or a contig -- and only for tracts that are actually emitted.
    """
    hmm = _sib("vrrna_unit_hmm")
    _, _, fp, _ = hmm.parse_units(tract)
    _, _, fm, _ = hmm.parse_units(_revcomp(tract))
    if abs(fp - fm) < 0.02:
        return seed_strand, "seed_register_only", float(fp), float(fm)
    parse_strand = "+" if fp > fm else "-"
    if parse_strand == seed_strand:
        return seed_strand, "concordant", float(fp), float(fm)
    return ".", "ambiguous", float(fp), float(fm)


# --------------------------------------------------------------------------------------
# The public entry point
# --------------------------------------------------------------------------------------


def _censored(contig: ContigSeq, reason: str) -> list[ComponentCall]:
    return [
        ComponentCall(
            component="vrrna", present=False, start=None, end=None, strand=".",
            score=-99.0, confidence=None, calibrated=False,
            evidence={
                "gc": contig.gc, "gc_contig": contig.gc, "status": STATUS_CENSORED,
                "reason": reason, "contig_length": contig.length,
                "receptive_field": RECEPTIVE_FIELD, "window_size": WINDOW_SIZE,
            },
        )
    ]


def _overlaps_cds(start1: int, end1: int, orfs: Sequence[OrfRecord]) -> bool:
    """R7b: an array inside a called CDS is a category error, not a weak call.

    ENFORCED as a gate since Cycle 20 (:data:`R7B_ENFORCED`); before that this docstring
    asserted a condition the module did not apply. It is only meaningful when ORFs were
    actually supplied -- with ``orfs=()`` the answer is False for the trivial reason that
    nothing was searched, which is why ``evidence["r7b_evaluated"]`` is emitted alongside.
    """
    return any(o.start <= end1 and start1 <= o.end for o in orfs)


def _dist_anchor(start1: int, end1: int, anchors: Sequence[ComponentCall]) -> int | None:
    best: int | None = None
    for a in anchors:
        if a.start is None or a.end is None:
            continue
        if a.start <= end1 and start1 <= a.end:
            d = 0
        else:
            d = a.start - end1 if a.start > end1 else start1 - a.end
        best = d if best is None else min(best, d)
    return best


def _window_spans(length: int, size: int, step: int) -> list[tuple[int, int]]:
    """1-based inclusive scan windows, **mirror-symmetric by construction**.

    ``seqio.iter_window_spans`` lays windows out left-to-right on a fixed ``step`` grid and
    then adds one flush-RIGHT tail window. That layout is not symmetric under reversal unless
    ``(length - size) % step == 0``: reverse-complement the contig and every interior window
    lands on a different set of bases, so the stitched per-nucleotide track and the per-window
    logit both change, and with them the score of tracts that did not move at all. That is a
    coordinate-system dependency of exactly the kind constraint 6 forbids.

    Here the same NUMBER of windows is spread evenly over ``[0, length - size]`` and the
    mirror of every start is forced into the set, so the span multiset satisfies
    ``{(s, e)} == {(length - e + 1, length - s + 1)}`` exactly. Even spreading means the
    mirror is already present for all but a handful of starts (rounding half-integers), so
    the cost over ``iter_window_spans`` is a few percent more windows, not double: on
    phiSUSP1 (90,743 bp) 175 -> 182 windows. Step and size are unchanged in spirit -- the
    realised spacing is ``(length - size) / (n - 1)``, which differs from ``step`` by less
    than one step by construction.
    """
    if length <= size:
        return [(1, length)]
    span = length - size
    n = span // step + 1 + (1 if span % step else 0)
    starts: set[int] = set()
    for i in range(n):
        s = (2 * i * span + (n - 1)) // (2 * (n - 1))  # round-half-up of i*span/(n-1)
        starts.add(s)
        starts.add(span - s)                           # force the mirror in
    return [(s + 1, s + size) for s in sorted(starts)]


def score(
    contig: ContigSeq,
    orfs: Sequence[OrfRecord],
    *,
    anchors: Sequence[ComponentCall] = (),
    config: Mapping[str, Any] | None = None,
) -> list[ComponentCall]:
    """Localize candidate vrRNA tracts on one contig. Pure function; never raises on bad input.

    The scan is a 2,048 nt / 512 nt sliding window (constraint 1). Per-nucleotide ensemble
    logits are stitched into a contig-length track by averaging every window that covers each
    base; candidate tracts are the maximal period-5 NNNNG runs on BOTH strands; each is scored
    by the 9-feature discriminant in :data:`FEATURES`; overlapping tracts are collapsed,
    keeping the highest-scoring one.

    ``score`` is the raw uncalibrated discriminant (log-odds units of the fitted
    pos-vs-within-genome-negative task). ``confidence`` is always None and ``calibrated``
    always False. ``present`` requires BOTH ``score >= CALL_THRESHOLD`` (window-level
    justification) and ``evidence["tract_local_score"] >= CALL_THRESHOLD_LOCAL``
    (tract-level justification), each threshold being the 99th percentile of its own score on
    length-matched dinucleotide-shuffled windows.

    Returns at most ``config["vrrna_max_calls"]`` (default 8) non-overlapping calls, descending
    by score. A contig with candidates but nothing above :data:`REPORT_FLOOR` still gets one
    ``present=False`` OBSERVED call carrying the best candidate's evidence, so that "we looked
    and found nothing" is distinguishable from "we did not look" (which is CENSORED).
    """
    if contig.length < RECEPTIVE_FIELD:
        return _censored(contig, f"contig shorter than the {RECEPTIVE_FIELD} nt receptive field")
    if contig.gc is None or contig.n_frac >= 0.99:
        return _censored(contig, "no unambiguous sequence to score")

    cfg = dict(config or {})
    abstain_gc = float(cfg.get("vrrna_abstain_gc", ABSTAIN_GC_ABOVE))
    r7b_enforced = bool(cfg.get("vrrna_enforce_r7b", R7B_ENFORCED))
    ens = _handle(config)

    win = min(WINDOW_SIZE, contig.length)
    spans = _window_spans(contig.length, win, WINDOW_STEP)

    track_sum = np.zeros((len(ens), contig.length), dtype=np.float64)
    track_n = np.zeros(contig.length, dtype=np.float64)
    win_logit = np.full(contig.length, -99.0, dtype=np.float64)
    win_sd = np.zeros(contig.length, dtype=np.float64)

    batch = int(cfg.get("vrrna_batch", 16))
    for i in range(0, len(spans), batch):
        chunk = spans[i : i + batch]
        seqs = [contig.seq[s - 1 : e] for s, e in chunk]
        fold_logits, fold_tracks = ens.run(seqs)
        for j, (s, e) in enumerate(chunk):
            track_sum[:, s - 1 : e] += fold_tracks[:, j, :]
            track_n[s - 1 : e] += 1.0
            lg = float(fold_logits[:, j].mean())
            sd = float(fold_logits[:, j].std(ddof=1))
            better = win_logit[s - 1 : e] < lg
            seg_l = win_logit[s - 1 : e]
            seg_s = win_sd[s - 1 : e]
            seg_l[better] = lg
            seg_s[better] = sd
            win_logit[s - 1 : e] = seg_l
            win_sd[s - 1 : e] = seg_s

    track_n[track_n == 0] = 1.0
    fold_tracks_full = (track_sum / track_n).astype(np.float32)
    track = fold_tracks_full.mean(axis=0)

    seeds = _candidates(contig.seq)
    if not seeds:
        return [
            ComponentCall(
                component="vrrna", present=False, start=None, end=None, strand=".",
                score=-99.0, confidence=None, calibrated=False,
                evidence={
                    "gc": contig.gc, "gc_contig": contig.gc, "status": STATUS_OBSERVED,
                    "reason": f"no period-5 {_SEED_REGISTER} run of >= {MIN_SEED_UNITS} units",
                    "n_candidates": 0, "contig_length": contig.length,
                    "cnn_track_max": float(track.max()),
                    "window_size": win, "window_step": WINDOW_STEP,
                },
            )
        ]

    # Shortlist is COEFFICIENT-FREE -- the union of the top-N seeds by unit count and the
    # top-N by local CNN elevation -- so refitting the discriminant cannot silently change
    # which tracts were ever considered. Neither criterion alone is allowed to dominate:
    # ranking by units alone re-creates the FPR-0.990 detector, ranking by CNN alone throws
    # away the only feature with an explicit periodic inductive bias.
    # Scale the shortlist with contig length so a long contig is not under-searched.
    #
    # EVERY ORDERING KEY BELOW IS REVERSE-COMPLEMENT INVARIANT. A sort whose ties are broken
    # by enumeration order is not: reverse-complementing the contig renumbers every seed, so
    # a tie broken by position silently changes which tracts are featurized at all. The final
    # tiebreak is therefore the tract's own content hash (:func:`_content_seed`), which is the
    # same number read from either strand.
    n_full = int(cfg.get("vrrna_full_eval", max(12, contig.length // 5000)))

    def _seed_stats(sn: tuple[int, int, str]) -> tuple[float, int]:
        s0, n, st = sn
        seg = track[s0 : s0 + 5 * n]
        tmax = float(seg.max()) if seg.size else -99.0
        # _content_seed canonicalises, so the same physical tract hashes identically whichever
        # strand it was seeded on and whichever strand the contig was read from.
        return tmax, _content_seed(contig.seq[s0 : s0 + 5 * n])

    stats = {sn: _seed_stats(sn) for sn in seeds}
    by_units = sorted(seeds, key=lambda sn: (sn[1], stats[sn][0], stats[sn][1]),
                      reverse=True)[:n_full]
    by_cnn = sorted(seeds, key=lambda sn: (stats[sn][0], sn[1], stats[sn][1]),
                    reverse=True)[:n_full]
    shortlist = list(dict.fromkeys(by_units + by_cnn))

    results = [
        # seed=None: the dinucleotide null is seeded from the tract's CONTENT, never from
        # ``s0``. Seeding from the offset made the whole module coordinate-dependent and
        # therefore not reverse-complement stable (Loop-1 MAJOR). See _content_seed.
        #
        # cnn_logit is the max of the window logit over the WHOLE tract, not its value at the
        # tract's first base: ``win_logit[s0]`` reads the plus-strand START, and under a
        # reverse complement a tract's start becomes its end, so the single-base lookup made
        # the window feature itself strand-dependent.
        _tract_features(contig.seq, s0, n, st,
                        cnn_logit=float(win_logit[s0 : s0 + 5 * n].max()), track=track,
                        fold_tracks=fold_tracks_full, with_dinuc_z=True, seed=None)
        for s0, n, st in shortlist
    ]
    results.sort(key=lambda d: (d["score"], d["extra"]["null_seed"]), reverse=True)

    calls: list[ComponentCall] = []
    taken: list[tuple[int, int]] = []
    for r in results:
        if r["score"] < REPORT_FLOOR:
            continue
        s0, e0 = r["extra"]["start0"], r["extra"]["end0"]
        if any(s0 <= te and ts <= e0 for ts, te in taken):
            continue
        taken.append((s0, e0))
        calls.append(_tract_to_call(contig, orfs, anchors, r, track, ens,
                                    abstain_gc=abstain_gc, r7b_enforced=r7b_enforced))
        if len(calls) >= int(cfg.get("vrrna_max_calls", 8)):
            break

    if not calls:
        calls = [_tract_to_call(contig, orfs, anchors, results[0], track, ens,
                                force_negative=True, abstain_gc=abstain_gc,
                                r7b_enforced=r7b_enforced)]
    return calls


def _tract_to_call(
    contig: ContigSeq,
    orfs: Sequence[OrfRecord],
    anchors: Sequence[ComponentCall],
    r: Mapping[str, Any],
    track: np.ndarray,
    ens: _Ensemble,
    *,
    force_negative: bool = False,
    abstain_gc: float = ABSTAIN_GC_ABOVE,
    r7b_enforced: bool = R7B_ENFORCED,
) -> ComponentCall:
    """0-based tract -> 1-based inclusive ComponentCall. The ONLY coordinate conversion."""
    ex = dict(r["extra"])
    feat = dict(r["features"])
    start1 = ex["start0"] + 1
    end1 = ex["end0"] + 1
    raw = contig.seq[ex["start0"] : ex["end0"] + 1]
    seed_strand = ex.get("seed_strand", "+")
    tract = raw if seed_strand == "+" else _revcomp(raw)
    strand, orient_label, cf_plus, cf_minus = _orientation(tract, "+")
    if seed_strand == "-":
        strand = {"+": "-", "-": "+", ".": "."}[strand]
        cf_plus, cf_minus = cf_minus, cf_plus

    # A call needs BOTH a window-level and a tract-local justification (see _LOCAL_*).
    present = (
        (not force_negative)
        and float(r["score"]) >= CALL_THRESHOLD
        and float(ex["local_score"]) >= CALL_THRESHOLD_LOCAL
    )
    status = STATUS_OBSERVED
    abstained = False
    reason: str | None = None

    # R7b -- A REAL GATE (:data:`R7B_ENFORCED`), evaluated only where ORFs were supplied.
    dist_anchor = _dist_anchor(start1, end1, anchors)
    overlaps_cds = _overlaps_cds(start1, end1, orfs)
    r7b_evaluated = len(orfs) > 0
    if r7b_enforced and r7b_evaluated and overlaps_cds and present:
        present = False
        reason = "R7b_cds_overlap"

    if ex["gc"] is not None and float(ex["gc"]) > abstain_gc:
        # Enforced abstention, NOT a negative call (types.py: UNEVALUATED means the test was
        # not evaluable here). See ABSTAIN_GC_ABOVE. It outranks R7b in the reported status
        # because an abstention says "not evaluable", which is strictly weaker than the
        # negative R7b would have recorded.
        abstained = True
        present = False
        status = STATUS_UNEVALUATED
        reason = "GC_abstention"
    evidence: dict[str, Any] = {
        "gc": ex["gc"],
        "gc_context": ex["gc_context"],
        "gc_contig": contig.gc,
        "gc_excess": (None if (ex["gc"] is None or contig.gc is None)
                      else round(float(ex["gc"]) - float(contig.gc), 4)),
        "status": status,
        "abstained": abstained,
        "abstain_gc_above": abstain_gc,
        "window_start": max(1, start1 - CONTEXT_NT // 2),
        "window_end": min(contig.length, end1 + CONTEXT_NT // 2),
        "register": ex["register"],
        # GRADED, never thresholded at 4 -- the published >=4 criterion is TPR 0.993 /
        # FPR 0.990 on composition-matched shuffles (constraint 3).
        "unit_run": ex["n_units"],
        "tract_len": ex["tract_len"],
        "arch_score": ex["arch_score"],
        "ic_col1": ex["ic_col1"], "ic_col2": ex["ic_col2"], "ic_col3": ex["ic_col3"],
        "ic_col4": ex["ic_col4"], "ic_col5": ex["ic_col5"],
        "ic_max": ex["ic_max"],
        "nn_columns": ex["nn_columns"],
        "nn_entropy": ex["nn_entropy"],
        "nn_gc": ex["nn_gc"],
        "nn_top_dinuc": ex["nn_top_dinuc"],
        "adjacent_nn_mi_z": feat["adjacent_nn_mi_z"],
        # The dinucleotide-null z-scores: a FEATURE, never a veto.
        "dinuc_shuffle_z_NNNNG": feat["z_run_NNNNG"],
        "dinuc_shuffle_z_YNNGG": feat["z_run_YNNGG"],
        "dinuc_shuffle_z_NNNGG": feat["z_run_NNNGG"],
        "dinuc_shuffle_z_YNNNG": feat["z_run_YNNNG"],
        "dinuc_shuffle_z_ic_max": feat["z_ic_max"],
        "dinuc_shuffle_z_arch": feat["z_arch"],
        "run_YNNGG": ex["run_YNNGG"], "run_NNNGG": ex["run_NNNGG"],
        "run_YNNNG": ex["run_YNNNG"], "run_NNNNG": ex["run_NNNNG"],
        "cnn_logit": feat["cnn_logit"],
        "cnn_track_max": feat["cnn_track_max"],
        "cnn_track_mean": ex["cnn_track_mean"],
        "cnn_fold_sd": ex["cnn_fold_sd"],
        "cnn_n_folds": len(ens),
        # UNSUPERVISED: there is no per-base vrRNA ground truth (usable curated n=1), so the
        # per-position peak is a LOCALIZATION HYPOTHESIS, never a called coordinate.
        "peak_hypothesis_pos": ex["peak_offset0"] + 1 if ex["peak_offset0"] >= 0 else None,
        "peak_is_hypothesis": True,
        "orientation": orient_label,
        "seed_strand": seed_strand,
        "clean_frac_plus": cf_plus,
        "clean_frac_minus": cf_minus,
        # --- R7 (MODULE_SPEC 3.1). R7b is a GATE; R7a is a graded prior. ---
        "dist_anchor": dist_anchor,
        "overlaps_cds": overlaps_cds,
        "r7b_enforced": bool(r7b_enforced),
        "r7b_evaluated": bool(r7b_evaluated),
        "r7b_cds_overlap": bool(overlaps_cds) if r7b_evaluated else None,
        # R7a is REPORTED, NEVER GATED -- [UNDEFENDABLE] ceiling, empirical p90 = 4,466 bp.
        # None means "no vipr anchor was supplied", which is not the same as "too far".
        "r7a_max_anchor_bp": R7A_MAX_ANCHOR_BP,
        "r7a_within_3kb": (None if dist_anchor is None
                           else bool(dist_anchor <= R7A_MAX_ANCHOR_BP)),
        "r7a_enforced": False,
        "call_blocked_by": reason,
        "tract_local_score": ex["local_score"],
        "call_threshold": CALL_THRESHOLD,
        "call_threshold_local": CALL_THRESHOLD_LOCAL,
        "n_dinuc_shuffles": ex.get("n_dinuc_shuffles", N_DINUC_SHUFFLES),
        "null_seed": ex.get("null_seed"),
        "null_seed_provenance": "blake2b(min(tract, revcomp(tract))) -- content, not coordinate",
        # The 0-based phase of the tract start within the plus-strand period-5 scanning
        # frame. Reported because the module's NNNNG seed register has a different unit
        # BOUNDARY phase from the paper's YNNGG, so a span can be shifted by 1-4 bp against a
        # published annotation without either being wrong. See the COORDINATES docstring.
        "register_phase": int(ex["start0"] % 5),
        "score_units": "uncalibrated log-odds of the fitted pos-vs-within-genome discriminant",
    }
    return ComponentCall(
        component="vrrna",
        present=bool(present),
        start=start1,
        end=end1,
        strand=strand,
        score=float(r["score"]),
        confidence=None,
        calibrated=False,
        evidence=evidence,
    )


# --------------------------------------------------------------------------------------
# Smoke test
# --------------------------------------------------------------------------------------


def _smoke() -> None:  # pragma: no cover
    import sys
    import time

    sys.path.insert(0, str(_SRC_DIR))
    from . import seqio as sio

    root = _SRC_DIR.parent
    print(f"# vhd.vrrna smoke test  (CALIBRATED={CALIBRATED}, threshold={CALL_THRESHOLD})")

    # 1. the vectorized encoder must be bit-identical to src.model.encode_onehot
    import torch

    mm = _sib("model")
    s = "ACGTNNACGTRYACGT" * 4
    a = mm.encode_onehot(s)
    b = _onehot_batch([s])[0]
    print(f"encoder identical to src.model.encode_onehot: {bool(torch.equal(a, b))}")

    ens = load()
    print(f"ensemble: {len(ens)} folds, receptive_field={ens.receptive_field}")

    path = root / "data/raw/testgenomes/phiSUSP1_NC_028808.2.fna"
    if not path.exists():
        print(f"(missing {path}; skipping genome test)")
        return
    contig = next(iter(sio.read_fasta(path)))
    t0 = time.time()
    calls = score(contig, [], config={"_handles": {MODULE_NAME: ens}})
    dt = time.time() - t0
    print(f"{contig.contig_id}: {contig.length} bp, gc={contig.gc:.4f}, {dt:.1f}s, "
          f"{len(calls)} calls")
    known = {"vrRNA-A": (27890, 27969), "vrRNA-B": (29170, 29229)}
    for c in sorted(calls, key=lambda c: -c.score)[:8]:
        tag = [k for k, (s1, e1) in known.items()
               if c.start is not None and c.start <= e1 and s1 <= c.end]
        print(f"  {c.start}-{c.end} {c.strand} score={c.score:+.3f} present={c.present} "
              f"reg={c.evidence['register']} units={c.evidence['unit_run']} "
              f"gc={c.evidence['gc']:.3f} conf={c.confidence_label} {'<< ' + ','.join(tag) if tag else ''}")


if __name__ == "__main__":  # pragma: no cover
    _smoke()
