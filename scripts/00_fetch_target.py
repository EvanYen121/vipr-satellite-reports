#!/usr/bin/env python3
"""00: fetch the phiSUSP1 target genome + annotation from NCBI into data/.

The accession is not printed anywhere in the VIPR preprints; it was identified from the
methods' `SUSP1-phi` naming matching the NCBI organism name `Escherichia phage phiSUSP1`,
then confirmed by locating the VIPR array in the sequence (see 01_scan_arrays.py).

Outputs (gitignored, re-fetchable):
  data/phiSUSP1.fna   nucleotide FASTA
  data/phiSUSP1.gb    GenBank flatfile (CDS annotation for hit mapping)
"""
import os, time, urllib.parse, urllib.request

ACC = "NC_028808.2"          # RefSeq; GenBank equivalent is KT454805.2
ORGANISM = "Escherichia phage phiSUSP1"
TAXID = 1718606
EXPECT_LEN = 90743

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def efetch(rettype, dest):
    q = urllib.parse.urlencode(
        {"db": "nuccore", "id": ACC, "rettype": rettype, "retmode": "text"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"{EUTILS}?{q}", timeout=120) as r:
                body = r.read().decode()
            break
        except Exception as e:                       # transient NCBI 429/5xx
            if attempt == 2:
                raise
            print(f"      retry {attempt + 1}/2 after {e}")
            time.sleep(3 * (attempt + 1))
    if len(body) < 100:
        raise SystemExit(f"NCBI returned {len(body)} bytes for {rettype} - refusing to write")
    with open(dest, "w") as fh:
        fh.write(body)
    return body


os.makedirs(DATA, exist_ok=True)

print(f"[1/3] fetching {ACC} ({ORGANISM}, taxid {TAXID}) FASTA ...")
fasta = efetch("fasta", os.path.join(DATA, "phiSUSP1.fna"))
seq = "".join(l.strip() for l in fasta.splitlines() if not l.startswith(">"))

print("[2/3] fetching GenBank flatfile ...")
efetch("gb", os.path.join(DATA, "phiSUSP1.gb"))

print("[3/3] verifying ...")
print(f"      length: {len(seq):,} bp (expected {EXPECT_LEN:,})")
assert len(seq) == EXPECT_LEN, f"length mismatch - NCBI record may have been updated past {ACC}"
non_acgt = set(seq.upper()) - set("ACGT")
print(f"      non-ACGT characters: {sorted(non_acgt) or 'none'}")
print(f"      GC: {100 * sum(seq.upper().count(b) for b in 'GC') / len(seq):.1f}%")
print("      OK -> data/phiSUSP1.fna, data/phiSUSP1.gb")
