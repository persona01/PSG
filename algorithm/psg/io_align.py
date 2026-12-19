"""
Coordinate, Chromosome, Recombination-Zone, and Sample-ID Alignment Utilities
=============================================================================
Defuses local raw-data alignment landmines:
1. Unifies 3 incompatible wheat chromosome conventions:
   VCF ('chr1A'..'chr7D') <-> GTF ('1A'..'7D') <-> PLINK/BED integers (1..21).
2. Assigns IWGSC RefSeq v1.0/v1.1 physical coordinates into recombination zones
   (R1, R2a, C, R2b, R3) per Choulet et al. / IWGSC Science 2018 boundaries.
3. Aligns WatSeq 1,051 VCF sample IDs to MOESM4::S1 / phenotype tables without
   triggering the case-collision bug between 'Claire' (WGED0193) and 'claire' (PANG0005).
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Mapping, Optional, Tuple
import numpy as np

# Canonical IWGSC 21-chromosome order matching Ensembl/PLINK integer encoding 1..21
WHEAT_CHROM_ORDER: Tuple[str, ...] = tuple(
    f"{i}{sub}" for i in range(1, 8) for sub in ("A", "B", "D")
)
WHEAT_TO_INT: Dict[str, int] = {c: idx + 1 for idx, c in enumerate(WHEAT_CHROM_ORDER)}
INT_TO_WHEAT: Dict[int, str] = {idx + 1: c for idx, c in enumerate(WHEAT_CHROM_ORDER)}

# IWGSC RefSeq v1.0 chromosome physical lengths (bp) & approximate R1/R2a/C/R2b/R3 boundaries (Mb)
# Reference: IWGSC (Science 2018) Table S10 / Ramirez-Gonzalez et al. (Science 2018)
IWGSC_ZONE_BOUNDARIES_MB: Dict[str, Tuple[float, float, float, float]] = {
    "1A": (27.0, 213.0, 387.0, 558.0),
    "1B": (40.0, 237.0, 449.0, 646.0),
    "1D": (25.0, 170.0, 323.0, 463.0),
    "2A": (37.0, 297.0, 520.0, 735.0),
    "2B": (46.0, 295.0, 535.0, 756.0),
    "2D": (31.0, 235.0, 430.0, 613.0),
    "3A": (38.0, 267.0, 495.0, 706.0),
    "3B": (52.0, 295.0, 545.0, 779.0),
    "3D": (30.0, 215.0, 405.0, 578.0),
    "4A": (38.0, 270.0, 510.0, 705.0),
    "4B": (35.0, 240.0, 450.0, 635.0),
    "4D": (24.0, 180.0, 340.0, 480.0),
    "5A": (36.0, 245.0, 460.0, 668.0),
    "5B": (40.0, 245.0, 465.0, 670.0),
    "5D": (28.0, 195.0, 375.0, 532.0),
    "6A": (32.0, 215.0, 415.0, 583.0),
    "6B": (42.0, 255.0, 475.0, 680.0),
    "6D": (24.0, 165.0, 315.0, 445.0),
    "7A": (42.0, 270.0, 495.0, 695.0),
    "7B": (45.0, 275.0, 505.0, 708.0),
    "7D": (35.0, 230.0, 425.0, 602.0),
}

# Explicit 10+Genome & typo mappings discovered during local WatSeq MOESM4::S1 audit
WATSEQ_EXPLICIT_NAME_TO_VCF: Dict[str, str] = {
    "Chinese Spring*": "Chinese_Spring",
    "Chinese Spring": "Chinese_Spring",
    "ArinaLrFor*": "ArinaLrFor",
    "Cadenza*": "cadenza",
    "CDC Landmark*": "landmark",
    "CDC Stanley*": "stanley",
    "Claire (10+Pan)*": "claire",  # Distinct from modern cultivar 'Claire' (WGED0193)!
    "Claire": "Claire",
    "Jagger*": "Jagger",
    "Julius*": "Julius",
    "Lancer*": "lancer",
    "Mace*": "mace",
    "Norin 61*": "Norin",
    "Paragon*": "paragon",
    "PI190962*(spelt wheat)": "spelt",
    "Robigus*": "robigus",
    "SY Mattis*": "SYMattis",
    "Weebill 1*": "weebil",
    "Capitaine": "Capitiane",
    "Wyalkatchem": "Wyalkatatchen",
    "Pamyat Azieva": "Pamyat",
}


def normalize_wheat_chrom(chrom: str | int, target: str = "short") -> str | int:
    """
    Convert any wheat chromosome label ('chr1A', '1A', 1, '1') to target format:
    - 'short': '1A'..'7D'
    - 'vcf':   'chr1A'..'chr7D'
    - 'int':   1..21
    """
    if isinstance(chrom, (int, np.integer)):
        c_int = int(chrom)
        if c_int not in INT_TO_WHEAT:
            raise ValueError(f"Invalid integer wheat chromosome: {chrom}")
        short = INT_TO_WHEAT[c_int]
    else:
        s = str(chrom).strip()
        if s.isdigit():
            c_int = int(s)
            if c_int not in INT_TO_WHEAT:
                raise ValueError(f"Invalid numeric wheat chromosome: {chrom}")
            short = INT_TO_WHEAT[c_int]
        else:
            short = re.sub(r"^(chr|Chr|CHR)", "", s).upper()
            if short not in WHEAT_TO_INT:
                raise ValueError(f"Unrecognized wheat chromosome: {chrom}")

    if target == "short":
        return short
    if target == "vcf":
        return f"chr{short}"
    if target == "int":
        return WHEAT_TO_INT[short]
    raise ValueError(f"Unknown target format '{target}' (expected 'short', 'vcf', or 'int').")


def classify_wheat_recomb_zone(chrom: str | int, pos_bp: float | np.ndarray) -> str | np.ndarray:
    """
    Classify physical position(s) (bp) on a wheat chromosome into IWGSC recombination zones:
    'R1' (distal short arm), 'R2a', 'C' (pericentromere), 'R2b', 'R3' (distal long arm).
    """
    short = str(normalize_wheat_chrom(chrom, target="short"))
    b1, b2, b3, b4 = IWGSC_ZONE_BOUNDARIES_MB[short]
    pos_mb = np.asarray(pos_bp, dtype=np.float64) / 1e6

    zones = np.full(pos_mb.shape, "R3", dtype="<U3")
    zones[pos_mb < b4] = "R2b"
    zones[pos_mb < b3] = "C"
    zones[pos_mb < b2] = "R2a"
    zones[pos_mb < b1] = "R1"

    if np.ndim(pos_bp) == 0:
        return str(zones.item())
    return zones


def align_watseq_sample_ids(
    query_names: Iterable[str],
    vcf_sample_ids: Iterable[str],
    storcode_to_accession: Optional[Mapping[str, str]] = None,
) -> Dict[str, Optional[str]]:
    """
    Collision-safe bijection mapper from WatSeq metadata/phenotype names to VCF sample IDs.
    Strictly preserves case distinction between 'Claire' (WGED0193) and 'claire' (PANG0005).
    """
    vcf_set = set(vcf_sample_ids)

    # Build sanitized lookup only for non-colliding canonical keys
    def _canon(x: str) -> str:
        return re.sub(r"[^a-z0-9]", "", x.lower())

    canon_buckets: Dict[str, List[str]] = {}
    for vid in vcf_set:
        canon_buckets.setdefault(_canon(vid), []).append(vid)
    unique_canon_to_vcf = {k: v[0] for k, v in canon_buckets.items() if len(v) == 1}

    mapped: Dict[str, Optional[str]] = {}
    for raw in query_names:
        q = str(raw).strip()
        if q in vcf_set:
            mapped[raw] = q
            continue
        if q in WATSEQ_EXPLICIT_NAME_TO_VCF and WATSEQ_EXPLICIT_NAME_TO_VCF[q] in vcf_set:
            mapped[raw] = WATSEQ_EXPLICIT_NAME_TO_VCF[q]
            continue
        if storcode_to_accession and q in storcode_to_accession:
            acc = storcode_to_accession[q].strip()
            if acc in vcf_set:
                mapped[raw] = acc
                continue
            if acc in WATSEQ_EXPLICIT_NAME_TO_VCF and WATSEQ_EXPLICIT_NAME_TO_VCF[acc] in vcf_set:
                mapped[raw] = WATSEQ_EXPLICIT_NAME_TO_VCF[acc]
                continue
            ck_acc = _canon(acc)
            if ck_acc in unique_canon_to_vcf:
                mapped[raw] = unique_canon_to_vcf[ck_acc]
                continue
        ck = _canon(q)
        mapped[raw] = unique_canon_to_vcf.get(ck, None)

    return mapped
