"""
Real-data genotype I/O: memory-mapped PLINK1 .bed reader, lazy per-gene window loader,
and per-chromosome background GRM builder for exact MLMA-LOCO.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .io_align import WHEAT_CHROM_ORDER, normalize_wheat_chrom

# PLINK1 2-bit codes -> A1-allele dosage (00 hom A1 = 2, 01 missing, 10 het = 1, 11 hom A2 = 0)
_CODE_TO_DOSAGE = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float32)
_BYTE_LUT = np.stack(
    [_CODE_TO_DOSAGE[(np.arange(256) >> (2 * k)) & 3] for k in range(4)], axis=1
).astype(np.float32)  # (256, 4)


class PlinkBed:
    """Memory-mapped SNP-major PLINK1 .bed reader."""

    def __init__(self, prefix: str | Path):
        prefix = str(prefix)
        self.bim = pd.read_csv(
            prefix + ".bim", sep=r"\s+", header=None,
            names=["chrom", "snp", "cm", "pos", "a1", "a2"],
            dtype={"chrom": str, "snp": str, "pos": np.int64},
        )
        self.fam = pd.read_csv(
            prefix + ".fam", sep=r"\s+", header=None,
            names=["fid", "iid", "pat", "mat", "sex", "pheno"], dtype=str,
        )
        self.n_samples = len(self.fam)
        self.n_snps = len(self.bim)
        self.bytes_per_snp = (self.n_samples + 3) // 4
        mm = np.memmap(prefix + ".bed", dtype=np.uint8, mode="r")
        if mm[0] != 0x6C or mm[1] != 0x1B or mm[2] != 0x01:
            raise ValueError(f"{prefix}.bed is not a SNP-major PLINK1 bed file.")
        self._data = mm[3:].reshape(self.n_snps, self.bytes_per_snp)
        self.positions = self.bim["pos"].to_numpy()

    def read(self, snp_start: int, snp_stop: int, sample_idx: Optional[np.ndarray] = None) -> np.ndarray:
        """Return (N, p) float32 dosage matrix with NaN for missing."""
        raw = np.asarray(self._data[snp_start:snp_stop])          # (p, bytes)
        dos = _BYTE_LUT[raw].reshape(raw.shape[0], -1)[:, : self.n_samples]  # (p, N)
        if sample_idx is not None:
            dos = dos[:, sample_idx]
        return np.ascontiguousarray(dos.T)

    def read_indices(self, snp_indices: np.ndarray, sample_idx: Optional[np.ndarray] = None) -> np.ndarray:
        """Return (N, len(snp_indices)) float32 dosage matrix for arbitrary SNP indices."""
        idx = np.asarray(snp_indices, dtype=np.int64)
        if len(idx) == 0:
            n_out = self.n_samples if sample_idx is None else len(sample_idx)
            return np.zeros((n_out, 0), dtype=np.float32)
        raw = np.asarray(self._data[idx])
        dos = _BYTE_LUT[raw].reshape(raw.shape[0], -1)[:, : self.n_samples]
        if sample_idx is not None:
            dos = dos[:, sample_idx]
        return np.ascontiguousarray(dos.T)

    def range_index(self, start_bp: int, end_bp: int) -> Tuple[int, int]:
        lo = int(np.searchsorted(self.positions, start_bp, side="left"))
        hi = int(np.searchsorted(self.positions, end_bp, side="right"))
        return lo, hi


def open_chromosome_beds(root: str | Path, subdir: str = "cis") -> Dict[str, PlinkBed]:
    """Open per-chromosome beds produced by scripts/01_watseq_vcf_to_bed.sh, keyed by '1A'..'7D'."""
    root = Path(root) / subdir
    beds: Dict[str, PlinkBed] = {}
    for short in WHEAT_CHROM_ORDER:
        pref = root / f"chr{short}"
        if (root / f"chr{short}.bed").exists():
            beds[short] = PlinkBed(pref)
    if not beds:
        raise FileNotFoundError(f"No chromosome .bed files under {root}")
    iids = {tuple(b.fam["iid"]) for b in beds.values()}
    if len(iids) != 1:
        raise ValueError("Sample order differs across chromosome .bed files.")
    return beds


@dataclass
class GeneWindowTable:
    gene: np.ndarray
    chrom: np.ndarray      # '1A'..'7D' or '1'..'5'
    start: np.ndarray      # window start (bp, 1-based inclusive)
    end: np.ndarray        # window end   (bp, inclusive)
    gene_length: Optional[np.ndarray] = None  # original gene body length (bp)


def build_gene_windows(
    coords_tsv: str | Path,
    keep_genes: Optional[Sequence[str]] = None,
    window_bp: int = 25_000,
) -> GeneWindowTable:
    """
    Gene body +- window_bp from wheat_gene_coords.tsv (GENE, CHR(1..21), START, END, STRAND, TSS),
    sorted in physical order (chromosome order 1A,1B,1D,...,7D then START).
    """
    df = pd.read_csv(coords_tsv, sep="\t")
    df = df.rename(columns=str.upper)
    if keep_genes is not None:
        df = df[df["GENE"].isin(set(keep_genes))]
    df["CHROM_SHORT"] = [normalize_wheat_chrom(int(c), "short") for c in df["CHR"]]
    df["CHR_ORD"] = [WHEAT_CHROM_ORDER.index(c) for c in df["CHROM_SHORT"]]
    df = df.sort_values(["CHR_ORD", "START"]).reset_index(drop=True)
    body_len = np.maximum(df["END"].to_numpy() - df["START"].to_numpy(), 100)
    return GeneWindowTable(
        gene=df["GENE"].to_numpy(),
        chrom=df["CHROM_SHORT"].to_numpy(),
        start=np.maximum(df["START"].to_numpy() - window_bp, 1),
        end=df["END"].to_numpy() + window_bp,
        gene_length=body_len,
    )


class LazyGeneWindows(Sequence):
    """Sequence of (N, p_g) genotype matrices, loaded on demand from memory-mapped beds."""

    def __init__(
        self,
        beds: Dict[str, PlinkBed],
        windows: GeneWindowTable,
        sample_idx: Optional[np.ndarray] = None,
        max_snps: int = 3000,
    ):
        self.beds = beds
        self.w = windows
        self.sample_idx = sample_idx
        self.max_snps = int(max_snps)
        any_bed = next(iter(beds.values()))
        self.n_samples = any_bed.n_samples if sample_idx is None else len(sample_idx)
        self.n_snps = np.zeros(len(windows.gene), dtype=np.int64)
        self._ranges: List[Tuple[int, int]] = []
        for i in range(len(windows.gene)):
            bed = beds.get(str(windows.chrom[i]))
            if bed is None:
                self._ranges.append((0, 0))
                continue
            lo, hi = bed.range_index(int(windows.start[i]), int(windows.end[i]))
            self._ranges.append((lo, hi))
            self.n_snps[i] = hi - lo

    def __len__(self) -> int:
        return len(self.w.gene)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        lo, hi = self._ranges[i]
        if hi <= lo:
            return np.zeros((self.n_samples, 0), dtype=np.float32)
        bed = self.beds[str(self.w.chrom[i])]
        if hi - lo > self.max_snps:
            sel = np.unique(np.linspace(lo, hi - 1, self.max_snps).astype(np.int64))
            return bed.read_indices(sel, self.sample_idx)
        return bed.read(lo, hi, self.sample_idx)


def per_chrom_background_grms_from_beds(
    bg_beds: Dict[str, PlinkBed],
    sample_idx: Optional[np.ndarray] = None,
    min_maf: float = 0.05,
    chunk: int = 20000,
    device: str = "cuda",
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, int]]:
    """
    Accumulate standardized per-chromosome background GRMs (float64, N x N) on GPU
    for exact MLMA-LOCO:
        K_loco[c] = sum_{c' != c} m_{c'} K_{c'} / sum_{c' != c} m_{c'}

    Returns
    -------
    K_global : (N, N) float64
    chr_K : dict[chrom_str -> (N, N) float64] (each normalized by its own m_c)
    chr_m : dict[chrom_str -> int] number of retained SNPs on chromosome c
    """
    import torch

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    chr_K: Dict[str, np.ndarray] = {}
    chr_m: Dict[str, int] = {}
    K_tot = None
    m_tot = 0

    ordered_keys = [k for k in WHEAT_CHROM_ORDER if k in bg_beds] + [
        k for k in bg_beds.keys() if k not in WHEAT_CHROM_ORDER
    ]
    for ch in ordered_keys:
        bed = bg_beds[ch]
        Kc = None
        mc = 0
        for s0 in range(0, bed.n_snps, chunk):
            X = torch.as_tensor(bed.read(s0, min(bed.n_snps, s0 + chunk), sample_idx), device=dev)
            nan = torch.isnan(X)
            cnt = torch.clamp((~nan).sum(0).float(), min=1.0)
            mu = torch.where(nan, torch.zeros_like(X), X).sum(0) / cnt
            af = mu / 2.0
            keep = torch.minimum(af, 1.0 - af) >= float(min_maf)
            if not bool(torch.any(keep).item()):
                continue
            X = torch.where(nan, mu.unsqueeze(0), X)[:, keep]
            X = X - X.mean(0, keepdim=True)
            sd = X.std(0, unbiased=False, keepdim=True)
            ok = sd.squeeze(0) > 1e-6
            if not bool(torch.any(ok).item()):
                continue
            Z = (X[:, ok] / sd[:, ok]).double()
            G_blk = Z @ Z.T
            Kc = G_blk if Kc is None else Kc + G_blk
            mc += int(ok.sum().item())
        if Kc is not None and mc > 0:
            chr_K[str(ch)] = (Kc / mc).cpu().numpy()
            chr_m[str(ch)] = mc
            K_tot = Kc if K_tot is None else K_tot + Kc
            m_tot += mc

    if K_tot is None or m_tot == 0:
        raise ValueError("No background SNPs passed filters.")
    return (K_tot / m_tot).cpu().numpy(), chr_K, chr_m


def background_grm_from_beds(
    bg_beds: Dict[str, PlinkBed],
    sample_idx: Optional[np.ndarray] = None,
    min_maf: float = 0.05,
    chunk: int = 20000,
    device: str = "cuda",
) -> np.ndarray:
    """Standardized global background GRM (float64, N x N) accumulated chunk-wise on GPU."""
    K_global, _, _ = per_chrom_background_grms_from_beds(
        bg_beds, sample_idx=sample_idx, min_maf=min_maf, chunk=chunk, device=device
    )
    return K_global
