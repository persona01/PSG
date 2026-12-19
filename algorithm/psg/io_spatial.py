"""
Real-data spatial I/O for GSE298021 wheat Stereo-seq and general AnnData slices.

Key design invariant (v2.5.1):
- Always start from the ORIGINAL full-gene-set *_bin50.h5ad (NCBI LOC IDs, RefSeq v2.1),
  NEVER *_bin50_v11.h5ad (which dropped 71.7% of glutenin/gliadin UMIs and 14-41% of spots).
- Compute full-transcriptome library depth and homotypic peer graph on ALL expressed genes,
  then filter to genotyped GeneBasisBank genes (r_g > 0) BEFORE equal-cardinality Top-K
  specificity extraction (preventing the 36.5% crease/ETC weight dropout seen in Gate 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class RawSpatialSlice:
    counts: sp.csr_matrix   # (N_spot, G_loc) raw integer UMI counts
    coords: np.ndarray      # (N_spot, 2)
    loc_genes: np.ndarray   # (G_loc,) gene IDs (NCBI LOC or species-native IDs)
    name: str
    domains: Optional[np.ndarray] = None  # Optional prior annotation labels


def load_raw_bin50(h5ad_path: str | Path, domain_col: Optional[str] = None) -> RawSpatialSlice:
    import anndata as ad

    a = ad.read_h5ad(str(h5ad_path))
    X = a.X
    if not sp.issparse(X):
        X = sp.csr_matrix(np.asarray(X))
    X = X.tocsr()
    if "spatial" in a.obsm:
        coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
    else:
        coords = a.obs[["x", "y"]].to_numpy(dtype=np.float64)
    domains = None
    if domain_col is not None and domain_col in a.obs.columns:
        domains = a.obs[domain_col].astype(str).to_numpy()
    elif "domain" in a.obs.columns:
        domains = a.obs["domain"].astype(str).to_numpy()
    return RawSpatialSlice(
        counts=X,
        coords=coords,
        loc_genes=np.asarray(a.var_names, dtype=str),
        name=Path(h5ad_path).stem,
        domains=domains,
    )


def load_loc_to_v11(mapping_tsv: str | Path) -> Dict[str, str]:
    """Unique 1:1 LOC -> TraesCS*02G* (IWGSC v1.1) mapping from loc_v21_v11_unique.tsv."""
    df = pd.read_csv(mapping_tsv, sep="\t", dtype=str).dropna()
    df = df.drop_duplicates("LOC", keep=False).drop_duplicates("RefSeq_v1.1", keep=False)
    return dict(zip(df["LOC"], df["RefSeq_v1.1"]))


def build_genotyped_gene_alignment(
    slice_genes: Sequence[str],
    bank_gene_names: Sequence[str],
    bank_effective_ranks: Optional[np.ndarray] = None,
    slice_to_bank_map: Optional[Dict[str, str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Align slice genes directly onto genotyped (r_g > 0) GeneBasisBank columns BEFORE
    Top-K specificity truncation.

    Returns
    -------
    slice_genotyped_mask : (G_slice,) bool
        True for slice genes that uniquely map to an active (r_g > 0) bank gene.
    mapped_bank_indices : (n_matched,) int64
        Target column index in GeneBasisBank for each True position in `slice_genotyped_mask`
        (in ascending slice column order).
    """
    bank_idx: Dict[str, int] = {}
    for i, g in enumerate(bank_gene_names):
        if bank_effective_ranks is not None and int(bank_effective_ranks[i]) <= 0:
            continue
        bank_idx[str(g)] = i

    n_slice = len(slice_genes)
    mask = np.zeros(n_slice, dtype=bool)
    dst_list = []
    seen_bank = set()
    for j, sg in enumerate(slice_genes):
        key = str(sg)
        bg = slice_to_bank_map.get(key) if slice_to_bank_map is not None else key
        if bg is not None and bg in bank_idx and bg not in seen_bank:
            mask[j] = True
            dst_list.append(bank_idx[bg])
            seen_bank.add(bg)
    return mask, np.asarray(dst_list, dtype=np.int64)


def scatter_aligned_matrix_to_bank(
    mat_matched: np.ndarray,
    mapped_bank_indices: np.ndarray,
    n_bank_genes: int,
) -> np.ndarray:
    """Place a (..., n_matched) array into full GeneBasisBank gene order (..., n_bank_genes)."""
    arr = np.asarray(mat_matched, dtype=np.float32)
    out = np.zeros(arr.shape[:-1] + (int(n_bank_genes),), dtype=np.float32)
    if len(mapped_bank_indices) > 0:
        out[..., mapped_bank_indices] = arr
    return out


def project_loc_weights_to_bank(
    weights_loc: np.ndarray,
    loc_genes: Sequence[str],
    loc_to_v11: Dict[str, str],
    bank_gene_names: Sequence[str],
) -> Tuple[np.ndarray, float]:
    """Utility projection from LOC space onto IWGSC v1.1 GeneBasisBank order."""
    W = np.asarray(weights_loc)
    bank_idx = {str(g): i for i, g in enumerate(bank_gene_names)}
    src, dst = [], []
    for j, loc in enumerate(loc_genes):
        v11 = loc_to_v11.get(str(loc))
        if v11 is not None and v11 in bank_idx:
            src.append(j)
            dst.append(bank_idx[v11])
    out = np.zeros((W.shape[0], len(bank_gene_names)), dtype=np.float32)
    if src:
        out[:, np.asarray(dst)] = W[:, np.asarray(src)]
    tot = float(np.abs(W).sum())
    mapped = float(np.abs(W[:, np.asarray(src, dtype=np.int64)]).sum()) if src else 0.0
    return out, (mapped / tot if tot > 0 else 0.0)
