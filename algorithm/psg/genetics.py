"""
Module 2: Plant-Native Genetic Kernel & LOCO Competitive Score Engine (PSG v2.5.1)
================================================================================
Organ- and species-agnostic individual-level quantitative genetics core:

1. Cohort-Aligned QC + Mildly-Damped Intra-Gene SVD Basis (`build_gene_basis_bank`):
   - Pre-imputation variant QC (MAF >= 0.02, Missing <= 0.10, Het <= 0.02).
   - 95%-variance thin SVD with mild Tikhonov spectral damping (alpha_damping = 0.40),
     equalizing 800-SNP pericentromeric genes and 4-SNP D-subgenome genes without
     amplifying minor-allele noise rank.
   - Structure-projected (Q_0-orthogonalized) chromosome LD scores ell_g and sparse
     local LD kernel R_loc (O(N R^2) via low-rank associativity, < 10 MB for 52k genes).
   - Per-chromosome background GRMs chr_K_bg for exact MLMA-LOCO.
2. Stage-0 Mendelian Peak Decoupling + Stage-1 LOCO Competitive Omnibus (`DualREMLScoreEngine`):
   - Stage-0 separates unmistakable Mendelian/domestication peaks (|Z_GWA| > 8.5, p < 2e-17)
     into an explicit MajorPeakTrack without stripping oligogenic/polygenic domain loci.
   - Per-chromosome LOCO exact spectral REML + Satterthwaite-Wilson-Hilferty chi2 -> N(0,1).
   - Baseline-LD & Expression Quantile-Spline competitive residualization + 5-stratum LD
     heteroskedastic MAD leveling.
   - Within-target active-set local LD de-duplication (isolated pericentromeric markers keep
     100% weight; tandem co-expressed duplicates share 1 locus vote).
   - Winsorized Linear + Positive-Tail Quadratic Omnibus calibrated simultaneously across
     domains (Dom-FWER) and spots (Spot-FWER) via within-chromosome circular-shift + reflection.
3. Downstream Quantitative Estimators (retained & aligned):
   - Stage-2 M_X-sandwiched Schur-Complement Ridge-Simplex Multi-Kernel HE.
   - PSD-Cone Bivariate Domain Genetic Covariance & Shrunk r_g.
   - Subpopulation-Controlled GFBLUP Cross-Validation (partial-r gain).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy import optimize, stats
import torch


@dataclass
class GeneBasisBank:
    """Compact GPU-resident mildly-damped gene basis bank + LOCO background & local LD."""
    U_cat: torch.Tensor                        # (N, R_total) float32 low-rank factors
    col_offsets: np.ndarray                    # (G + 1,) int64 column boundaries in U_cat
    gene_names: List[str]                      # length G
    chroms: np.ndarray                         # (G,) str physically ordered chromosome labels
    subgenomes: np.ndarray                     # (G,) str ('A', 'B', 'D', 'diploid')
    effective_ranks: np.ndarray                # (G,) int32 r_g (0 if no SNPs passed QC)
    gene_mids: np.ndarray                      # (G,) float64 physical midpoint (bp)
    gene_lengths: np.ndarray                   # (G,) float32 gene body length (bp)
    n_snps_per_gene: np.ndarray                # (G,) int32 QC-passed cis SNPs per gene
    gene_ld_scores: np.ndarray                 # (G,) float32 structure-projected chrom LD score
    local_ld_csr: sp.csr_matrix                # (G, G) float32 sparse local LD kernel (diag=1)
    ld_block_weights: torch.Tensor             # (G,) float32 structure-projected LDAK weights
    ld_block_ids: np.ndarray                   # (G,) int32 contiguous jackknife block IDs
    K_bg: torch.Tensor                         # (N, N) float64 global trace-normalized GRM
    chr_K_bg: Dict[str, torch.Tensor]          # chrom -> (N, N) float64 per-chr GRM
    chr_bg_weights: Dict[str, float]           # chrom -> relative SNP count for LOCO assembly
    top_pcs: np.ndarray                        # (N, n_pcs) float64 top global PCs of K_bg
    n_samples: int


@dataclass
class MajorPeakResult:
    """Stage-0 unmistakable Mendelian / major domestication peak track."""
    y_residual: np.ndarray                     # (N,) float64 phenotype after stripping major peaks
    peak_gene_indices: np.ndarray              # (K_peak,) int64
    peak_gene_names: List[str]                 # length K_peak
    peak_z_scores: np.ndarray                  # (K_peak,) float64 marginal |Z_GWA|
    peak_pve: np.ndarray                       # (K_peak,) float64 incremental R^2
    X_major: Optional[np.ndarray]              # (N, K_peak) float64 standardized lead genotypes


@dataclass
class DualScoreResult:
    """Outputs of v2.5 LOCO Competitive Omnibus Dual-Layer Spatial Mapping."""
    null_h2_bg: float                          # Mean LOCO background heritability
    chr_null_h2_bg: Dict[str, float]           # Per-chromosome LOCO background heritability
    gene_z_competitive: np.ndarray             # (G,) float32 Baseline-LD competitive normal scores
    gene_z_raw_wh: np.ndarray                  # (G,) float32 raw Wilson-Hilferty LOCO scores
    gene_eff_df: np.ndarray                    # (G,) float32 Satterthwaite effective df nu_g
    domain_z: np.ndarray                       # (M,) float64 omnibus Z (Lin + PosQuad)
    domain_z_linear: np.ndarray                # (M,) float64 linear component Z
    domain_z_quad: np.ndarray                  # (M,) float64 winsorized positive-quadratic Z
    domain_p_nominal: np.ndarray               # (M,) float64 one-sided per-domain circular-shift P
    domain_p_fwer: np.ndarray                  # (M,) float64 simultaneous Westfall-Young max-Z FWER P
    domain_significant: np.ndarray             # (M,) bool at fwer_alpha
    spot_z: Optional[np.ndarray] = None        # (N_spot,) float32 continuous omnibus spot Z-map
    spot_p_fwer: Optional[np.ndarray] = None   # (N_spot,) float32 simultaneous max-Z FWER P
    spot_significant: Optional[np.ndarray] = None  # (N_spot,) bool at fwer_alpha
    major_peaks: Optional[MajorPeakResult] = None


@dataclass
class MultiscaleDualScoreResult:
    """Outputs of Simultaneous Permutation-Calibrated Multi-Scale Domain Mapping."""
    top_fracs: List[float]                     # Species-agnostic proportion grid (e.g. [0.005, 0.01, 0.02])
    resolved_ks: List[int]                     # Resolved K per scale for this species/organ
    scale_domain_z: np.ndarray                 # (S, M) float64 omnibus Z per scale x domain
    scale_domain_p_fwer: np.ndarray            # (S, M) float64 simultaneous FWER across all S*M hypotheses
    domain_z_max: np.ndarray                   # (M,) float64 max_s Z_{s,m}
    domain_best_scale_idx: np.ndarray          # (M,) int64 argmax_s Z_{s,m}
    domain_p_fwer: np.ndarray                  # (M,) float64 exact simultaneous FWER (domains x scales)
    domain_significant: np.ndarray             # (M,) bool at fwer_alpha
    null_h2_bg: float
    gene_z_competitive: np.ndarray
    major_peaks: Optional[MajorPeakResult] = None


@dataclass
class MajorPeakDomainProjection:
    """Quantitative un-truncated domain projection of Stage-0 Mendelian major-peak genes."""
    peak_gene_indices: np.ndarray              # (K_peak,) int64
    peak_gene_names: List[str]                 # length K_peak
    peak_z_scores: np.ndarray                  # (K_peak,) float64 marginal |Z_GWA|
    peak_pve: np.ndarray                       # (K_peak,) float64 incremental R^2
    domain_names: List[str]                    # length M
    peak_domain_scores: np.ndarray             # (K_peak, M) float32 un-truncated EB specificity
    peak_domain_percentiles: np.ndarray        # (K_peak, M) float32 within-domain percentile among expressed genes
    peak_top_domain: List[str]                 # length K_peak ("Unexpressed" if score == 0 everywhere)


@dataclass
class MultiKernelVarianceResult:
    """Outputs of Stage-2 M_X-Sandwiched Schur-Complement Ridge-Simplex HE Solver."""
    domain_sigma2: np.ndarray
    bg_sigma2: float
    eps_sigma2: float
    domain_h2_share: np.ndarray
    bg_h2_share: float
    gram_condition_number: float
    stabilized_condition_number: float


@dataclass
class BivariateDomainResult:
    """Outputs of PSD-Guaranteed Bivariate Spatial Genetic Covariance Analysis."""
    n_overlap: int
    null_rg_bg: float
    domain_cov: np.ndarray
    domain_var_a: np.ndarray
    domain_var_b: np.ndarray
    domain_rg: np.ndarray
    co_score: np.ndarray
    co_perm_z: np.ndarray
    co_perm_p: np.ndarray
    co_jackknife_z: np.ndarray
    domain_rg_estimable: Optional[np.ndarray] = None
    domain_rg_raw: Optional[np.ndarray] = None
    co_param_z: Optional[np.ndarray] = None
    co_param_p: Optional[np.ndarray] = None


@dataclass
class GFBLUPResult:
    """Outputs of Subpopulation-Controlled GFBLUP Cross-Validation."""
    r_gblup: float
    r_gfblup: float
    delta_r: float
    partial_r_gblup: float
    partial_r_gfblup: float
    delta_partial_r: float
    fold_delta_partial_r: np.ndarray
    paired_pvalue: float


def _prepare_orthonormal_nullspace(X_cov: Optional[np.ndarray], n: int) -> Tuple[np.ndarray, int]:
    """Build orthonormal basis Q_0 in R^{N x (N - p)} for Null(X^T) in float64."""
    ones = np.ones((n, 1), dtype=np.float64)
    if X_cov is None:
        X = ones
    else:
        Xc = np.asarray(X_cov, dtype=np.float64)
        if Xc.ndim == 1:
            Xc = Xc[:, None]
        X = np.hstack([ones, Xc])

    U, s, _ = np.linalg.svd(X, full_matrices=True)
    tol = max(X.shape) * np.finfo(np.float64).eps * (s[0] if len(s) > 0 else 1.0) * 100.0
    p = int(np.sum(s > tol))
    return U[:, p:], p


def _fit_null_reml_spectral(
    y: np.ndarray,
    K_bg: np.ndarray,
    Q0: np.ndarray,
    precomputed_eig: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Exact 2-component REML for y ~ N(X alpha, sigma_g^2 K_bg + sigma_e^2 I) via Q0 projection."""
    y64 = np.asarray(y, dtype=np.float64).ravel()
    y_star = Q0.T @ y64
    n_star = len(y_star)

    if precomputed_eig is not None:
        eigvals, V_star = precomputed_eig
    else:
        K_star = Q0.T @ K_bg @ Q0
        K_star = 0.5 * (K_star + K_star.T)
        eigvals, V_star = np.linalg.eigh(K_star)
        eigvals = np.maximum(eigvals, 0.0)
    u_sq = (V_star.T @ y_star) ** 2

    total_ss = float(np.sum(u_sq))
    if total_ss <= 1e-15:
        W0 = Q0 @ V_star
        return 0.0, 1e-12, W0 @ W0.T, W0

    def neg_reml_loglik(log_delta: float) -> float:
        delta = np.exp(log_delta)
        denom = eigvals + delta
        s2_g = np.sum(u_sq / denom) / n_star
        if s2_g <= 1e-30:
            return 1e30
        return 0.5 * (n_star * np.log(s2_g) + np.sum(np.log(denom)))

    grid = np.linspace(-11.5, 11.5, 161)
    vals = np.array([neg_reml_loglik(ld) for ld in grid])
    best_idx = int(np.argmin(vals))
    lo = grid[max(0, best_idx - 2)]
    hi = grid[min(len(grid) - 1, best_idx + 2)]
    opt = optimize.minimize_scalar(neg_reml_loglik, bounds=(lo, hi), method="bounded")
    best_log_delta = float(opt.x)
    best_nll = float(opt.fun)

    s2_e_null = total_ss / n_star
    nll_white = 0.5 * n_star * np.log(max(s2_e_null, 1e-30))

    QV = Q0 @ V_star
    if nll_white <= best_nll:
        sigma2_g = 0.0
        sigma2_e = max(s2_e_null, 1e-12)
        inv_sqrt = np.full(n_star, 1.0 / np.sqrt(sigma2_e), dtype=np.float64)
    else:
        delta_hat = np.exp(best_log_delta)
        denom = eigvals + delta_hat
        sigma2_g = float(np.sum(u_sq / denom) / n_star)
        sigma2_e = float(sigma2_g * delta_hat)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(sigma2_g * eigvals + sigma2_e, 1e-15))

    W0 = QV * inv_sqrt[None, :]
    P0 = W0 @ W0.T
    return sigma2_g, sigma2_e, P0, W0


def _normalize_grm_t(K: torch.Tensor) -> torch.Tensor:
    K64 = K.to(torch.float64)
    K64 = K64 - K64.mean(dim=0, keepdim=True) - K64.mean(dim=1, keepdim=True) + K64.mean()
    K64 = 0.5 * (K64 + K64.T)
    tr = float(torch.trace(K64).item()) / max(K64.shape[0] - 1, 1)
    return K64 / tr if tr > 1e-12 else K64


def compute_projected_ld_structure(
    U_cat: torch.Tensor,
    col_offsets: np.ndarray,
    chroms: Sequence,
    gene_mids: np.ndarray,
    X_struct: np.ndarray,
    chr_loco_pcs: Optional[Dict[str, np.ndarray]] = None,
    local_r_thresh: float = 0.15,
    max_ld_bp: float = 500_000.0,
    max_tile_cols: int = 8192,
) -> Tuple[np.ndarray, sp.csr_matrix, torch.Tensor]:
    """
    Compute population-structure-free inter-gene LD structure on GPU WITHOUT
    materializing N x N matrices, using the exact traceless low-rank identity:
        <A - (tr(A)/N_p) I, B - (tr(B)/N_p) I>_F = ||U_{p,g}^T U_{p,g'}||_F^2 - (tr_g tr_{g'}) / N_p

    Projects each chromosome c orthogonal to LOCO population-structure PCs (from K_bg^{(-c)})
    when available, so genome-wide stratification is removed without absorbing genuine
    single-chromosome tandem arrays or megabase inversions/translocations (e.g. 1BL/1RS).
    """
    dev = U_cat.device
    n_samples = U_cat.shape[0]
    n_genes = len(col_offsets) - 1
    chrom_arr = np.asarray(chroms)

    ones = np.ones((n_samples, 1), dtype=np.float64)
    gene_ld_scores = np.ones(n_genes, dtype=np.float32)
    w_block = torch.ones(n_genes, dtype=torch.float32, device=dev)

    row_parts: List[np.ndarray] = [np.arange(n_genes, dtype=np.int64)]
    col_parts: List[np.ndarray] = [np.arange(n_genes, dtype=np.int64)]
    val_parts: List[np.ndarray] = [np.ones(n_genes, dtype=np.float32)]

    for ch in np.unique(chrom_arr):
        g_idx = np.flatnonzero(chrom_arr == ch)
        ranks = col_offsets[g_idx + 1] - col_offsets[g_idx]
        g_act = g_idx[ranks > 0]
        if len(g_act) <= 1:
            continue

        pcs_ch = chr_loco_pcs.get(str(ch), X_struct) if chr_loco_pcs is not None else X_struct
        X_mat = np.hstack([ones, np.asarray(pcs_ch, dtype=np.float64)]) if pcs_ch.size > 0 else ones
        Q_x, _ = np.linalg.qr(X_mat, mode="reduced")
        n_p = max(n_samples - Q_x.shape[1], 1)
        Qx_t = torch.as_tensor(Q_x, dtype=torch.float32, device=dev)

        col_chunks = []
        gene_membership = []
        for local_i, g in enumerate(g_act):
            c0, c1 = int(col_offsets[g]), int(col_offsets[g + 1])
            col_chunks.append(U_cat[:, c0:c1])
            gene_membership.extend([local_i] * (c1 - c0))

        U_ch_raw = torch.cat(col_chunks, dim=1)  # (N, R_ch)
        U_ch = U_ch_raw - Qx_t @ (Qx_t.T @ U_ch_raw)
        r_ch = U_ch.shape[1]
        n_act = len(g_act)

        mem_t = torch.tensor(gene_membership, dtype=torch.long, device=dev)
        col_arange = torch.arange(r_ch, dtype=torch.long, device=dev)
        B = torch.sparse_coo_tensor(
            torch.stack([mem_t, col_arange]),
            torch.ones(r_ch, dtype=torch.float32, device=dev),
            size=(n_act, r_ch),
        ).coalesce()
        B_dense_T = B.to_dense().T  # (R_ch, n_act)

        # Trace of projected gene kernel tr(P_Q K_g P_Q) = ||U_{p,g}||_F^2
        col_norm2 = (U_ch * U_ch).sum(dim=0)
        tr_g = torch.zeros(n_act, dtype=torch.float32, device=dev)
        tr_g.index_add_(0, mem_t, col_norm2)

        F_mat = torch.zeros((n_act, n_act), dtype=torch.float32, device=dev)
        for s0 in range(0, r_ch, int(max_tile_cols)):
            s1 = min(r_ch, s0 + int(max_tile_cols))
            C_tile = U_ch[:, s0:s1].T @ U_ch
            C_sq = C_tile * C_tile
            B_left = B_dense_T[s0:s1, :].T
            F_mat = F_mat + (B_left @ C_sq) @ B_dense_T

        # Exact traceless inner product <K_g - (tr/n_p)I, K_g' - (tr'/n_p)I>_F
        F_cent = F_mat - torch.outer(tr_g, tr_g) / float(n_p)
        diag_norm = torch.sqrt(torch.clamp(torch.diag(F_cent), min=1e-12))
        R_proj = torch.clamp(F_cent / (diag_norm.unsqueeze(1) * diag_norm.unsqueeze(0)), 0.0, 1.0)
        R_proj.fill_diagonal_(1.0)

        # Chromosome-wide projected LD score (excess above finite-sample floor 2/n_p)
        ld_c = torch.clamp(R_proj - (2.0 / float(n_p)), min=0.0).sum(dim=1)
        gene_ld_scores[g_act] = ld_c.detach().cpu().numpy()

        # Structure-projected LDAK weights (local + pericentromeric redundancy)
        pos_c = torch.as_tensor(gene_mids[g_act], dtype=torch.float64, device=dev)
        dist_c = torch.abs(pos_c.unsqueeze(1) - pos_c.unsqueeze(0))
        local_mask = (dist_c <= float(max_ld_bp)) & (R_proj > float(local_r_thresh))
        local_mask.fill_diagonal_(False)

        R_loc_off = torch.where(local_mask, R_proj, torch.zeros_like(R_proj))
        w_act = 1.0 / (1.0 + R_loc_off.sum(dim=1))
        w_block[torch.as_tensor(g_act, dtype=torch.long, device=dev)] = w_act

        nz = torch.nonzero(local_mask, as_tuple=False)
        if nz.numel() > 0:
            r_loc = nz[:, 0].cpu().numpy()
            c_loc = nz[:, 1].cpu().numpy()
            v_loc = R_proj[nz[:, 0], nz[:, 1]].detach().cpu().numpy().astype(np.float32)
            row_parts.append(g_act[r_loc])
            col_parts.append(g_act[c_loc])
            val_parts.append(v_loc)

    local_ld_csr = sp.csr_matrix(
        (np.concatenate(val_parts), (np.concatenate(row_parts), np.concatenate(col_parts))),
        shape=(n_genes, n_genes),
        dtype=np.float32,
    )
    return gene_ld_scores, local_ld_csr, w_block


def build_gene_basis_bank(
    gene_genotypes: Sequence[np.ndarray | torch.Tensor],
    gene_names: Sequence[str],
    chroms: Sequence[str | int],
    subgenomes: Optional[Sequence[str]] = None,
    gene_mids: Optional[Sequence[float]] = None,
    gene_lengths: Optional[Sequence[float]] = None,
    K_bg: Optional[np.ndarray | torch.Tensor] = None,
    chr_K_bg: Optional[Dict[str, np.ndarray | torch.Tensor]] = None,
    chr_bg_weights: Optional[Dict[str, float]] = None,
    X_bg_snps: Optional[np.ndarray | torch.Tensor] = None,
    min_maf: float = 0.02,
    max_missing: float = 0.10,
    max_het: Optional[float] = 0.02,
    var_explained: float = 0.95,
    max_rank: int = 16,
    alpha_damping: float = 0.40,
    ld_r_thresh: float = 0.15,
    max_ld_bp: Optional[float] = None,
    n_pcs: int = 10,
    n_jackknife_blocks: int = 200,
    device: str | torch.device = "cuda",
) -> GeneBasisBank:
    """
    Build the v2.5 mildly-damped GPU gene basis bank with per-chromosome LOCO
    background GRMs and Q_0-projected sparse local LD structure.

    `gene_genotypes`, `gene_names`, and `chroms` MUST be ordered physically along each
    chromosome so circular genomic shift preserves chromosome LD autocorrelation.
    """
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    n_genes = len(gene_genotypes)
    if n_genes == 0:
        raise ValueError("Empty gene_genotypes sequence.")
    if len(gene_names) != n_genes or len(chroms) != n_genes:
        raise ValueError("gene_genotypes, gene_names, and chroms must have identical length.")

    n_samples = int(gene_genotypes[0].shape[0])
    chrom_str = np.array([str(c) for c in chroms])
    if subgenomes is None:
        inferred = []
        for c in chrom_str:
            if len(c) >= 2 and c[-1] in ("A", "B", "D") and c[-2].isdigit():
                inferred.append(c[-1])
            else:
                inferred.append("diploid")
        sub_arr = np.array(inferred)
    else:
        sub_arr = np.array([str(s) for s in subgenomes])

    is_wheat = any(s in ("A", "B", "D") for s in np.unique(sub_arr))
    if max_ld_bp is None:
        # 5 Mb local LD window for hexaploid wheat pericentromeres; 500 kb for diploids
        max_ld_bp = 5_000_000.0 if is_wheat else 500_000.0

    mids_arr = (
        np.asarray(gene_mids, dtype=np.float64)
        if gene_mids is not None
        else np.arange(n_genes, dtype=np.float64) * 50_000.0
    )
    lens_arr = (
        np.maximum(np.asarray(gene_lengths, dtype=np.float32), 100.0)
        if gene_lengths is not None
        else np.full(n_genes, 3000.0, dtype=np.float32)
    )

    basis_factors: List[torch.Tensor] = []
    eff_ranks = np.zeros(n_genes, dtype=np.int32)
    n_snps_qc = np.zeros(n_genes, dtype=np.int32)
    offsets = np.zeros(n_genes + 1, dtype=np.int64)

    for g, X_raw in enumerate(gene_genotypes):
        Xg = torch.as_tensor(X_raw, dtype=torch.float32, device=dev)
        if Xg.ndim == 1:
            Xg = Xg.unsqueeze(1)
        if Xg.shape[0] != n_samples:
            raise ValueError(f"Gene {gene_names[g]} has {Xg.shape[0]} rows, expected {n_samples}.")
        if Xg.shape[1] == 0:
            offsets[g + 1] = offsets[g]
            continue

        # 1. Strict pre-imputation variant QC
        isnan = torch.isnan(Xg)
        miss_rate = isnan.float().mean(dim=0)
        obs_counts = torch.clamp((~isnan).sum(dim=0).float(), min=1.0)
        X_zero = torch.where(isnan, torch.zeros_like(Xg), Xg)

        mean_dosage = X_zero.sum(dim=0) / obs_counts
        af = torch.clamp(mean_dosage * 0.5, 0.0, 1.0)
        maf = torch.minimum(af, 1.0 - af)

        qc_mask = (miss_rate <= float(max_missing)) & (maf >= float(min_maf))
        if max_het is not None:
            is_het = (~isnan) & (torch.abs(Xg - 1.0) < 0.25)
            het_rate = is_het.sum(dim=0).float() / obs_counts
            qc_mask = qc_mask & (het_rate <= float(max_het))

        if not bool(torch.any(qc_mask).item()):
            offsets[g + 1] = offsets[g]
            continue

        X_qc = Xg[:, qc_mask]
        nan_qc = torch.isnan(X_qc)
        col_means = torch.where(nan_qc, torch.zeros_like(X_qc), X_qc).sum(dim=0) / torch.clamp(
            (~nan_qc).sum(dim=0).float(), min=1.0
        )
        X_imp = torch.where(nan_qc, col_means.unsqueeze(0), X_qc)
        X_cent = X_imp - X_imp.mean(dim=0, keepdim=True)
        col_std = X_cent.std(dim=0, unbiased=False, keepdim=True)
        valid_std = col_std.squeeze(0) > 1e-6
        if not bool(torch.any(valid_std).item()):
            offsets[g + 1] = offsets[g]
            continue

        Z = X_cent[:, valid_std] / col_std[:, valid_std]
        p_eff = int(Z.shape[1])
        n_snps_qc[g] = p_eff

        # 2. Thin SVD + 95% variance truncation + mild Tikhonov spectral damping (alpha_damping=0.40)
        if p_eff <= n_samples:
            gram = Z.T @ Z
            evals, evecs = torch.linalg.eigh(gram)
            evals = torch.flip(evals, dims=[0])
            evecs = torch.flip(evecs, dims=[1])
            pos = evals > 1e-5
            if not bool(torch.any(pos).item()):
                offsets[g + 1] = offsets[g]
                continue
            evals = evals[pos]
            evecs = evecs[:, pos]
            U_full = (Z @ evecs) / torch.sqrt(evals).unsqueeze(0)
        else:
            U_svd, s_svd, _ = torch.linalg.svd(Z, full_matrices=False)
            evals = s_svd * s_svd
            pos = evals > 1e-5
            if not bool(torch.any(pos).item()):
                offsets[g + 1] = offsets[g]
                continue
            evals = evals[pos]
            U_full = U_svd[:, pos]

        cum_ratio = torch.cumsum(evals, dim=0) / torch.sum(evals)
        r_hit = int(torch.searchsorted(cum_ratio, float(var_explained)).item()) + 1
        r_g = min(r_hit, len(evals), int(max_rank))

        top_evals = evals[:r_g]
        U_top = U_full[:, :r_g]
        U_top = U_top - U_top.mean(dim=0, keepdim=True)

        lam_damp = float(alpha_damping) * top_evals[0]
        d_raw = top_evals / (top_evals + lam_damp + 1e-12)
        d_norm = d_raw / torch.clamp(d_raw.sum(), min=1e-12)

        U_scaled = U_top * torch.sqrt(d_norm).unsqueeze(0)
        basis_factors.append(U_scaled.to(torch.float32))
        eff_ranks[g] = r_g
        offsets[g + 1] = offsets[g] + r_g

    U_cat = torch.cat(basis_factors, dim=1) if basis_factors else torch.zeros((n_samples, 0), dtype=torch.float32, device=dev)

    # 3. Build global K_bg and per-chromosome chr_K_bg for exact MLMA-LOCO
    chr_K_dict: Dict[str, torch.Tensor] = {}
    chr_w_dict: Dict[str, float] = {}

    if chr_K_bg is not None and len(chr_K_bg) > 0:
        for ch, Kc in chr_K_bg.items():
            chr_K_dict[str(ch)] = _normalize_grm_t(torch.as_tensor(Kc, dtype=torch.float64, device=dev))
            chr_w_dict[str(ch)] = float(chr_bg_weights.get(str(ch), 1.0)) if chr_bg_weights else 1.0
        if K_bg is not None:
            K64 = _normalize_grm_t(torch.as_tensor(K_bg, dtype=torch.float64, device=dev))
        else:
            tot_w = max(sum(chr_w_dict.values()), 1e-12)
            K64 = sum(chr_K_dict[ch] * (chr_w_dict[ch] / tot_w) for ch in chr_K_dict)
            K64 = _normalize_grm_t(K64)
    else:
        # Build per-chromosome GRMs directly from U_cat so LOCO works out of the box even without bg beds!
        if U_cat.shape[1] > 0:
            for ch in np.unique(chrom_str):
                g_ch = np.flatnonzero((chrom_str == ch) & (eff_ranks > 0))
                if len(g_ch) == 0:
                    continue
                cols = np.concatenate([np.arange(offsets[g], offsets[g + 1]) for g in g_ch])
                Uc = U_cat[:, torch.as_tensor(cols, dtype=torch.long, device=dev)]
                Kc = (Uc @ Uc.T).to(torch.float64)
                chr_K_dict[str(ch)] = _normalize_grm_t(Kc)
                chr_w_dict[str(ch)] = float(len(g_ch))

        if K_bg is not None:
            K64 = _normalize_grm_t(torch.as_tensor(K_bg, dtype=torch.float64, device=dev))
        elif X_bg_snps is not None:
            Xb = torch.as_tensor(X_bg_snps, dtype=torch.float64, device=dev)
            nan_b = torch.isnan(Xb)
            bm = torch.where(nan_b, torch.zeros_like(Xb), Xb).sum(dim=0) / torch.clamp((~nan_b).sum(dim=0).double(), min=1.0)
            Xb = torch.where(nan_b, bm.unsqueeze(0), Xb)
            Xb = Xb - Xb.mean(dim=0, keepdim=True)
            bs = Xb.std(dim=0, unbiased=False, keepdim=True)
            keep_b = bs.squeeze(0) > 1e-8
            Zb = Xb[:, keep_b] / bs[:, keep_b]
            K64 = _normalize_grm_t((Zb @ Zb.T) / max(int(keep_b.sum().item()), 1))
        elif chr_K_dict:
            tot_w = max(sum(chr_w_dict.values()), 1e-12)
            K64 = _normalize_grm_t(sum(chr_K_dict[ch] * (chr_w_dict[ch] / tot_w) for ch in chr_K_dict))
        else:
            K64 = torch.eye(n_samples, dtype=torch.float64, device=dev)

    # Top global PCs of K_bg + per-chromosome LOCO PCs (so single-chr LD blocks / 1BL-1RS never get projected out!)
    evals_k, evecs_k = torch.linalg.eigh(K64)
    k_pc = min(int(n_pcs), max(1, n_samples - 2))
    top_pcs = evecs_k[:, -k_pc:].detach().cpu().numpy().astype(np.float64)

    chr_loco_pcs: Dict[str, np.ndarray] = {}
    if len(chr_K_dict) >= 2:
        tot_w = sum(chr_w_dict.values())
        for ch in chr_K_dict:
            rem_w = tot_w - chr_w_dict[ch]
            if rem_w > 1e-12:
                Km = sum(chr_K_dict[c2] * (chr_w_dict[c2] / rem_w) for c2 in chr_K_dict if c2 != ch)
                Km = _normalize_grm_t(Km)
                _, ev_m = torch.linalg.eigh(Km)
                chr_loco_pcs[ch] = ev_m[:, -k_pc:].detach().cpu().numpy().astype(np.float64)

    # 4. Structure-projected chromosome LD scores & sparse local LD kernel
    gene_ld_scores, local_ld_csr, w_block = compute_projected_ld_structure(
        U_cat=U_cat,
        col_offsets=offsets,
        chroms=chrom_str,
        gene_mids=mids_arr,
        X_struct=top_pcs,
        chr_loco_pcs=chr_loco_pcs if chr_loco_pcs else None,
        local_r_thresh=ld_r_thresh,
        max_ld_bp=float(max_ld_bp),
    )

    # 5. Contiguous LD-respecting block IDs for bivariate Delete-1 jackknife
    w_np = w_block.detach().cpu().numpy()
    n_target_blk = max(2, min(int(n_jackknife_blocks), max(2, n_genes // 5)))
    target_step = max(1.0, float(n_genes) / n_target_blk)
    block_ids = np.zeros(n_genes, dtype=np.int32)
    curr_blk, curr_count = 0, 0
    for g in range(n_genes):
        if g > 0:
            new_chr = chrom_str[g] != chrom_str[g - 1]
            can_cut = (curr_count >= target_step) and (w_np[g] > 0.5 and w_np[g - 1] > 0.5)
            if new_chr or can_cut:
                curr_blk += 1
                curr_count = 0
        block_ids[g] = curr_blk
        curr_count += 1

    return GeneBasisBank(
        U_cat=U_cat,
        col_offsets=offsets,
        gene_names=list(gene_names),
        chroms=chrom_str,
        subgenomes=sub_arr,
        effective_ranks=eff_ranks,
        gene_mids=mids_arr,
        gene_lengths=lens_arr,
        n_snps_per_gene=n_snps_qc,
        gene_ld_scores=gene_ld_scores,
        local_ld_csr=local_ld_csr,
        ld_block_weights=w_block,
        ld_block_ids=block_ids,
        K_bg=K64,
        chr_K_bg=chr_K_dict,
        chr_bg_weights=chr_w_dict,
        top_pcs=top_pcs,
        n_samples=n_samples,
    )


def _quantile_spline_basis(x: np.ndarray, n_bins: int = 8) -> np.ndarray:
    """Piecewise-linear quantile hinge basis (captures nonlinear LD & expression-decile effects)."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    sd = float(np.std(arr))
    if sd <= 1e-10:
        return np.zeros((len(arr), 0), dtype=np.float32)
    cols = [(arr - np.mean(arr)) / sd]
    qs = np.unique(np.quantile(arr, np.linspace(0.1, 0.9, max(2, int(n_bins) - 1))))
    for q in qs:
        h = np.maximum(0.0, arr - q)
        hsd = float(np.std(h))
        if hsd > 1e-8:
            cols.append((h - np.mean(h)) / hsd)
    return np.column_stack(cols).astype(np.float32)


def _generate_within_chrom_circular_shifts(
    chroms: np.ndarray,
    n_perm: int = 1000,
    min_shift_genes: int = 15,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate within-chromosome circular shift + random orientation reflection indices (n_perm, G).
    Preserves exact chromosome-level score distributions and long-range pericentromeric LD blocks.
    """
    rng = np.random.default_rng(seed)
    n_genes = len(chroms)
    perm_mat = np.empty((int(n_perm), n_genes), dtype=np.int64)
    chr_slices = [np.flatnonzero(chroms == c) for c in np.unique(chroms)]
    for b in range(int(n_perm)):
        for idx_c in chr_slices:
            L = len(idx_c)
            if L <= 2:
                perm_mat[b, idx_c] = idx_c
                continue
            buf = min(int(min_shift_genes), max(1, L // 4))
            hi = max(buf + 1, L - buf)
            shift = int(rng.integers(buf, hi)) if hi > buf else int(rng.integers(1, L))
            arr = idx_c[::-1] if rng.random() < 0.5 else idx_c
            perm_mat[b, idx_c] = np.roll(arr, shift)
    return perm_mat


def deduplicate_target_weights_ld(
    W_target: np.ndarray,
    local_ld_csr: sp.csr_matrix,
) -> np.ndarray:
    """
    Within-Target Active-Set Local LD De-duplication:
        denom_{t,g} = sum_{g'} I(W_{t,g'} > 0) * R_loc[g, g'] >= 1.0
        W_dedup_{t,g} = W_{t,g} / denom_{t,g}, L2-normalized per target.

    - An isolated tissue marker surrounded by 99 silent pericentromeric neighbors gets denom=1.0 (zero dilution).
    - 5 co-expressed tandem-duplicate markers inside 1 LD block get denom~5.0 (1 shared locus vote).
    """
    W = np.asarray(W_target, dtype=np.float32)
    if W.ndim == 1:
        W = W[None, :]
    active = sp.csr_matrix((W > 0).astype(np.float32))
    denom = np.maximum((active @ local_ld_csr.T).toarray().astype(np.float32), 1.0)
    W_out = W / denom
    norms = np.linalg.norm(W_out, axis=1, keepdims=True)
    return W_out / np.maximum(norms, 1e-8)


class DualREMLScoreEngine:
    """
    v2.5 LOCO Competitive Baseline-LD Score & Simultaneous Dual-Layer Spatial Inference Engine.
    """

    def __init__(self, bank: GeneBasisBank):
        self.bank = bank
        self.device = bank.U_cat.device
        self._n_genes = len(bank.gene_names)
        gene_ids_per_col = np.repeat(np.arange(self._n_genes, dtype=np.int64), bank.effective_ranks)
        self._col_to_gene = torch.as_tensor(gene_ids_per_col, dtype=torch.long, device=self.device)

        # Pre-index per-chromosome column ranges and active gene indices for O(1) LOCO loops
        self._chrom_list = list(np.unique(bank.chroms))
        self._chr_gene_idx: Dict[str, np.ndarray] = {}
        self._chr_loco_K: Dict[str, np.ndarray] = {}
        self._eig_cache: Dict[Tuple[str, bytes], Tuple[np.ndarray, np.ndarray]] = {}

        valid_chr_keys = [ch for ch in bank.chr_K_bg.keys()]
        tot_w = sum(bank.chr_bg_weights.get(ch, 1.0) for ch in valid_chr_keys)
        K_global_np = bank.K_bg.detach().cpu().numpy()

        for ch in self._chrom_list:
            self._chr_gene_idx[str(ch)] = np.flatnonzero(bank.chroms == ch)
            if len(valid_chr_keys) >= 2 and str(ch) in bank.chr_K_bg:
                rem_w = tot_w - bank.chr_bg_weights.get(str(ch), 1.0)
                if rem_w > 1e-12:
                    K_minus = sum(
                        bank.chr_K_bg[c2] * (bank.chr_bg_weights.get(c2, 1.0) / rem_w)
                        for c2 in valid_chr_keys
                        if c2 != str(ch)
                    )
                    self._chr_loco_K[str(ch)] = _normalize_grm_t(K_minus).detach().cpu().numpy()
                else:
                    self._chr_loco_K[str(ch)] = K_global_np
            else:
                self._chr_loco_K[str(ch)] = K_global_np

    def _build_covariate_matrix(
        self,
        X_cov: Optional[np.ndarray],
        include_top_pcs: bool = True,
    ) -> Optional[np.ndarray]:
        parts = []
        if include_top_pcs and self.bank.top_pcs.size > 0:
            parts.append(self.bank.top_pcs)
        if X_cov is not None:
            Xc = np.asarray(X_cov, dtype=np.float64)
            if Xc.ndim == 1:
                Xc = Xc[:, None]
            parts.append(Xc)
        return np.hstack(parts) if parts else None

    def decouple_mendelian_peaks(
        self,
        y: np.ndarray,
        Q0: np.ndarray,
        z_thresh: float = 8.5,
        max_peaks: int = 5,
    ) -> MajorPeakResult:
        """
        Stage-0 Greedy Conditional Mendelian Peak Track (|Z_GWA| > 8.5, p < 2e-17).
        Scans the full low-rank haplotype basis U_cat orthogonal to Q_0 so any major
        causal SNP anywhere inside a gene's cis window (>=95% variance) is captured
        without relying on an arbitrary midpoint SNP.
        """
        y_curr = np.asarray(y, dtype=np.float64).ravel().copy()
        if self.bank.U_cat.shape[1] == 0:
            return MajorPeakResult(y_curr, np.array([], dtype=np.int64), [], np.array([]), np.array([]), None)

        Q0_t = torch.as_tensor(Q0, dtype=torch.float32, device=self.device)
        U_all = self.bank.U_cat  # (N, R_total)
        df_eff = float(Q0.shape[1])
        r_tot = U_all.shape[1]
        # Compute ||Q0^T U_j||_2 in 32k-column chunks to avoid allocating a full (N, R_total) projected copy!
        U_norm = torch.empty(r_tot, dtype=torch.float32, device=self.device)
        for c0 in range(0, r_tot, 32768):
            c1 = min(r_tot, c0 + 32768)
            qt_u = Q0_t.T @ U_all[:, c0:c1]
            U_norm[c0:c1] = torch.norm(qt_u, dim=0).clamp_min(1e-8)
            del qt_u
        active_cols = torch.ones(r_tot, dtype=torch.bool, device=self.device)
        col_to_gene_np = self._col_to_gene.detach().cpu().numpy()

        peak_idx, peak_z, peak_pve, X_list = [], [], [], []
        y0_ss = float(np.sum((Q0.T @ y_curr) ** 2))

        for _ in range(int(max_peaks)):
            yr = Q0 @ (Q0.T @ y_curr)
            yr_t = torch.as_tensor(yr, dtype=torch.float32, device=self.device)
            yr_norm = float(torch.norm(yr_t).item())
            if yr_norm <= 1e-10:
                break
            # Since Q0 Q0^T is idempotent & symmetric: (Q0 Q0^T U)^T (Q0 Q0^T y) == U^T (Q0 Q0^T y) = U^T yr!
            r_vec = (U_all.T @ yr_t) / (U_norm * yr_norm)
            r_vec = torch.where(active_cols, r_vec, torch.zeros_like(r_vec))
            r_abs_np = r_vec.abs().clamp(max=0.9999).detach().cpu().numpy()
            t_vec = r_abs_np * np.sqrt((df_eff - 2.0) / np.maximum(1.0 - r_abs_np ** 2, 1e-8))
            best_col = int(np.argmax(t_vec))
            best_t = float(t_vec[best_col])
            if best_t <= float(z_thresh):
                break

            best_g = int(col_to_gene_np[best_col])
            # Project out the winning gene's full low-rank basis U_g to cleanly strip the Mendelian haplotype
            c0, c1 = int(self.bank.col_offsets[best_g]), int(self.bank.col_offsets[best_g + 1])
            X_g = U_all[:, c0:c1].detach().cpu().numpy().astype(np.float64)
            X_g_res = Q0 @ (Q0.T @ X_g)
            beta, _, _, _ = np.linalg.lstsq(X_g_res, y_curr, rcond=None)
            y_next = y_curr - X_g @ beta
            y_next_ss = float(np.sum((Q0.T @ y_next) ** 2))
            pve_inc = max(0.0, (float(np.sum((Q0.T @ y_curr) ** 2)) - y_next_ss) / max(y0_ss, 1e-12))

            peak_idx.append(best_g)
            peak_z.append(best_t)
            peak_pve.append(pve_inc)
            X_list.append(X_g)
            y_curr = y_next
            # Mask all columns of local-LD neighbor genes to prevent re-picking the same locus
            nbrs = set(self.bank.local_ld_csr.getrow(best_g).indices.tolist())
            nbrs.add(best_g)
            mask_drop = np.isin(col_to_gene_np, list(nbrs))
            active_cols[torch.as_tensor(np.flatnonzero(mask_drop), dtype=torch.long, device=self.device)] = False

        return MajorPeakResult(
            y_residual=y_curr,
            peak_gene_indices=np.asarray(peak_idx, dtype=np.int64),
            peak_gene_names=[self.bank.gene_names[i] for i in peak_idx],
            peak_z_scores=np.asarray(peak_z, dtype=np.float64),
            peak_pve=np.asarray(peak_pve, dtype=np.float64),
            X_major=np.hstack(X_list) if X_list else None,
        )

    def compute_loco_gene_scores(
        self,
        y: np.ndarray | torch.Tensor,
        X_cov: Optional[np.ndarray] = None,
        global_gene_umi: Optional[np.ndarray] = None,
        global_expr_frac: Optional[np.ndarray] = None,
        include_top_pcs: bool = True,
        decouple_major: bool = True,
        major_z_thresh: float = 8.5,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, Dict[str, float], MajorPeakResult]:
        """
        Compute exact per-chromosome LOCO Satterthwaite-Wilson-Hilferty gene scores
        and Baseline-LD + Expression Quantile-Spline competitive normal scores.
        """
        y_np = np.asarray(y, dtype=np.float64).ravel()
        if len(y_np) != self.bank.n_samples:
            raise ValueError(f"Phenotype length {len(y_np)} != bank n_samples {self.bank.n_samples}.")

        Xc_full = self._build_covariate_matrix(X_cov, include_top_pcs=include_top_pcs)
        Q0, _ = _prepare_orthonormal_nullspace(Xc_full, self.bank.n_samples)

        if decouple_major:
            major_res = self.decouple_mendelian_peaks(y_np, Q0, z_thresh=major_z_thresh)
            y_work = major_res.y_residual
            # If major peaks were extracted, absorb X_major into Q0 for exact residual degrees of freedom
            if major_res.X_major is not None:
                Xc_aug = np.hstack([Xc_full, major_res.X_major]) if Xc_full is not None else major_res.X_major
                Q0, _ = _prepare_orthonormal_nullspace(Xc_aug, self.bank.n_samples)
        else:
            major_res = MajorPeakResult(y_np.copy(), np.array([], dtype=np.int64), [], np.array([]), np.array([]), None)
            y_work = y_np

        z_wh = np.zeros(self._n_genes, dtype=np.float32)
        nu_arr = np.ones(self._n_genes, dtype=np.float32)
        chr_h2: Dict[str, float] = {}

        ranks_np = self.bank.effective_ranks
        offsets_np = self.bank.col_offsets

        for ch in self._chrom_list:
            g_ch = self._chr_gene_idx[str(ch)]
            g_act = g_ch[ranks_np[g_ch] > 0]
            if len(g_act) == 0:
                continue

            q_key = (str(ch), Q0.shape, float(Q0[0, 0]), float(Q0[-1, -1]), float(Q0.sum()))
            eig_pair = self._eig_cache.get(q_key)
            if eig_pair is None:
                K_star = Q0.T @ self._chr_loco_K[str(ch)] @ Q0
                K_star = 0.5 * (K_star + K_star.T)
                ev_c, V_c = np.linalg.eigh(K_star)
                eig_pair = (np.maximum(ev_c, 0.0), V_c)
                if len(self._eig_cache) < 256:
                    self._eig_cache[q_key] = eig_pair
            s2_g, s2_e, P0_np, W0_np = _fit_null_reml_spectral(
                y_work, self._chr_loco_K[str(ch)], Q0, precomputed_eig=eig_pair
            )
            chr_h2[str(ch)] = float(s2_g / max(s2_g + s2_e, 1e-15))

            y_p0 = torch.as_tensor(P0_np @ y_work, dtype=torch.float32, device=self.device)
            W0_t = torch.as_tensor(W0_np, dtype=torch.float32, device=self.device)

            # Gather columns of U_cat belonging to active genes on chromosome ch
            col_slices = [np.arange(offsets_np[g], offsets_np[g + 1], dtype=np.int64) for g in g_act]
            cols_ch = np.concatenate(col_slices)
            U_ch = self.bank.U_cat[:, torch.as_tensor(cols_ch, dtype=torch.long, device=self.device)]
            local_mem = np.repeat(np.arange(len(g_act), dtype=np.int64), ranks_np[g_act])
            local_mem_t = torch.as_tensor(local_mem, dtype=torch.long, device=self.device)

            quad_col = (U_ch.T @ y_p0) ** 2
            WU_ch = W0_t.T @ U_ch  # (n_star, R_ch)
            exp_col = (WU_ch * WU_ch).sum(dim=0)

            q_g = torch.zeros(len(g_act), dtype=torch.float32, device=self.device)
            mu_g = torch.zeros(len(g_act), dtype=torch.float32, device=self.device)
            q_g.index_add_(0, local_mem_t, quad_col)
            mu_g.index_add_(0, local_mem_t, exp_col)

            # Exact null variance v_g = 2 * ||U_g^T P_0 U_g||_F^2 grouped by rank r_g
            v_g = torch.zeros(len(g_act), dtype=torch.float32, device=self.device)
            local_ranks = ranks_np[g_act]
            local_offsets = np.zeros(len(g_act) + 1, dtype=np.int64)
            local_offsets[1:] = np.cumsum(local_ranks)
            for r_val in np.unique(local_ranks):
                loc_r = np.flatnonzero(local_ranks == r_val)
                starts = local_offsets[loc_r]
                col_mat = starts[:, None] + np.arange(r_val, dtype=np.int64)[None, :]
                col_t = torch.as_tensor(col_mat.ravel(), dtype=torch.long, device=self.device)
                WU_r = WU_ch[:, col_t].view(WU_ch.shape[0], len(loc_r), int(r_val)).permute(1, 2, 0)
                gram_r = torch.bmm(WU_r, WU_r.transpose(1, 2))
                v_r = 2.0 * (gram_r * gram_r).sum(dim=(1, 2))
                v_g[torch.as_tensor(loc_r, dtype=torch.long, device=self.device)] = v_r

            q_c = torch.clamp(q_g, min=1e-12)
            mu_c = torch.clamp(mu_g, min=1e-12)
            v_c = torch.clamp(v_g, min=1e-12)
            nu_c = torch.clamp(2.0 * (mu_c * mu_c) / v_c, min=0.5, max=200.0)
            c_wh = 2.0 / (9.0 * nu_c)
            z_c = ((q_c / mu_c) ** (1.0 / 3.0) - (1.0 - c_wh)) / torch.sqrt(c_wh)

            z_wh[g_act] = z_c.detach().cpu().numpy()
            nu_arr[g_act] = nu_c.detach().cpu().numpy()

        # Baseline-LD & Expression Quantile-Spline competitive residualization (on active r_g > 0 genes)
        active = ranks_np > 0
        cov_blocks = [np.ones((self._n_genes, 1), dtype=np.float32)]
        cov_blocks.append(_quantile_spline_basis(np.log1p(self.bank.gene_ld_scores), n_bins=8))
        cov_blocks.append(_quantile_spline_basis(np.log1p(self.bank.gene_lengths), n_bins=4))
        cov_blocks.append(_quantile_spline_basis(np.log1p(self.bank.n_snps_per_gene.astype(np.float32)), n_bins=4))
        cov_blocks.append(_quantile_spline_basis(np.log(np.maximum(nu_arr, 0.5)), n_bins=4))
        if global_gene_umi is not None:
            cov_blocks.append(_quantile_spline_basis(np.log1p(np.asarray(global_gene_umi, dtype=np.float64)), n_bins=10))
        if global_expr_frac is not None:
            cov_blocks.append(_quantile_spline_basis(np.asarray(global_expr_frac, dtype=np.float64), n_bins=6))

        X_gene_cov = np.hstack([b for b in cov_blocks if b.shape[1] > 0]).astype(np.float32)
        # Orthonormalize covariate basis restricted to active genes
        X_act_t = torch.as_tensor(X_gene_cov[active], dtype=torch.float32, device=self.device)
        Q_act, _ = torch.linalg.qr(X_act_t, mode="reduced")
        Q_full_t = torch.zeros((self._n_genes, Q_act.shape[1]), dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(np.flatnonzero(active), dtype=torch.long, device=self.device)
        Q_full_t[act_t] = Q_act

        z_wh_t = torch.as_tensor(z_wh, dtype=torch.float32, device=self.device)
        z_res_t = torch.zeros_like(z_wh_t)
        z_res_act = z_wh_t[act_t] - Q_act @ (Q_act.T @ z_wh_t[act_t])
        z_res_t[act_t] = z_res_act
        z_res = z_res_t.detach().cpu().numpy()

        # 5-stratum LD-score heteroskedastic MAD leveling across active genes
        z_comp = np.zeros(self._n_genes, dtype=np.float32)
        act_idx = np.flatnonzero(active)
        if len(act_idx) >= 50:
            ld_act = self.bank.gene_ld_scores[act_idx]
            edges = np.unique(np.quantile(ld_act, np.linspace(0.0, 1.0, 6)))
            if len(edges) >= 3:
                bins = np.clip(np.digitize(ld_act, edges[1:-1], right=True), 0, len(edges) - 2)
            else:
                bins = np.zeros(len(act_idx), dtype=np.int64)
            for b_id in np.unique(bins):
                g_sub = act_idx[bins == b_id]
                sub = z_res[g_sub]
                med = float(np.median(sub))
                mad = float(np.median(np.abs(sub - med))) * 1.4826
                z_comp[g_sub] = (sub - med) / max(mad, 1e-6)
        elif len(act_idx) > 0:
            sub = z_res[act_idx]
            med = float(np.median(sub))
            mad = float(np.median(np.abs(sub - med))) * 1.4826
            z_comp[act_idx] = (sub - med) / max(mad, 1e-6)

        return z_comp, z_wh, nu_arr, Q_full_t, chr_h2, major_res

    def _circular_omnibus_layer(
        self,
        z_win: torch.Tensor,
        q_win: torch.Tensor,
        W_dedup: np.ndarray,
        perm_idx_t: torch.Tensor,
        fwer_alpha: float = 0.05,
        target_chunk: int = 4096,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluate standardized Winsorized Linear + PosQuad Omnibus scores and simultaneous
        Westfall-Young max-Z FWER across T targets in chunked GPU GEMMs.
        """
        n_targets = W_dedup.shape[0]
        n_perm = perm_idx_t.shape[0]
        # Permuted score matrices: (G, P)
        Z_perm = z_win[perm_idx_t.T]  # (G, P)
        Q_perm = q_win[perm_idx_t.T]  # (G, P)

        z_omni_all = np.zeros(n_targets, dtype=np.float64)
        z_lin_all = np.zeros(n_targets, dtype=np.float64)
        z_quad_all = np.zeros(n_targets, dtype=np.float64)
        p_nom_all = np.ones(n_targets, dtype=np.float64)
        max_null_global = torch.full((n_perm,), -1e9, dtype=torch.float32, device=self.device)

        for t0 in range(0, n_targets, int(target_chunk)):
            t1 = min(n_targets, t0 + int(target_chunk))
            Wt = torch.as_tensor(W_dedup[t0:t1], dtype=torch.float32, device=self.device)  # (tc, G)

            tl_obs = Wt @ z_win      # (tc,)
            tq_obs = Wt @ q_win      # (tc,)
            tl_nul = Wt @ Z_perm     # (tc, P)
            tq_nul = Wt @ Q_perm     # (tc, P)

            ml = tl_nul.mean(dim=1, keepdim=True)
            sl = tl_nul.std(dim=1, unbiased=True, keepdim=True).clamp_min(1e-8)
            mq = tq_nul.mean(dim=1, keepdim=True)
            sq = tq_nul.std(dim=1, unbiased=True, keepdim=True).clamp_min(1e-8)

            zl_nul = (tl_nul - ml) / sl
            zq_nul = (tq_nul - mq) / sq
            tc_nul = zl_nul + zq_nul
            sc = tc_nul.std(dim=1, unbiased=True, keepdim=True).clamp_min(1e-8)
            zo_nul = tc_nul / sc  # (tc, P)

            zl_o = ((tl_obs.unsqueeze(1) - ml) / sl).squeeze(1)
            zq_o = ((tq_obs.unsqueeze(1) - mq) / sq).squeeze(1)
            zo_o = ((zl_o + zq_o) / sc.squeeze(1))

            p_nom = ((zo_nul >= zo_o.unsqueeze(1)).float().sum(dim=1) + 1.0) / float(n_perm + 1)

            z_omni_all[t0:t1] = zo_o.detach().cpu().numpy()
            z_lin_all[t0:t1] = zl_o.detach().cpu().numpy()
            z_quad_all[t0:t1] = zq_o.detach().cpu().numpy()
            p_nom_all[t0:t1] = p_nom.detach().cpu().numpy()

            chunk_max = zo_nul.max(dim=0).values  # (P,)
            max_null_global = torch.maximum(max_null_global, chunk_max)

        max_null_np = max_null_global.detach().cpu().numpy().astype(np.float64)
        p_fwer = (1.0 + np.sum(max_null_np[None, :] >= z_omni_all[:, None], axis=1)) / float(n_perm + 1)
        sig_mask = p_fwer <= float(fwer_alpha)
        return z_omni_all, z_lin_all, z_quad_all, p_nom_all, p_fwer, sig_mask

    def map_trait(
        self,
        y: np.ndarray | torch.Tensor,
        domain_gene_weights: torch.Tensor | np.ndarray,
        spot_weights: Optional[torch.Tensor | np.ndarray] = None,
        X_cov: Optional[np.ndarray] = None,
        global_gene_umi: Optional[np.ndarray] = None,
        global_expr_frac: Optional[np.ndarray] = None,
        include_top_pcs: bool = True,
        decouple_major: bool = True,
        major_z_thresh: float = 8.5,
        z_cap: float = 3.5,
        n_perm: int = 1000,
        min_shift_genes: int = 15,
        fwer_alpha: float = 0.05,
        seed: int = 42,
    ) -> DualScoreResult:
        """
        Map a quantitative phenotype onto M micro-domains (Dom-FWER) and optionally all
        N_spot spatial coordinates (Spot-FWER + continuous Z_spot map).
        """
        z_comp, z_wh, nu_arr, Q_gene_cov, chr_h2, major_res = self.compute_loco_gene_scores(
            y=y,
            X_cov=X_cov,
            global_gene_umi=global_gene_umi,
            global_expr_frac=global_expr_frac,
            include_top_pcs=include_top_pcs,
            decouple_major=decouple_major,
            major_z_thresh=major_z_thresh,
        )

        # Winsorized linear & baseline-orthogonalized positive quadratic scores
        z_win_t = torch.clamp(torch.as_tensor(z_comp, dtype=torch.float32, device=self.device), -float(z_cap), float(z_cap))
        q_raw_t = torch.clamp(z_win_t, min=0.0) ** 2
        q_win_t = q_raw_t - Q_gene_cov @ (Q_gene_cov.T @ q_raw_t)

        perm_idx = _generate_within_chrom_circular_shifts(
            self.bank.chroms, n_perm=int(n_perm), min_shift_genes=int(min_shift_genes), seed=int(seed)
        )
        perm_idx_t = torch.as_tensor(perm_idx, dtype=torch.long, device=self.device)

        W_dom_np = (
            domain_gene_weights.detach().cpu().numpy()
            if isinstance(domain_gene_weights, torch.Tensor)
            else np.asarray(domain_gene_weights, dtype=np.float32)
        )
        if W_dom_np.ndim == 1:
            W_dom_np = W_dom_np[None, :]
        if W_dom_np.shape[1] != self._n_genes:
            raise ValueError(f"domain_gene_weights has {W_dom_np.shape[1]} genes, expected {self._n_genes}.")

        W_dom_dedup = deduplicate_target_weights_ld(W_dom_np, self.bank.local_ld_csr)
        dom_z, dom_zl, dom_zq, dom_p_nom, dom_p_fwer, dom_sig = self._circular_omnibus_layer(
            z_win_t, q_win_t, W_dom_dedup, perm_idx_t, fwer_alpha=fwer_alpha
        )

        spot_z_np = spot_pfwer_np = spot_sig_np = None
        if spot_weights is not None:
            W_sp_np = (
                spot_weights.detach().cpu().numpy()
                if isinstance(spot_weights, torch.Tensor)
                else np.asarray(spot_weights, dtype=np.float32)
            )
            if W_sp_np.shape[1] != self._n_genes:
                raise ValueError(f"spot_weights has {W_sp_np.shape[1]} genes, expected {self._n_genes}.")
            W_sp_dedup = deduplicate_target_weights_ld(W_sp_np, self.bank.local_ld_csr)
            sp_z, _, _, _, sp_pfwer, sp_sig = self._circular_omnibus_layer(
                z_win_t, q_win_t, W_sp_dedup, perm_idx_t, fwer_alpha=fwer_alpha
            )
            spot_z_np = sp_z.astype(np.float32)
            spot_pfwer_np = sp_pfwer.astype(np.float32)
            spot_sig_np = sp_sig

        mean_h2 = float(np.mean(list(chr_h2.values()))) if chr_h2 else 0.0
        return DualScoreResult(
            null_h2_bg=mean_h2,
            chr_null_h2_bg=chr_h2,
            gene_z_competitive=z_comp,
            gene_z_raw_wh=z_wh,
            gene_eff_df=nu_arr,
            domain_z=dom_z,
            domain_z_linear=dom_zl,
            domain_z_quad=dom_zq,
            domain_p_nominal=dom_p_nom,
            domain_p_fwer=dom_p_fwer,
            domain_significant=dom_sig,
            spot_z=spot_z_np,
            spot_p_fwer=spot_pfwer_np,
            spot_significant=spot_sig_np,
            major_peaks=major_res,
        )

    def map_trait_multiscale(
        self,
        y: np.ndarray | torch.Tensor,
        domain_raw_scores: np.ndarray,
        global_gene_umi: np.ndarray,
        global_expr_frac: Optional[np.ndarray] = None,
        top_fracs: Sequence[float] = (0.005, 0.01, 0.02),
        min_k: int = 60,
        max_k: int = 500,
        X_cov: Optional[np.ndarray] = None,
        include_top_pcs: bool = True,
        decouple_major: bool = True,
        major_z_thresh: float = 8.5,
        z_cap: float = 3.5,
        n_perm: int = 1000,
        min_shift_genes: int = 15,
        fwer_alpha: float = 0.05,
        seed: int = 42,
    ) -> MultiscaleDualScoreResult:
        """
        Evaluate a fixed species-agnostic transcriptome proportion grid (default 0.5%, 1%, 2%)
        simultaneously inside ONE within-chromosome circular-shift Westfall-Young max-Z test,
        paying the exact multiple-testing cost across all (scale x domain) hypotheses.
        """
        from .spatial import build_multiscale_domain_weights

        raw_np = np.asarray(domain_raw_scores, dtype=np.float32)
        if raw_np.ndim == 1:
            raw_np = raw_np[None, :]
        m_dom, g_in = raw_np.shape
        if g_in != self._n_genes:
            raise ValueError(f"domain_raw_scores has {g_in} genes, expected {self._n_genes}.")

        n_expr = int((np.asarray(global_gene_umi, dtype=np.float64) > 0.0).sum())
        W_stack, k_list = build_multiscale_domain_weights(
            domain_raw_scores=raw_np,
            n_expressed_genes=n_expr,
            top_fracs=top_fracs,
            min_k=min_k,
            max_k=max_k,
        )
        res_flat = self.map_trait(
            y=y,
            domain_gene_weights=W_stack,
            spot_weights=None,
            X_cov=X_cov,
            global_gene_umi=global_gene_umi,
            global_expr_frac=global_expr_frac,
            include_top_pcs=include_top_pcs,
            decouple_major=decouple_major,
            major_z_thresh=major_z_thresh,
            z_cap=z_cap,
            n_perm=n_perm,
            min_shift_genes=min_shift_genes,
            fwer_alpha=fwer_alpha,
            seed=seed,
        )
        n_scales = len(k_list)
        z_grid = res_flat.domain_z.reshape(n_scales, m_dom)
        p_grid = res_flat.domain_p_fwer.reshape(n_scales, m_dom)
        best_s = np.argmax(z_grid, axis=0)
        z_max = z_grid[best_s, np.arange(m_dom)]
        p_min = p_grid[best_s, np.arange(m_dom)]
        return MultiscaleDualScoreResult(
            top_fracs=[float(f) for f in top_fracs],
            resolved_ks=k_list,
            scale_domain_z=z_grid,
            scale_domain_p_fwer=p_grid,
            domain_z_max=z_max,
            domain_best_scale_idx=best_s,
            domain_p_fwer=p_min,
            domain_significant=p_min <= float(fwer_alpha),
            null_h2_bg=res_flat.null_h2_bg,
            gene_z_competitive=res_flat.gene_z_competitive,
            major_peaks=res_flat.major_peaks,
        )


def project_major_peaks_to_domains(
    major_peaks: Optional[MajorPeakResult],
    domain_raw_scores: np.ndarray,
    domain_names: Sequence[str],
    global_gene_umi: Optional[np.ndarray] = None,
) -> MajorPeakDomainProjection:
    """
    Quantitatively project Stage-0 Mendelian major-peak genes onto UN-TRUNCATED domain EB
    specificity scores (avoiding Top-K blind spots on moderately expressed major loci).
    Returns per-domain specificity scores and empirical within-domain percentiles among
    expressed genes (0..100%).
    """
    raw = np.asarray(domain_raw_scores, dtype=np.float32)
    if raw.ndim == 1:
        raw = raw[None, :]
    m_dom, n_genes = raw.shape
    dnames = [str(d) for d in domain_names]
    if len(dnames) != m_dom:
        raise ValueError(f"len(domain_names)={len(dnames)} != domain_raw_scores.shape[0]={m_dom}.")

    if major_peaks is None or len(major_peaks.peak_gene_indices) == 0:
        return MajorPeakDomainProjection(
            peak_gene_indices=np.zeros(0, dtype=np.int64),
            peak_gene_names=[],
            peak_z_scores=np.zeros(0, dtype=np.float64),
            peak_pve=np.zeros(0, dtype=np.float64),
            domain_names=dnames,
            peak_domain_scores=np.zeros((0, m_dom), dtype=np.float32),
            peak_domain_percentiles=np.zeros((0, m_dom), dtype=np.float32),
            peak_top_domain=[],
        )

    expr_mask = (
        (np.asarray(global_gene_umi, dtype=np.float64) > 0.0)
        if global_gene_umi is not None
        else (raw.max(axis=0) > 0.0)
    )
    if not np.any(expr_mask):
        expr_mask = np.ones(n_genes, dtype=bool)
    raw_expr = raw[:, expr_mask]  # (M, G_expr)

    p_idx = np.asarray(major_peaks.peak_gene_indices, dtype=np.int64)
    k_peak = len(p_idx)
    scores = raw[:, p_idx].T.astype(np.float32)  # (K_peak, M)
    pcts = np.zeros((k_peak, m_dom), dtype=np.float32)
    top_doms: List[str] = []

    for i in range(k_peak):
        for m in range(m_dom):
            s_val = float(scores[i, m])
            if s_val <= 0.0:
                pcts[i, m] = 0.0
            else:
                pcts[i, m] = float(100.0 * np.mean(raw_expr[m] <= s_val))
        if float(scores[i].max()) <= 0.0:
            top_doms.append("Unexpressed")
        else:
            top_doms.append(dnames[int(np.argmax(scores[i]))])

    return MajorPeakDomainProjection(
        peak_gene_indices=p_idx,
        peak_gene_names=list(major_peaks.peak_gene_names),
        peak_z_scores=np.asarray(major_peaks.peak_z_scores, dtype=np.float64),
        peak_pve=np.asarray(major_peaks.peak_pve, dtype=np.float64),
        domain_names=dnames,
        peak_domain_scores=scores,
        peak_domain_percentiles=pcts,
        peak_top_domain=top_doms,
    )


def _materialize_domain_kernels(
    bank: GeneBasisBank,
    domain_gene_weights: torch.Tensor | np.ndarray,
) -> List[torch.Tensor]:
    """Materialize M trace-normalized domain kernels K_m (float64) using active-set LD-deduplicated weights."""
    dev = bank.U_cat.device
    W_np = (
        domain_gene_weights.detach().cpu().numpy()
        if isinstance(domain_gene_weights, torch.Tensor)
        else np.asarray(domain_gene_weights, dtype=np.float32)
    )
    if W_np.ndim == 1:
        W_np = W_np[None, :]
    W_dedup = deduplicate_target_weights_ld(W_np, bank.local_ld_csr)
    active = (bank.effective_ranks > 0).astype(np.float32)
    eff_w = W_dedup * active[None, :]
    eff_w /= np.maximum(eff_w.sum(axis=1, keepdims=True), 1e-12)

    m_dom = eff_w.shape[0]
    n = bank.n_samples
    kernels: List[torch.Tensor] = []
    for m in range(m_dom):
        if bank.U_cat.shape[1] == 0:
            Km = torch.eye(n, dtype=torch.float64, device=dev)
        else:
            col_w = np.repeat(eff_w[m], bank.effective_ranks)
            cw_t = torch.as_tensor(np.sqrt(np.maximum(col_w, 0.0)), dtype=torch.float32, device=dev)
            Um = bank.U_cat * cw_t.unsqueeze(0)
            Km = _normalize_grm_t((Um @ Um.T).to(torch.float64))
        kernels.append(Km)
    return kernels


def _solve_nonneg_qp(G_reg: np.ndarray, b: np.ndarray, max_iter: int = 1000) -> np.ndarray:
    """Solve strictly convex non-negative QP: min_{x >= 0} 0.5 x^T G_reg x - b^T x."""
    k = len(b)
    x = np.zeros(k, dtype=np.float64)
    diag = np.maximum(np.diag(G_reg), 1e-15)
    for _ in range(max_iter):
        x_old = x.copy()
        for j in range(k):
            r_j = b[j] - np.dot(G_reg[j], x) + G_reg[j, j] * x[j]
            x[j] = max(0.0, r_j / diag[j])
        if np.linalg.norm(x - x_old, ord=np.inf) < 1e-11:
            break
    return x


def solve_regularized_multikernel_he(
    bank: GeneBasisBank,
    y: np.ndarray | torch.Tensor,
    domain_gene_weights: torch.Tensor | np.ndarray,
    X_cov: Optional[np.ndarray] = None,
    ridge_alpha: float = 0.05,
) -> MultiKernelVarianceResult:
    """Stage-2 Joint Multi-Kernel Variance Partitioning via M_X-sandwiched Schur-Ridge NNQP."""
    y_np = np.asarray(y, dtype=np.float64).ravel()
    n = bank.n_samples
    Q0, p = _prepare_orthonormal_nullspace(X_cov, n)
    n_star = n - p
    Q0_t = torch.as_tensor(Q0, dtype=torch.float64, device=bank.U_cat.device)
    y_star = Q0.T @ y_np
    y_ss = float(np.dot(y_star, y_star))

    dom_kernels = _materialize_domain_kernels(bank, domain_gene_weights)
    all_kernels = dom_kernels + [bank.K_bg]
    k_tot = len(all_kernels)

    K_stars: List[torch.Tensor] = []
    traces = np.zeros(k_tot, dtype=np.float64)
    quads = np.zeros(k_tot, dtype=np.float64)
    y_star_t = torch.as_tensor(y_star, dtype=torch.float64, device=bank.U_cat.device)

    for idx, Km in enumerate(all_kernels):
        Ks = Q0_t.T @ Km @ Q0_t
        Ks = 0.5 * (Ks + Ks.T)
        K_stars.append(Ks)
        traces[idx] = float(torch.trace(Ks).item())
        quads[idx] = float((y_star_t @ (Ks @ y_star_t)).item())

    A = np.zeros((k_tot, k_tot), dtype=np.float64)
    for i in range(k_tot):
        for j in range(i, k_tot):
            A[i, j] = A[j, i] = float(torch.sum(K_stars[i] * K_stars[j]).item())

    G_he = A - np.outer(traces, traces) / n_star
    b_he = quads - (traces / n_star) * y_ss

    eigs_raw = np.linalg.eigvalsh(G_he)
    raw_cond = float(np.max(eigs_raw) / max(float(np.min(eigs_raw)), 1e-15)) if np.min(eigs_raw) > 1e-15 else 1e15

    G_reg = G_he + float(ridge_alpha) * float(np.mean(np.diag(G_he))) * np.eye(k_tot, dtype=np.float64)
    eigs_reg = np.linalg.eigvalsh(G_reg)
    reg_cond = float(np.max(eigs_reg) / max(float(np.min(eigs_reg)), 1e-15))

    sigma2_vec = _solve_nonneg_qp(G_reg, b_he)
    dom_s2 = sigma2_vec[:-1]
    bg_s2 = float(sigma2_vec[-1])
    eps_s2 = max(0.0, (y_ss - float(np.dot(traces, sigma2_vec))) / n_star)
    tot_var = max(float(np.sum(dom_s2)) + bg_s2 + eps_s2, 1e-15)

    return MultiKernelVarianceResult(
        domain_sigma2=dom_s2,
        bg_sigma2=bg_s2,
        eps_sigma2=eps_s2,
        domain_h2_share=dom_s2 / tot_var,
        bg_h2_share=bg_s2 / tot_var,
        gram_condition_number=raw_cond,
        stabilized_condition_number=reg_cond,
    )


def estimate_bivariate_domain_covariance(
    bank: GeneBasisBank,
    y_a: np.ndarray | torch.Tensor,
    y_b: np.ndarray | torch.Tensor,
    domain_gene_weights: torch.Tensor | np.ndarray,
    X_cov: Optional[np.ndarray] = None,
    ridge_alpha: float = 0.08,
    rg_h2_floor: float = 0.01,
    rg_shrink_h2: float = 0.005,
    n_perm: int = 1000,
    n_param_null: int = 1000,
    seed: int = 42,
) -> BivariateDomainResult:
    """PSD-Guaranteed Bivariate Spatial-Domain Genetic Covariance & Cross-Trait Bilinear Score."""
    dev = bank.U_cat.device
    ya_full = np.asarray(y_a, dtype=np.float64).ravel()
    yb_full = np.asarray(y_b, dtype=np.float64).ravel()
    valid = (~np.isnan(ya_full)) & (~np.isnan(yb_full))
    n_ov = int(np.sum(valid))
    if n_ov < 30:
        raise ValueError(f"Insufficient overlapping non-missing samples ({n_ov} < 30).")

    idx_t = torch.as_tensor(np.flatnonzero(valid), dtype=torch.long, device=dev)
    ya, yb = ya_full[valid], yb_full[valid]
    Xc_sub = np.asarray(X_cov, dtype=np.float64)[valid] if X_cov is not None else None

    Q0, p = _prepare_orthonormal_nullspace(Xc_sub, n_ov)
    n_star = n_ov - p
    Q0_t = torch.as_tensor(Q0, dtype=torch.float64, device=dev)

    U_sub = bank.U_cat[idx_t]
    U_sub = U_sub - U_sub.mean(dim=0, keepdim=True)
    K_bg_sub = _normalize_grm_t(bank.K_bg[idx_t][:, idx_t])

    sub_bank = GeneBasisBank(
        U_cat=U_sub,
        col_offsets=bank.col_offsets,
        gene_names=bank.gene_names,
        chroms=bank.chroms,
        subgenomes=bank.subgenomes,
        effective_ranks=bank.effective_ranks,
        gene_mids=bank.gene_mids,
        gene_lengths=bank.gene_lengths,
        n_snps_per_gene=bank.n_snps_per_gene,
        gene_ld_scores=bank.gene_ld_scores,
        local_ld_csr=bank.local_ld_csr,
        ld_block_weights=bank.ld_block_weights,
        ld_block_ids=bank.ld_block_ids,
        K_bg=K_bg_sub,
        chr_K_bg={},
        chr_bg_weights={},
        top_pcs=bank.top_pcs[valid] if bank.top_pcs.size > 0 else np.zeros((n_ov, 0)),
        n_samples=n_ov,
    )

    dom_kernels = _materialize_domain_kernels(sub_bank, domain_gene_weights)
    all_kernels = dom_kernels + [sub_bank.K_bg]
    m_dom = len(dom_kernels)
    k_tot = m_dom + 1

    ya_s, yb_s = Q0.T @ ya, Q0.T @ yb
    ya_s_t = torch.as_tensor(ya_s, dtype=torch.float64, device=dev)
    yb_s_t = torch.as_tensor(yb_s, dtype=torch.float64, device=dev)

    K_stars: List[torch.Tensor] = []
    traces, qa, qb, qab = np.zeros(k_tot), np.zeros(k_tot), np.zeros(k_tot), np.zeros(k_tot)
    for i, Km in enumerate(all_kernels):
        Ks = 0.5 * (Q0_t.T @ Km @ Q0_t + (Q0_t.T @ Km @ Q0_t).T)
        K_stars.append(Ks)
        traces[i] = float(torch.trace(Ks).item())
        qa[i] = float((ya_s_t @ (Ks @ ya_s_t)).item())
        qb[i] = float((yb_s_t @ (Ks @ yb_s_t)).item())
        qab[i] = float((ya_s_t @ (Ks @ yb_s_t)).item())

    A = np.zeros((k_tot, k_tot))
    for i in range(k_tot):
        for j in range(i, k_tot):
            A[i, j] = A[j, i] = float(torch.sum(K_stars[i] * K_stars[j]).item())
    G_he = A - np.outer(traces, traces) / n_star
    G_reg = G_he + float(ridge_alpha) * float(np.mean(np.diag(G_he))) * np.eye(k_tot)

    ssa, ssb, ssab = float(ya_s @ ya_s), float(yb_s @ yb_s), float(ya_s @ yb_s)
    va_raw = np.linalg.solve(G_reg, qa - (traces / n_star) * ssa)
    vb_raw = np.linalg.solve(G_reg, qb - (traces / n_star) * ssb)
    cab_raw = np.linalg.solve(G_reg, qab - (traces / n_star) * ssab)

    vp_a, vp_b = ssa / n_star, ssb / n_star
    lam_a, lam_b = float(rg_shrink_h2) * vp_a, float(rg_shrink_h2) * vp_b

    dom_va, dom_vb, dom_cov = np.zeros(m_dom), np.zeros(m_dom), np.zeros(m_dom)
    dom_rg, dom_rg_raw = np.full(m_dom, np.nan), np.full(m_dom, np.nan)
    estimable = np.zeros(m_dom, dtype=bool)
    for m in range(m_dom):
        mat2 = np.array([[va_raw[m], cab_raw[m]], [cab_raw[m], vb_raw[m]]])
        ev, evec = np.linalg.eigh(mat2)
        mp = evec @ np.diag(np.maximum(ev, 0.0)) @ evec.T
        dom_va[m], dom_vb[m], dom_cov[m] = mp[0, 0], mp[1, 1], mp[0, 1]
        den_raw = np.sqrt(dom_va[m] * dom_vb[m])
        if den_raw > 1e-15:
            dom_rg_raw[m] = float(np.clip(dom_cov[m] / den_raw, -1.0, 1.0))
        estimable[m] = (dom_va[m] >= rg_h2_floor * vp_a) and (dom_vb[m] >= rg_h2_floor * vp_b)
        if estimable[m]:
            dom_rg[m] = dom_cov[m] / np.sqrt((dom_va[m] + lam_a) * (dom_vb[m] + lam_b))

    K_bg_np = sub_bank.K_bg.detach().cpu().numpy()
    s2_ga, s2_ea, _, _ = _fit_null_reml_spectral(ya, K_bg_np, Q0)
    s2_gb, s2_eb, _, _ = _fit_null_reml_spectral(yb, K_bg_np, Q0)

    K_star_bg = K_stars[-1].detach().cpu().numpy()
    lam_bg, V_bg = np.linalg.eigh(0.5 * (K_star_bg + K_star_bg.T))
    lam_bg = np.maximum(lam_bg, 0.0)
    ua_obs, ub_obs = V_bg.T @ ya_s, V_bg.T @ yb_s
    da = np.maximum(s2_ga * lam_bg + s2_ea, 1e-15)
    db = np.maximum(s2_gb * lam_bg + s2_eb, 1e-15)

    Xe = np.column_stack([lam_bg, np.ones_like(lam_bg)])
    c_bg, c_eps = np.linalg.lstsq(Xe, ua_obs * ub_obs, rcond=None)[0]
    lim = 0.999 * np.sqrt(da * db)
    dab = np.clip(c_bg * lam_bg + c_eps, -lim, lim)
    null_rg_bg = float(np.clip(c_bg / np.sqrt(s2_ga * s2_gb), -1.0, 1.0)) if (s2_ga > 1e-12 and s2_gb > 1e-12) else 0.0

    n_genes = len(sub_bank.gene_names)
    col_to_gene = torch.as_tensor(
        np.repeat(np.arange(n_genes, dtype=np.int64), sub_bank.effective_ranks), dtype=torch.long, device=dev
    )
    c_gene = torch.zeros(n_genes, dtype=torch.float32, device=dev)

    W_np = (
        domain_gene_weights.detach().cpu().numpy()
        if isinstance(domain_gene_weights, torch.Tensor)
        else np.asarray(domain_gene_weights, dtype=np.float32)
    )
    W_dedup = deduplicate_target_weights_ld(W_np, sub_bank.local_ld_csr)
    H = torch.as_tensor(W_dedup, dtype=torch.float32, device=dev)
    H2 = H * H
    active_w = torch.as_tensor((sub_bank.effective_ranks > 0).astype(np.float32), device=dev)
    co_param_z = co_param_p = None

    if U_sub.shape[1] > 0:
        VQ = torch.as_tensor((Q0 @ V_bg).T, dtype=torch.float32, device=dev)
        B = VQ @ U_sub
        da_t = torch.as_tensor(da, dtype=torch.float32, device=dev)
        db_t = torch.as_tensor(db, dtype=torch.float32, device=dev)
        dab_t = torch.as_tensor(dab, dtype=torch.float32, device=dev)

        ta = B.T @ torch.as_tensor(ua_obs / da, dtype=torch.float32, device=dev)
        tb = B.T @ torch.as_tensor(ub_obs / db, dtype=torch.float32, device=dev)
        cross_exp = ((B * B) * (dab_t / (da_t * db_t)).unsqueeze(1)).sum(dim=0)
        c_gene.index_add_(0, col_to_gene, 0.5 * (ta * tb - cross_exp))

        n_pn = int(n_param_null)
        if n_pn > 0:
            l11 = torch.sqrt(da_t)
            l21 = dab_t / l11
            l22 = torch.sqrt(torch.clamp(db_t - l21 * l21, min=1e-12))
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed) + 104729)
            den_dom = torch.sqrt(torch.clamp(H2 @ active_w, min=1e-20))
            chunk = max(16, min(256, int(6e7 // max(B.shape[1], 1))))
            chunks = []
            for b0 in range(0, n_pn, chunk):
                bsz = min(chunk, n_pn - b0)
                z1 = torch.randn((n_star, bsz), generator=gen, device=dev)
                z2 = torch.randn((n_star, bsz), generator=gen, device=dev)
                ua_n = l11.unsqueeze(1) * z1
                ub_n = l21.unsqueeze(1) * z1 + l22.unsqueeze(1) * z2
                Ta = B.T @ (ua_n / da_t.unsqueeze(1))
                Tb = B.T @ (ub_n / db_t.unsqueeze(1))
                Cn = torch.zeros((n_genes, bsz), dtype=torch.float32, device=dev)
                Cn.index_add_(0, col_to_gene, 0.5 * (Ta * Tb - cross_exp.unsqueeze(1)))
                chunks.append(((H @ Cn) / den_dom.unsqueeze(1)).to(torch.float64))
            null_co = torch.cat(chunks, dim=1).detach().cpu().numpy()

    co_obs = (
        (H.to(torch.float64) @ c_gene.to(torch.float64))
        / torch.sqrt(torch.clamp(H2.to(torch.float64) @ active_w.to(torch.float64), min=1e-20))
    ).detach().cpu().numpy()

    if U_sub.shape[1] > 0 and int(n_param_null) > 0:
        pn_mean = null_co.mean(axis=1)
        pn_sd = np.maximum(null_co.std(axis=1, ddof=1), 1e-12)
        co_param_z = (co_obs - pn_mean) / pn_sd
        co_param_p = (
            1.0 + np.sum(np.abs(null_co - pn_mean[:, None]) >= np.abs(co_obs - pn_mean)[:, None], axis=1)
        ) / (null_co.shape[1] + 1.0)

    perm_idx = _generate_within_chrom_circular_shifts(sub_bank.chroms, n_perm=int(n_perm), seed=int(seed)).T
    perm_t = torch.as_tensor(perm_idx, dtype=torch.long, device=dev)
    co_perm = (
        (H @ c_gene[perm_t]).to(torch.float64)
        / torch.sqrt(torch.clamp((H2 @ active_w[perm_t]).to(torch.float64), min=1e-20))
    ).detach().cpu().numpy()
    p_mean = co_perm.mean(axis=1)
    p_sd = np.maximum(co_perm.std(axis=1, ddof=1), 1e-12)
    co_z = (co_obs - p_mean) / p_sd
    co_p = (1.0 + np.sum(np.abs(co_perm - p_mean[:, None]) >= np.abs(co_obs - p_mean)[:, None], axis=1)) / (n_perm + 1.0)

    b_ids = sub_bank.ld_block_ids
    n_blk = int(b_ids.max()) + 1
    H_np = H.detach().cpu().numpy().astype(np.float64)
    H2_np = H_np * H_np
    c_np = c_gene.detach().cpu().numpy().astype(np.float64)
    aw_np = active_w.detach().cpu().numpy().astype(np.float64)
    num_b, den_b = np.zeros((m_dom, n_blk)), np.zeros((m_dom, n_blk))
    for k in range(n_blk):
        mk = b_ids == k
        if np.any(mk):
            num_b[:, k] = (H_np[:, mk] * c_np[None, mk]).sum(axis=1)
            den_b[:, k] = (H2_np[:, mk] * aw_np[None, mk]).sum(axis=1)
    loo = (num_b.sum(axis=1, keepdims=True) - num_b) / np.sqrt(np.maximum(den_b.sum(axis=1, keepdims=True) - den_b, 1e-20))
    jk_var = ((n_blk - 1.0) / n_blk) * np.sum((loo - loo.mean(axis=1, keepdims=True)) ** 2, axis=1)
    co_jk_z = co_obs / np.maximum(np.sqrt(jk_var), 1e-12)

    return BivariateDomainResult(
        n_overlap=n_ov,
        null_rg_bg=null_rg_bg,
        domain_cov=dom_cov,
        domain_var_a=dom_va,
        domain_var_b=dom_vb,
        domain_rg=dom_rg,
        co_score=co_obs,
        co_perm_z=co_z,
        co_perm_p=co_p,
        co_jackknife_z=co_jk_z,
        domain_rg_estimable=estimable,
        domain_rg_raw=dom_rg_raw,
        co_param_z=co_param_z,
        co_param_p=co_param_p,
    )


def evaluate_gfblup_cv(
    bank: GeneBasisBank,
    y: np.ndarray | torch.Tensor,
    domain_gene_weights: torch.Tensor | np.ndarray,
    X_cov: Optional[np.ndarray] = None,
    cluster_labels: Optional[Sequence] = None,
    n_folds: int = 5,
    seed: int = 42,
) -> GFBLUPResult:
    """Orthogonal Breeding Validation: Multi-Kernel Spatial GFBLUP vs Uniform GBLUP."""
    y_full = np.asarray(y, dtype=np.float64).ravel()
    valid = ~np.isnan(y_full)
    idx_valid = np.flatnonzero(valid)
    yv = y_full[valid]
    nv = len(yv)

    Xv = (
        np.hstack([np.ones((nv, 1)), np.asarray(X_cov, dtype=np.float64)[valid]])
        if X_cov is not None
        else np.ones((nv, 1), dtype=np.float64)
    )

    K_bg_all = bank.K_bg.detach().cpu().numpy()[np.ix_(idx_valid, idx_valid)]
    dom_kernels_t = _materialize_domain_kernels(bank, domain_gene_weights)
    dom_kernels = [Km.detach().cpu().numpy()[np.ix_(idx_valid, idx_valid)] for Km in dom_kernels_t]

    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    if cluster_labels is not None:
        cl = np.asarray(cluster_labels)[valid]
        for u in np.unique(cl):
            te = np.flatnonzero(cl == u)
            tr = np.flatnonzero(cl != u)
            if len(te) >= 10 and len(tr) >= 30:
                folds.append((tr, te))
    if not folds:
        rng = np.random.default_rng(seed)
        chunks = np.array_split(rng.permutation(nv), int(n_folds))
        for k in range(len(chunks)):
            te = chunks[k]
            tr = np.concatenate([chunks[j] for j in range(len(chunks)) if j != k])
            folds.append((tr, te))

    pred_gblup = np.zeros(nv, dtype=np.float64)
    pred_gfblup = np.zeros(nv, dtype=np.float64)
    fold_deltas = []

    for tr, te in folds:
        y_tr = yv[tr]
        X_tr, X_te = Xv[tr], Xv[te]
        Q0_tr, p_tr = _prepare_orthonormal_nullspace(X_tr[:, 1:] if X_tr.shape[1] > 1 else None, len(tr))
        n_star = len(tr) - p_tr

        K_bg_tr = K_bg_all[np.ix_(tr, tr)]
        s2_g, s2_e, _, _ = _fit_null_reml_spectral(y_tr, K_bg_tr, Q0_tr)
        V_tr = max(s2_g, 1e-8) * K_bg_tr + max(s2_e, 1e-8) * np.eye(len(tr))
        V_inv_X = np.linalg.solve(V_tr, X_tr)
        V_inv_y = np.linalg.solve(V_tr, y_tr)
        beta_gb = np.linalg.lstsq(X_tr.T @ V_inv_X, X_tr.T @ V_inv_y, rcond=None)[0]
        alpha_gb = np.linalg.solve(V_tr, y_tr - X_tr @ beta_gb)
        yhat_gb = X_te @ beta_gb + max(s2_g, 1e-8) * (K_bg_all[np.ix_(te, tr)] @ alpha_gb)
        pred_gblup[te] = yhat_gb

        all_K_tr = [Kd[np.ix_(tr, tr)] for Kd in dom_kernels] + [K_bg_tr]
        k_tot = len(all_K_tr)
        y_s = Q0_tr.T @ y_tr
        y_ss = float(np.dot(y_s, y_s))
        Ks_list, tr_vec, q_vec = [], np.zeros(k_tot), np.zeros(k_tot)
        for i, Ki in enumerate(all_K_tr):
            Ks = 0.5 * (Q0_tr.T @ Ki @ Q0_tr + (Q0_tr.T @ Ki @ Q0_tr).T)
            Ks_list.append(Ks)
            tr_vec[i] = np.trace(Ks)
            q_vec[i] = float(y_s @ (Ks @ y_s))

        A = np.zeros((k_tot, k_tot))
        for i in range(k_tot):
            for j in range(i, k_tot):
                A[i, j] = A[j, i] = float(np.sum(Ks_list[i] * Ks_list[j]))
        G_he = A - np.outer(tr_vec, tr_vec) / n_star
        G_reg = G_he + 0.08 * float(np.mean(np.diag(G_he))) * np.eye(k_tot)
        s2_vec = _solve_nonneg_qp(G_reg, q_vec - (tr_vec / n_star) * y_ss)
        s2_eps_gf = max(1e-6, (y_ss - float(np.dot(tr_vec, s2_vec))) / n_star)

        if np.sum(s2_vec) <= 1e-10:
            yhat_gf = yhat_gb
        else:
            V_gf_tr = s2_eps_gf * np.eye(len(tr))
            V_gf_te_tr = np.zeros((len(te), len(tr)))
            all_K_te_tr = [Kd[np.ix_(te, tr)] for Kd in dom_kernels] + [K_bg_all[np.ix_(te, tr)]]
            for i in range(k_tot):
                if s2_vec[i] > 0:
                    V_gf_tr += s2_vec[i] * all_K_tr[i]
                    V_gf_te_tr += s2_vec[i] * all_K_te_tr[i]
            Vg_inv_X = np.linalg.solve(V_gf_tr, X_tr)
            Vg_inv_y = np.linalg.solve(V_gf_tr, y_tr)
            beta_gf = np.linalg.lstsq(X_tr.T @ Vg_inv_X, X_tr.T @ Vg_inv_y, rcond=None)[0]
            alpha_gf = np.linalg.solve(V_gf_tr, y_tr - X_tr @ beta_gf)
            yhat_gf = X_te @ beta_gf + V_gf_te_tr @ alpha_gf

        pred_gfblup[te] = yhat_gf

        y_te_res = yv[te] - X_te @ np.linalg.lstsq(X_te, yv[te], rcond=None)[0]
        gb_res = yhat_gb - X_te @ np.linalg.lstsq(X_te, yhat_gb, rcond=None)[0]
        gf_res = yhat_gf - X_te @ np.linalg.lstsq(X_te, yhat_gf, rcond=None)[0]
        r1 = stats.pearsonr(y_te_res, gb_res)[0] if np.std(gb_res) > 1e-12 else 0.0
        r2 = stats.pearsonr(y_te_res, gf_res)[0] if np.std(gf_res) > 1e-12 else 0.0
        fold_deltas.append(float(r2 - r1))

    r_gb = float(stats.pearsonr(yv, pred_gblup)[0])
    r_gf = float(stats.pearsonr(yv, pred_gfblup)[0])

    y_all_res = yv - Xv @ np.linalg.lstsq(Xv, yv, rcond=None)[0]
    gb_all_res = pred_gblup - Xv @ np.linalg.lstsq(Xv, pred_gblup, rcond=None)[0]
    gf_all_res = pred_gfblup - Xv @ np.linalg.lstsq(Xv, pred_gfblup, rcond=None)[0]
    pr_gb = float(stats.pearsonr(y_all_res, gb_all_res)[0])
    pr_gf = float(stats.pearsonr(y_all_res, gf_all_res)[0])

    fd_arr = np.asarray(fold_deltas, dtype=np.float64)
    if len(fd_arr) >= 2 and np.std(fd_arr, ddof=1) > 1e-15:
        t_stat = float(np.mean(fd_arr) / (np.std(fd_arr, ddof=1) / np.sqrt(len(fd_arr))))
        pval = float(stats.t.sf(t_stat, df=len(fd_arr) - 1))
    else:
        pval = 1.0

    return GFBLUPResult(
        r_gblup=r_gb,
        r_gfblup=r_gf,
        delta_r=r_gf - r_gb,
        partial_r_gblup=pr_gb,
        partial_r_gfblup=pr_gf,
        delta_partial_r=pr_gf - pr_gb,
        fold_delta_partial_r=fd_arr,
        paired_pvalue=pval,
    )
