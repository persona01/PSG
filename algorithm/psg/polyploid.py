"""
Module 3: Polyploid Homoeologous Triad & Evolutionary Selection Engine
======================================================================
Solves three allopolyploid spatial-evolutionary traps identified in red-team review:
1. Superpixel Dirichlet-Multinomial Empirical Bayes Shrinkage (anti-shot-noise):
   Aggregates sparse Bin50 counts conservatively onto M soft spatial microdomains
   (>= 5e4 UMIs/domain), shrinks noisy triad proportions toward slice-wide baseline
   p_bar via conjugate Dirichlet prior alpha_0, and runs exact depth-conditioned
   Multinomial resampling to control FDR < 0.05 (eliminating Jensen's inequality
   O(N_s^{-1/2}) fake switching in vacuolated low-UMI bins).
2. Orthogonal Dosage vs. Simplex ILR Spatial Takeover Decomposition:
   Separates 1:1:1 syntenic triads into Dosage-Conserved weights and Subgenome
   Spatial-Bias takeover weights across [M domains x A/B/D subgenomes].
3. [Subgenome x Recombination-Zone] Stratified Selection & Silenced-Target Rescue:
   Standardizes F_ST and log(pi_landrace / pi_cultivar) strictly within each
   (A/B/D x R1/R2a/C/R2b/R3) stratum before circular genomic permutation, and
   explicitly flags candidate breeding-silenced negative regulators (high genetic
   Rao score + high selection F_ST, but silenced/absent in modern 14 DPA slice).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import scipy.sparse as sp


@dataclass
class TriadDecompositionResult:
    """Outputs of Superpixel Empirical Bayes 1:1:1 Triad Decomposition."""
    kept_triad_indices: np.ndarray         # (T_kept,) indices into input triads_abd
    domain_triad_counts: np.ndarray        # (M, T_kept, 3) float64 aggregated UMI counts
    global_proportions: np.ndarray         # (T_kept, 3) float64 slice-wide p_bar (A, B, D)
    shrunk_proportions: np.ndarray         # (M, T_kept, 3) float64 EB posterior p_tilde
    ilr_perturbation_coords: np.ndarray    # (M, T_kept, 2) float64 Aitchison ILR coords
    aitchison_distance_sq: np.ndarray      # (M, T_kept) float64 squared simplex distance
    switching_g_stat: np.ndarray           # (T_kept,) float64 likelihood-ratio G statistic
    switching_pvals: np.ndarray            # (T_kept,) float64 depth-conditioned MC null P
    switching_qvals: np.ndarray            # (T_kept,) float64 Benjamini-Hochberg FDR
    pseudo_bulk_balanced_mask: np.ndarray  # (T_kept,) bool (near 1/3:1/3:1/3 globally)
    hidden_spatial_switch_mask: np.ndarray # (T_kept,) bool (globally balanced & FDR<alpha & dom shift)
    dosage_gene_weights: np.ndarray        # (M, G_all) float32 dosage-conserved weights
    bias_gene_weights_abd: np.ndarray      # (M, 3, G_all) float32 [domain x A/B/D x gene] bias weights


@dataclass
class SelectionEnrichmentResult:
    """Outputs of [Subgenome x Recombination-Zone] Stratified Selection Enrichment."""
    stratified_z_scores: np.ndarray        # (G,) float64 within-stratum standardized selection stat
    module_enrichment: np.ndarray          # (K_mod,) float64 weighted mean stratified Z
    module_perm_z: np.ndarray              # (K_mod,) float64 circular permutation Z
    module_perm_p: np.ndarray              # (K_mod,) float64 two-sided empirical P


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked_p = p[order]
    q = ranked_p * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def shrunk_triad_decomposition(
    spot_loadings: np.ndarray,
    raw_counts: sp.spmatrix | np.ndarray,
    gene_names: Sequence[str],
    triads_abd: Sequence[Tuple[str, str, str]],
    bank_gene_names: Optional[Sequence[str]] = None,
    alpha_prior: float = 6.0,
    min_triad_total_umi: float = 30.0,
    balance_tol: float = 0.12,
    n_mc_null: int = 1000,
    fdr_alpha: float = 0.05,
    seed: int = 42,
) -> TriadDecompositionResult:
    """
    Perform conservative superpixel UMI aggregation, Dirichlet-Multinomial Empirical
    Bayes shrinkage, depth-conditioned Multinomial switching test, and orthogonal
    Dosage vs. Spatial-Bias gene-weight construction for 1:1:1 syntenic triads.
    """
    W = np.asarray(spot_loadings, dtype=np.float64)
    if W.ndim != 2:
        raise ValueError(f"Expected 2D spot_loadings (N_spot, M), got {W.shape}.")
    n_spots, m_dom = W.shape

    # Partition each spot's UMI counts conservatively across soft microdomains
    row_sum = W.sum(axis=1, keepdims=True)
    W_part = np.where(row_sum > 1e-12, W / np.maximum(row_sum, 1e-12), 1.0 / m_dom)

    # Aggregate raw counts to (M, G_slice): U = W_part^T @ C
    if sp.issparse(raw_counts):
        U_slice = (W_part.T @ raw_counts.tocsr()).astype(np.float64)
    else:
        U_slice = W_part.T @ np.asarray(raw_counts, dtype=np.float64)

    slice_gene_to_idx: Dict[str, int] = {str(g): i for i, g in enumerate(gene_names)}

    valid_triads: List[int] = []
    triad_cols: List[Tuple[int, int, int]] = []
    for t_idx, (ga, gb, gd) in enumerate(triads_abd):
        ia = slice_gene_to_idx.get(str(ga))
        ib = slice_gene_to_idx.get(str(gb))
        id_ = slice_gene_to_idx.get(str(gd))
        if ia is not None and ib is not None and id_ is not None:
            tot_umi = float(U_slice[:, ia].sum() + U_slice[:, ib].sum() + U_slice[:, id_].sum())
            if tot_umi >= float(min_triad_total_umi):
                valid_triads.append(t_idx)
                triad_cols.append((ia, ib, id_))

    t_kept = len(valid_triads)
    target_genes = list(bank_gene_names) if bank_gene_names is not None else list(gene_names)
    g_out = len(target_genes)
    target_to_idx: Dict[str, int] = {str(g): i for i, g in enumerate(target_genes)}

    if t_kept == 0:
        return TriadDecompositionResult(
            kept_triad_indices=np.array([], dtype=np.int64),
            domain_triad_counts=np.zeros((m_dom, 0, 3), dtype=np.float64),
            global_proportions=np.zeros((0, 3), dtype=np.float64),
            shrunk_proportions=np.zeros((m_dom, 0, 3), dtype=np.float64),
            ilr_perturbation_coords=np.zeros((m_dom, 0, 2), dtype=np.float64),
            aitchison_distance_sq=np.zeros((m_dom, 0), dtype=np.float64),
            switching_g_stat=np.array([], dtype=np.float64),
            switching_pvals=np.array([], dtype=np.float64),
            switching_qvals=np.array([], dtype=np.float64),
            pseudo_bulk_balanced_mask=np.array([], dtype=bool),
            hidden_spatial_switch_mask=np.array([], dtype=bool),
            dosage_gene_weights=np.zeros((m_dom, g_out), dtype=np.float32),
            bias_gene_weights_abd=np.zeros((m_dom, 3, g_out), dtype=np.float32),
        )

    Y = np.zeros((m_dom, t_kept, 3), dtype=np.float64)
    for k, (ia, ib, id_) in enumerate(triad_cols):
        Y[:, k, 0] = U_slice[:, ia]
        Y[:, k, 1] = U_slice[:, ib]
        Y[:, k, 2] = U_slice[:, id_]

    # Global proportions p_bar with tiny symmetric regularizer 1/3
    tot_sub = Y.sum(axis=0)  # (T_kept, 3)
    p_bar = (tot_sub + (1.0 / 3.0)) / (tot_sub.sum(axis=1, keepdims=True) + 1.0)

    # Dirichlet-Multinomial Empirical Bayes posterior proportions
    N_mt = Y.sum(axis=2, keepdims=True)  # (M, T_kept, 1)
    alpha0 = float(alpha_prior)
    p_tilde = (Y + alpha0 * p_bar[None, :, :]) / (N_mt + alpha0)

    # Simplex Aitchison Isometric Log-Ratio (ILR) perturbation relative to p_bar
    rel = np.clip(p_tilde / np.clip(p_bar[None, :, :], 1e-12, 1.0), 1e-12, None)
    ilr1 = (1.0 / np.sqrt(2.0)) * np.log(rel[:, :, 0] / rel[:, :, 1])
    ilr2 = (1.0 / np.sqrt(6.0)) * np.log((rel[:, :, 0] * rel[:, :, 1]) / (rel[:, :, 2] ** 2))
    ilr_coords = np.stack([ilr1, ilr2], axis=-1)
    d_aitch_sq = ilr1 ** 2 + ilr2 ** 2  # (M, T_kept)

    # Exact Depth-Conditioned Multinomial Resampling Null for Spatial Switching
    Y_int = np.rint(Y).astype(np.int64)
    N_int = Y_int.sum(axis=2)  # (M, T_kept)

    def _compute_g_stat(counts_3d: np.ndarray, p0_2d: np.ndarray) -> np.ndarray:
        n_sum = np.maximum(counts_3d.sum(axis=-1, keepdims=True), 1)
        p_emp = counts_3d / n_sum
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(counts_3d > 0, p_emp / np.clip(p0_2d[None, :, :], 1e-12, 1.0), 1.0)
            term = np.where(counts_3d > 0, counts_3d * np.log(np.maximum(ratio, 1e-12)), 0.0)
        return 2.0 * term.sum(axis=(0, -1))

    g_obs = _compute_g_stat(Y_int, p_bar)

    rng = np.random.default_rng(seed)
    n_mc = int(n_mc_null)
    exceed = np.zeros(t_kept, dtype=np.int64)
    for k in range(t_kept):
        pk = p_bar[k]
        # Draw (n_mc, M, 3) depth-matched multinomials under spatially invariant p_bar[k]
        sim_k = np.empty((m_dom, n_mc, 3), dtype=np.int64)
        for m in range(m_dom):
            n_mk = int(N_int[m, k])
            if n_mk > 0:
                sim_k[m] = rng.multinomial(n_mk, pk, size=n_mc)
            else:
                sim_k[m] = 0
        # Compute G-stat across n_mc draws
        n_sum = np.maximum(sim_k.sum(axis=-1, keepdims=True), 1)
        p_emp = sim_k / n_sum
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(sim_k > 0, p_emp / np.clip(pk[None, None, :], 1e-12, 1.0), 1.0)
            term = np.where(sim_k > 0, sim_k * np.log(np.maximum(ratio, 1e-12)), 0.0)
        g_sim = 2.0 * term.sum(axis=(0, -1))  # (n_mc,)
        exceed[k] = int(np.sum(g_sim >= g_obs[k]))

    pvals = (1.0 + exceed) / (n_mc + 1.0)
    qvals = _benjamini_hochberg(pvals)

    # Identify Pseudo-Bulk Balanced Triads that switch dominant subgenome across domains
    pb_balanced = np.max(np.abs(p_bar - (1.0 / 3.0)), axis=1) <= float(balance_tol)
    active_dom_mask = N_mt[:, :, 0] >= max(10.0, float(min_triad_total_umi) / m_dom)
    dom_winners = np.argmax(p_tilde, axis=2)  # (M, T_kept)
    has_winner_shift = np.zeros(t_kept, dtype=bool)
    for k in range(t_kept):
        act_m = active_dom_mask[:, k]
        winners_k = dom_winners[act_m, k] if np.sum(act_m) >= 2 else dom_winners[:, k]
        has_winner_shift[k] = len(np.unique(winners_k)) >= 2

    hidden_switch = pb_balanced & (qvals < float(fdr_alpha)) & has_winner_shift

    # Build Orthogonal Dosage vs. Spatial-Bias Gene Weights mapped to target_genes
    dosage_w = np.zeros((m_dom, g_out), dtype=np.float32)
    bias_w = np.zeros((m_dom, 3, g_out), dtype=np.float32)

    mean_n_per_dom = np.maximum(N_mt[:, :, 0].mean(axis=1, keepdims=True), 1.0)
    expr_mag = np.log2(1.0 + N_mt[:, :, 0] / mean_n_per_dom)  # (M, T_kept)
    balance_factor = np.exp(-d_aitch_sq)                       # High when p_tilde == p_bar
    switch_conf = np.where(qvals < float(fdr_alpha), 1.0 - qvals, 0.0)[None, :]  # (1, T_kept)

    for k, orig_t in enumerate(valid_triads):
        ga, gb, gd = triads_abd[orig_t]
        out_ids = [target_to_idx.get(str(ga)), target_to_idx.get(str(gb)), target_to_idx.get(str(gd))]
        for sub_i, gid in enumerate(out_ids):
            if gid is None:
                continue
            # 1. Dosage-conserved weight (shared symmetrically by balanced expressed triads)
            dosage_w[:, gid] = (expr_mag[:, k] * balance_factor[:, k]).astype(np.float32)
            # 2. EB-shrunk spatial takeover bias weight (zero under multinomial noise!)
            pos_shift = np.maximum(0.0, p_tilde[:, k, sub_i] - p_bar[k, sub_i])
            bias_w[:, sub_i, gid] = (expr_mag[:, k] * pos_shift * switch_conf[0, k]).astype(np.float32)

    return TriadDecompositionResult(
        kept_triad_indices=np.asarray(valid_triads, dtype=np.int64),
        domain_triad_counts=Y,
        global_proportions=p_bar,
        shrunk_proportions=p_tilde,
        ilr_perturbation_coords=ilr_coords,
        aitchison_distance_sq=d_aitch_sq,
        switching_g_stat=g_obs,
        switching_pvals=pvals,
        switching_qvals=qvals,
        pseudo_bulk_balanced_mask=pb_balanced,
        hidden_spatial_switch_mask=hidden_switch,
        dosage_gene_weights=dosage_w,
        bias_gene_weights_abd=bias_w,
    )


def stratified_selection_enrichment(
    module_gene_weights: np.ndarray,
    selection_stat: np.ndarray,
    subgenomes: Sequence[str],
    recomb_zones: Sequence[str],
    ld_block_weights: Optional[np.ndarray] = None,
    n_perm: int = 1000,
    seed: int = 42,
) -> SelectionEnrichmentResult:
    """
    Test enrichment of Landrace -> Modern Cultivar selection signals (F_ST or log(pi_L/pi_C))
    across spatial/triad modules while strictly standardizing within each
    [Subgenome (A/B/D) x Recombination Zone (R1/R2a/C/R2b/R3)] stratum, down-weighting
    hitchhiking genes inside one selective-sweep / LD block via w_g^{block} (from
    psg.genetics), and using a studentized statistic
        T = sum_g W_g w_g z_g / sqrt(sum_g W_g^2 w_g)
    under circular genomic permutation (z and w shifted together).
    """
    W = np.asarray(module_gene_weights, dtype=np.float64)
    if W.ndim == 1:
        W = W[None, :]
    k_mod, n_genes = W.shape

    sel = np.asarray(selection_stat, dtype=np.float64).ravel()
    sub_arr = np.asarray([str(s) for s in subgenomes])
    zone_arr = np.asarray([str(z) for z in recomb_zones])
    if len(sel) != n_genes or len(sub_arr) != n_genes or len(zone_arr) != n_genes:
        raise ValueError("Length mismatch among module_gene_weights, selection_stat, subgenomes, recomb_zones.")

    # Within-stratum robust rank-normal (van der Waerden) Z-standardization
    # Eliminates D-subgenome pi_cultivar -> 0 denominator blowups & C-zone background sweeps
    z_strat = np.zeros(n_genes, dtype=np.float64)
    valid_sel = np.isfinite(sel)
    strata = np.char.add(np.char.add(sub_arr, "::"), zone_arr)

    from scipy.stats import norm

    for st in np.unique(strata):
        mask = (strata == st) & valid_sel
        cnt = int(np.sum(mask))
        if cnt < 5:
            continue
        vals = sel[mask]
        ranks = np.argsort(np.argsort(vals)) + 1.0
        # Blom rank-based inverse normal transformation within stratum
        u = (ranks - 0.375) / (cnt + 0.25)
        z_strat[mask] = norm.ppf(u)

    active = valid_sel.astype(np.float64)
    if ld_block_weights is None:
        w_blk = np.ones(n_genes, dtype=np.float64)
    else:
        w_blk = np.clip(np.asarray(ld_block_weights, dtype=np.float64).ravel(), 0.0, 1.0)
        if len(w_blk) != n_genes:
            raise ValueError("ld_block_weights length mismatch.")
    aw = active * w_blk
    W_pos = np.maximum(W, 0.0)
    num_obs = W_pos @ (aw * z_strat)
    den_obs = np.sqrt(np.maximum((W_pos * W_pos) @ aw, 1e-20))
    obs_enrich = num_obs / den_obs

    # Subgenome-stratified circular genomic permutation
    rng = np.random.default_rng(seed)
    n_p = int(n_perm)
    perm_idx = np.empty((n_genes, n_p), dtype=np.int64)
    for sg in np.unique(sub_arr):
        ring = np.flatnonzero(sub_arr == sg)
        L = len(ring)
        if L <= 2:
            perm_idx[ring, :] = ring[:, None]
            continue
        min_s = max(1, int(0.03 * L))
        max_s = max(min_s + 1, L - min_s)
        shifts = rng.integers(min_s, max_s, size=n_p) if max_s > min_s else rng.integers(1, L, size=n_p)
        rolled = (np.arange(L)[:, None] + shifts[None, :]) % L
        perm_idx[ring, :] = ring[rolled]

    Z_perm = z_strat[perm_idx]     # (G, n_p)
    AW_perm = aw[perm_idx]         # (G, n_p) weights travel with their genes
    perm_enrich = (W_pos @ (AW_perm * Z_perm)) / np.sqrt(np.maximum((W_pos * W_pos) @ AW_perm, 1e-20))

    p_mean = perm_enrich.mean(axis=1)
    p_sd = np.maximum(perm_enrich.std(axis=1, ddof=1), 1e-12)
    perm_z = (obs_enrich - p_mean) / p_sd
    perm_p = (1.0 + np.sum(np.abs(perm_enrich - p_mean[:, None]) >= np.abs(obs_enrich - p_mean)[:, None], axis=1)) / (
        n_p + 1.0
    )

    return SelectionEnrichmentResult(
        stratified_z_scores=z_strat,
        module_enrichment=obs_enrich,
        module_perm_z=perm_z,
        module_perm_p=perm_p,
    )


def detect_silenced_breeding_targets(
    gene_rao_scores: np.ndarray,
    slice_gene_totals: np.ndarray,
    stratified_selection_z: np.ndarray,
    gene_names: Sequence[str],
    max_slice_umi: float = 2.0,
    rao_quantile: float = 0.95,
    selection_z_thresh: float = 1.96,
) -> List[Dict[str, object]]:
    """
    Rescue Reference Survivorship Bias:
    Identify candidate negative regulators / breeding-silenced PAV or LoF targets
    that exhibit strong genetic variance contribution (top Rao score) AND strong
    Landrace -> Modern selection (Z >= selection_z_thresh), yet are silenced or
    absent (total UMI <= max_slice_umi) in the modern cultivar 14 DPA spatial slice.
    """
    rao = np.asarray(gene_rao_scores, dtype=np.float64).ravel()
    umi = np.asarray(slice_gene_totals, dtype=np.float64).ravel()
    sel = np.asarray(stratified_selection_z, dtype=np.float64).ravel()

    finite_rao = rao[np.isfinite(rao)]
    if len(finite_rao) == 0:
        return []
    rao_cut = float(np.quantile(finite_rao, rao_quantile))

    hits = np.flatnonzero(
        (umi <= float(max_slice_umi))
        & (rao >= rao_cut)
        & (sel >= float(selection_z_thresh))
    )
    # Sort descending by combined genetic + selection evidence
    order = hits[np.argsort(-(rao[hits] / max(np.std(finite_rao), 1e-12) + sel[hits]))]

    results: List[Dict[str, object]] = []
    for idx in order:
        results.append(
            {
                "gene": str(gene_names[idx]),
                "gene_index": int(idx),
                "rao_score": float(rao[idx]),
                "stratified_selection_z": float(sel[idx]),
                "reference_slice_umi": float(umi[idx]),
            }
        )
    return results
