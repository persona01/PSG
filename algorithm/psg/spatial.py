"""
Module 1: Plant-Native Homotypic Spatial Transcriptomics Engine (PSG v2.5)
==========================================================================
Organ- and species-agnostic spatial specificity & micro-domain representation:

1. Multi-section splitting (`split_connected_sections`):
   Separates independent tissue sections pasted onto one chip (e.g. 3 seeds per
   Stereo-seq chip) and discards detached debris without cross-section edges.
2. Dual-Priority Homotypic Peer Pooling (`compute_homotypic_specificity`):
   - Computes variance-preserving log1p(CP10K) SVD embeddings on the complete
     transcriptome (preserving full library depth before gene subsetting).
   - Builds a sparse row-normalized homotypic peer operator A_peer that grants
     local spatial anchor neighbors (+local_bonus) priority while permitting
     high-confidence section-wide peers (cos >= global_rescue_cos) to rescue
     dispersed micro-structures (e.g. 5-7 cell minor leaf veins, crease pockets).
   - Pools raw counts and stabilized depth across effective peer count, filters
     to genotyped GeneBasisBank genes (r_g > 0) FIRST, applies Gamma-Poisson EB
     shrinkage + local expression-fraction gating, and extracts equal-cardinality
     Top-K L2-normalized spot vectors W_spot (corr(||W_s||_2, log10_UMI) ~ 0.00).
3. Micro-Domain Program Aggregation (`aggregate_domain_programs`):
   - Uses official cell-type/domain annotations when available, or fits per-chip
     unsupervised Ward clustering on homotypic-denoised unit embeddings (blind
     to genetics; never sharing factors across replicate chips).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch


@dataclass
class HomotypicSpatialResult:
    """Outputs of v2.5 Dual-Priority Homotypic Peer Spatial Specificity."""
    spot_weights: np.ndarray            # (N_valid_spot, G_out) float32 L2-unit Top-K weights
    global_gene_umi: np.ndarray         # (G_out,) float64 total raw UMI per output gene
    global_expr_frac: np.ndarray        # (G_out,) float64 fraction of valid spots expressing gene
    valid_spot_mask: np.ndarray         # (N_raw_spot,) bool
    kept_gene_indices: np.ndarray       # (G_out,) int64 column indices into input counts
    section_ids: np.ndarray             # (N_valid_spot,) int32 (0..K-1)
    coords: np.ndarray                  # (N_valid_spot, 2) float64
    raw_library_size: np.ndarray        # (N_valid_spot,) float64 (computed BEFORE gene filtering)
    stabilized_library_size: np.ndarray # (N_valid_spot,) float64 (storage-protein winsorized)
    pooled_library_size: np.ndarray     # (N_valid_spot,) float32 effective pooled UMI per spot
    peer_graph: sp.csr_matrix           # (N_valid_spot, N_valid_spot) float32 row-stochastic A_peer
    embedding: np.ndarray               # (N_valid_spot, n_pcs) float32 variance-preserving SVD
    n_expressed_genes: int = 0          # Number of genotyped genes with total UMI > 0
    resolved_top_k: int = 0             # Actual spot-level Top-K used
    _counts_geno: Optional[sp.csr_matrix] = None  # Sparse (N_valid_spot, G_out) for exact domain EB pooling
    _peer_scaled: Optional[sp.csr_matrix] = None  # Sparse (N_valid_spot, N_valid_spot) A_scaled
    _eb_alpha: float = 1.5
    _spot_chunk_size: int = 4096


@dataclass
class DomainProgramResult:
    """Outputs of Micro-Domain / Cell-Type Equal-Cardinality Program Aggregation."""
    domain_names: List[str]             # length M
    domain_labels: np.ndarray           # (N_valid_spot,) str per-spot assignment
    domain_gene_weights: np.ndarray     # (M, G_out) float32 L2-unit Top-K weights
    spot_domain_onehot: np.ndarray      # (N_valid_spot, M) float32 one-hot membership
    domain_sizes: np.ndarray            # (M,) int64 spot count per domain
    domain_raw_scores: Optional[np.ndarray] = None  # (M, G_out) float32 un-truncated mean EB specificity
    resolved_top_k: int = 0             # Actual domain-level Top-K applied


@dataclass
class JointDomainProgramResult:
    """Outputs of Equal-Chip Cross-Replicate Domain Fusion in Common Gene-Bank Space."""
    domain_names: List[str]             # length M
    domain_gene_weights: np.ndarray     # (M, G_bank) float32 single-truncation Top-K L2-unit weights
    domain_raw_scores: np.ndarray       # (M, G_bank) float32 un-truncated equal-chip fused scores
    global_gene_umi: np.ndarray         # (G_bank,) float64 depth-equalized equal-chip mean UMI
    global_expr_frac: np.ndarray        # (G_bank,) float64 equal-chip mean expression fraction
    n_replicates_per_domain: np.ndarray # (M,) int32 number of chips contributing to each domain
    replicate_cosine_mean: Dict[str, float]  # Cross-chip pairwise cosine mean per domain
    replicate_cosine_min: Dict[str, float]   # Cross-chip pairwise cosine min per domain
    n_expressed_genes: int              # Number of bank genes with joint UMI > 0
    resolved_top_k: int                 # Actual Top-K applied once after fusion


def resolve_top_k(
    n_expressed_genes: int,
    n_total_genes: int,
    top_k: Optional[int] = None,
    top_frac: float = 0.01,
    min_k: int = 60,
    max_k: int = 500,
) -> int:
    """
    Resolve ploidy- and genome-size-invariant Top-K gene count.

    When `top_k` is explicitly provided (integer), honors it directly (capped at `n_total_genes`).
    When `top_k` is None, scales proportionally to expressed genotyped transcriptome size
    (`top_frac * n_expressed_genes`) clipped to `[min_k, max_k]`, automatically adapting from
    diploid Arabidopsis (~150-180) and Rice (~250) to paleotetraploid Soybean (~350-400)
    and hexaploid Wheat (~480-500) without per-species hand-tuning.
    """
    n_tot = max(1, int(n_total_genes))
    if top_k is not None:
        return max(1, min(int(top_k), n_tot))
    base = int(n_expressed_genes) if int(n_expressed_genes) > 0 else n_tot
    k_prop = int(round(float(top_frac) * float(base)))
    k_clipped = max(int(min_k), min(int(max_k), k_prop))
    return max(1, min(k_clipped, n_tot))


def _top_k_l2_normalize_rows(raw_scores: np.ndarray, top_k: int) -> np.ndarray:
    """Apply a single equal-cardinality Top-K truncation and row-wise L2 unit normalization."""
    scores = np.asarray(raw_scores, dtype=np.float32)
    if scores.ndim == 1:
        scores = scores[None, :]
    n_rows, n_cols = scores.shape
    K = max(1, min(int(top_k), n_cols))
    out = np.zeros((n_rows, n_cols), dtype=np.float32)
    for r in range(n_rows):
        row = np.maximum(scores[r], 0.0)
        if K < n_cols:
            part = np.argpartition(-row, kth=K - 1)[:K]
        else:
            part = np.arange(n_cols, dtype=np.int64)
        vals = row[part]
        norm = float(np.linalg.norm(vals))
        if norm > 1e-8:
            out[r, part] = vals / norm
    return out


def split_connected_sections(
    coords: np.ndarray,
    max_radius: Optional[float] = None,
    radius_multiplier: float = 5.0,
    min_spots: int | str = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Partition spatial spots on a chip into independent biological sections and
    flag small detached tissue debris (< min_spots).

    Pass `min_spots="auto"` for adaptive small-slice safety (`min(300, max(25, 5% of spots))`),
    preventing small organs (e.g. 700-cell Arabidopsis leaf or 900-bin wheat spike primordium)
    from being discarded as debris while retaining the 300-spot threshold on large chips.
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) spatial coordinates, got {pts.shape}.")
    n_spots = pts.shape[0]
    if n_spots == 0:
        raise ValueError("Empty coordinate array.")

    if isinstance(min_spots, str):
        if min_spots.lower() != "auto":
            raise ValueError(f"Unsupported min_spots string '{min_spots}'; use int or 'auto'.")
        min_spots_eff = min(300, max(25, int(round(0.05 * n_spots))))
    else:
        min_spots_eff = int(min_spots)

    tree = cKDTree(pts)
    if max_radius is None:
        dists, _ = tree.query(pts, k=min(2, n_spots))
        step = float(np.median(dists[:, 1])) if n_spots > 1 else 1.0
        max_radius = max(step * radius_multiplier, 1e-6)

    pairs = tree.query_pairs(r=float(max_radius), output_type="ndarray")
    if len(pairs) == 0:
        adj = sp.csr_matrix((n_spots, n_spots), dtype=np.int8)
    else:
        data = np.ones(len(pairs) * 2, dtype=np.int8)
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        adj = sp.csr_matrix((data, (rows, cols)), shape=(n_spots, n_spots))

    n_comp, labels = connected_components(adj, directed=False)
    counts = np.bincount(labels, minlength=n_comp)
    keep_comps = [c for c in np.argsort(-counts) if counts[c] >= min_spots_eff]
    if not keep_comps:
        keep_comps = [int(np.argmax(counts))]

    section_ids = np.full(n_spots, -1, dtype=np.int32)
    for new_id, old_c in enumerate(keep_comps):
        section_ids[labels == old_c] = new_id
    return section_ids, section_ids >= 0


def _compute_stabilized_library_depth(
    sub_counts: sp.csr_matrix,
    raw_lib: np.ndarray,
    gene_totals: np.ndarray,
    storage_cap_quantile: float = 0.995,
) -> np.ndarray:
    """Winsorize top-0.5% monopolistic storage-protein counts in the library-depth denominator."""
    nonzero_totals = gene_totals[gene_totals > 0]
    if len(nonzero_totals) <= 20 or storage_cap_quantile >= 1.0:
        return raw_lib.copy()

    hyper_thresh = float(np.quantile(nonzero_totals, storage_cap_quantile))
    hyper_cols = np.flatnonzero(gene_totals > hyper_thresh)
    if len(hyper_cols) == 0:
        return raw_lib.copy()

    hyper_sub = sub_counts[:, hyper_cols].toarray().astype(np.float64)
    spot_cap = max(float(np.median(raw_lib)) * 0.05, 10.0)
    diff_pos = np.maximum(hyper_sub - spot_cap, 0.0)
    damped = np.where(hyper_sub > spot_cap, spot_cap + np.log1p(diff_pos), hyper_sub)
    return np.maximum(raw_lib - (hyper_sub.sum(axis=1) - damped.sum(axis=1)), 1.0)


def _compute_logcp10k_svd_embedding(
    sub_counts: sp.csr_matrix,
    stab_lib: np.ndarray,
    n_pcs: int = 20,
    max_hvg: int = 4000,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """
    100% deterministic GPU/CPU variance-preserving log1p(CP10K) top-k embedding via
    exact symmetric eigendecomposition (`torch.linalg.eigh`) with sign canonicalization.
    Eliminates stochastic projection drift from randomized `svd_lowrank`.
    """
    n_spots, n_genes = sub_counts.shape
    inv_lib = (1e4 / np.maximum(stab_lib, 1.0)).astype(np.float32)
    X_norm = sub_counts.astype(np.float32).multiply(inv_lib[:, None]).tocsr()
    X_norm.data = np.log1p(X_norm.data)

    mean_g = np.asarray(X_norm.mean(axis=0)).ravel()
    sq_g = np.asarray(X_norm.power(2).mean(axis=0)).ravel()
    var_g = np.maximum(sq_g - mean_g * mean_g, 0.0)
    k_hvg = min(int(max_hvg), n_genes)
    # Deterministic tie-breaking by column index using mergesort
    hvg_idx = np.argsort(-var_g, kind="mergesort")[:k_hvg]

    X_sub = X_norm[:, hvg_idx].toarray().astype(np.float32)
    X_t = torch.as_tensor(X_sub, dtype=torch.float32, device=device)
    X_t = X_t - X_t.mean(dim=0, keepdim=True)

    k_eff = min(int(n_pcs), X_t.shape[0] - 1, X_t.shape[1] - 1)
    if k_eff < 1:
        return np.zeros((n_spots, 1), dtype=np.float32)

    if X_t.shape[0] >= X_t.shape[1]:
        cov = (X_t.T @ X_t).to(torch.float64)
        cov = 0.5 * (cov + cov.T)
        _, evecs = torch.linalg.eigh(cov)
        V_k = evecs[:, -k_eff:].flip(dims=[1]).to(torch.float32)
        max_idx = torch.argmax(torch.abs(V_k), dim=0)
        signs = torch.sign(V_k[max_idx, torch.arange(k_eff, device=device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        V_k = V_k * signs.unsqueeze(0)
        emb_t = X_t @ V_k
    else:
        gram = (X_t @ X_t.T).to(torch.float64)
        gram = 0.5 * (gram + gram.T)
        evals, evecs = torch.linalg.eigh(gram)
        lam_k = evals[-k_eff:].flip(dims=[0]).clamp_min(0.0).to(torch.float32)
        U_k = evecs[:, -k_eff:].flip(dims=[1]).to(torch.float32)
        max_idx = torch.argmax(torch.abs(U_k), dim=0)
        signs = torch.sign(U_k[max_idx, torch.arange(k_eff, device=device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        U_k = U_k * signs.unsqueeze(0)
        emb_t = U_k * torch.sqrt(lam_k).unsqueeze(0)

    return emb_t.detach().cpu().numpy().astype(np.float32)


def _build_dual_priority_peer_graph(
    coords: np.ndarray,
    section_ids: np.ndarray,
    embedding: np.ndarray,
    k_anchor: int = 120,
    k_homo: int = 20,
    local_bonus: float = 0.12,
    global_rescue_cos: float = 0.45,
    chunk_size: int = 2048,
    device: torch.device = torch.device("cpu"),
) -> sp.csr_matrix:
    """
    Build row-stochastic dual-priority homotypic peer operator A_peer per connected section:
      - Spatial anchor window k_anchor receives +local_bonus ranking priority.
      - High-confidence section-wide peers (cos >= global_rescue_cos) remain eligible to
        rescue dispersed micro-structures (e.g. minor leaf veins, crease pockets).
      - Soft quadratic cosine weights above each spot's local median cosine suppress
        heterotypic cross-boundary bleed while self (weight >= 1.0) prevents starvation.
    """
    n_spots = coords.shape[0]
    emb_norm = embedding / np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-8)

    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    vals_list: List[np.ndarray] = []

    for sec in np.unique(section_ids):
        idx = np.flatnonzero(section_ids == sec)
        n_sec = len(idx)
        if n_sec <= 1:
            rows_list.append(idx)
            cols_list.append(idx)
            vals_list.append(np.ones(n_sec, dtype=np.float32))
            continue

        ka = min(int(k_anchor), n_sec)
        kh = min(int(k_homo), n_sec)
        tree = cKDTree(coords[idx])
        _, knn_local = tree.query(coords[idx], k=ka)
        if ka == 1:
            knn_local = knn_local[:, None]

        emb_sec_t = torch.as_tensor(emb_norm[idx], dtype=torch.float32, device=device)
        knn_t = torch.as_tensor(knn_local, dtype=torch.long, device=device)

        sec_cols = np.empty((n_sec, kh), dtype=np.int64)
        sec_vals = np.empty((n_sec, kh), dtype=np.float32)

        for b0 in range(0, n_sec, int(chunk_size)):
            b1 = min(n_sec, b0 + int(chunk_size))
            bsz = b1 - b0
            sims = emb_sec_t[b0:b1] @ emb_sec_t.T  # (bsz, n_sec)

            # Local spatial anchor mask and local median cosine floor
            knn_b = knn_t[b0:b1]  # (bsz, ka)
            local_sims = torch.gather(sims, 1, knn_b)
            med_local = torch.clamp(torch.median(local_sims, dim=1, keepdim=True).values, min=0.05)

            is_local = torch.zeros((bsz, n_sec), dtype=torch.bool, device=device)
            is_local.scatter_(1, knn_b, True)

            rank_score = torch.where(
                is_local,
                sims + float(local_bonus),
                torch.where(sims >= float(global_rescue_cos), sims, torch.full_like(sims, -2.0)),
            )
            _, top_idx = torch.topk(rank_score, k=kh, dim=1, largest=True, sorted=False)
            top_sims = torch.gather(sims, 1, top_idx)

            w_peer = torch.clamp(top_sims - med_local, min=0.0) ** 2
            self_ids = torch.arange(b0, b1, device=device, dtype=torch.long).unsqueeze(1)
            is_self = top_idx == self_ids
            w_peer = torch.where(is_self, torch.clamp(w_peer, min=1.0), w_peer)

            no_self = ~torch.any(is_self, dim=1)
            if bool(torch.any(no_self).item()):
                ns_rows = torch.nonzero(no_self, as_tuple=False).squeeze(1)
                top_idx[ns_rows, 0] = ns_rows + b0
                w_peer[ns_rows, 0] = 1.0

            w_peer = w_peer / torch.clamp(w_peer.sum(dim=1, keepdim=True), min=1e-8)
            sec_cols[b0:b1] = top_idx.cpu().numpy()
            sec_vals[b0:b1] = w_peer.cpu().numpy()

        rows_list.append(np.repeat(idx, kh))
        cols_list.append(idx[sec_cols.ravel()])
        vals_list.append(sec_vals.ravel())

    return sp.csr_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n_spots, n_spots),
        dtype=np.float32,
    )


def compute_homotypic_specificity(
    counts: sp.spmatrix | np.ndarray,
    coords: np.ndarray,
    genotyped_gene_mask: Optional[np.ndarray] = None,
    split_sections: bool = True,
    max_section_radius: Optional[float] = None,
    min_section_spots: int | str = 300,
    storage_cap_quantile: float = 0.995,
    k_anchor: int = 120,
    k_homo: int = 20,
    local_bonus: float = 0.12,
    global_rescue_cos: float = 0.45,
    n_pcs: int = 20,
    eb_alpha: float = 1.5,
    top_k: Optional[int] = None,
    top_frac: float = 0.01,
    min_k: int = 60,
    max_k: int = 500,
    spot_chunk_size: int = 4096,
    device: str | torch.device = "cuda",
) -> HomotypicSpatialResult:
    """
    Compute depth-decoupled, boundary-preserving, genotyped-first Top-K L2-unit
    spot gene specificity matrix W_spot (N_valid_spot x G_out).
    """
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    pts_all = np.asarray(coords, dtype=np.float64)
    C_all = counts.tocsr() if sp.issparse(counts) else sp.csr_matrix(np.asarray(counts, dtype=np.float32))
    n_raw_spots, n_raw_genes = C_all.shape

    raw_lib_all = np.asarray(C_all.sum(axis=1)).ravel().astype(np.float64)

    if split_sections:
        sec_all, valid_spot_mask = split_connected_sections(
            pts_all, max_radius=max_section_radius, min_spots=min_section_spots
        )
    else:
        sec_all = np.zeros(n_raw_spots, dtype=np.int32)
        valid_spot_mask = np.ones(n_raw_spots, dtype=bool)

    valid_spot_mask = valid_spot_mask & (raw_lib_all > 0)
    if not np.any(valid_spot_mask):
        raise ValueError("No valid spatial spots remaining after section & zero-UMI filtering.")

    pts = pts_all[valid_spot_mask]
    sec_ids = sec_all[valid_spot_mask]
    raw_lib = raw_lib_all[valid_spot_mask]
    sub_counts = C_all[valid_spot_mask].tocsr()
    gene_totals_valid = np.asarray(sub_counts.sum(axis=0)).ravel().astype(np.float64)

    stab_lib = _compute_stabilized_library_depth(
        sub_counts, raw_lib, gene_totals_valid, storage_cap_quantile=storage_cap_quantile
    )
    emb = _compute_logcp10k_svd_embedding(sub_counts, stab_lib, n_pcs=n_pcs, device=dev)
    A_peer = _build_dual_priority_peer_graph(
        coords=pts,
        section_ids=sec_ids,
        embedding=emb,
        k_anchor=k_anchor,
        k_homo=k_homo,
        local_bonus=local_bonus,
        global_rescue_cos=global_rescue_cos,
        device=dev,
    )

    # Scale row weights by effective peer count n_eff = 1 / sum(a_ij^2) so EB prior alpha_0 stays on UMI scale
    A_sq = A_peer.copy()
    A_sq.data = A_sq.data ** 2
    n_eff_peer = 1.0 / np.maximum(np.asarray(A_sq.sum(axis=1)).ravel().astype(np.float64), 1e-8)
    A_scaled = A_peer.multiply(n_eff_peer[:, None]).tocsr().astype(np.float32)

    if genotyped_gene_mask is not None:
        gmask = np.asarray(genotyped_gene_mask, dtype=bool)
        if len(gmask) != n_raw_genes:
            raise ValueError(f"genotyped_gene_mask length {len(gmask)} != n_raw_genes {n_raw_genes}.")
        kept_gene_indices = np.flatnonzero(gmask)
    else:
        kept_gene_indices = np.arange(n_raw_genes, dtype=np.int64)

    n_valid = pts.shape[0]
    n_out_genes = len(kept_gene_indices)
    if n_out_genes == 0:
        raise ValueError("Zero genes retained after genotyped_gene_mask alignment.")

    C_geno = sub_counts[:, kept_gene_indices].tocsr().astype(np.float32)
    C_geno_bin = (C_geno > 0).astype(np.float32)

    global_gene_umi = np.asarray(C_geno.sum(axis=0)).ravel().astype(np.float64)
    total_stab_umi = max(float(stab_lib.sum()), 1.0)
    p_global = (global_gene_umi / total_stab_umi).astype(np.float32)
    global_expr_frac = np.asarray(C_geno_bin.mean(axis=0)).ravel().astype(np.float64)
    ef_global_32 = global_expr_frac.astype(np.float32)

    pooled_lib = (A_scaled @ stab_lib.astype(np.float32)).astype(np.float32)
    n_expr_genes = int((global_gene_umi > 0).sum())
    K = resolve_top_k(
        n_expressed_genes=n_expr_genes,
        n_total_genes=n_out_genes,
        top_k=top_k,
        top_frac=top_frac,
        min_k=min_k,
        max_k=max_k,
    )
    alpha0 = np.float32(eb_alpha)

    # Chunked Top-K extraction bounds peak host RAM even for 25k spots x 45k genes
    W_spot = np.zeros((n_valid, n_out_genes), dtype=np.float32)
    for s0 in range(0, n_valid, int(spot_chunk_size)):
        s1 = min(n_valid, s0 + int(spot_chunk_size))
        C_blk = (A_scaled[s0:s1] @ C_geno).toarray().astype(np.float32)
        ef_blk = (A_peer[s0:s1] @ C_geno_bin).toarray().astype(np.float32)
        mu_blk = pooled_lib[s0:s1, None] * p_global[None, :]
        score_blk = np.log2((C_blk + alpha0) / (mu_blk + alpha0))
        score_blk = np.where((score_blk > 0.0) & (ef_blk > ef_global_32[None, :]), score_blk, 0.0)

        if K < n_out_genes:
            part_idx = np.argpartition(-score_blk, kth=K - 1, axis=1)[:, :K]
            rr = np.arange(s1 - s0)[:, None]
            vals = np.maximum(score_blk[rr, part_idx], 0.0)
            W_blk = np.zeros_like(score_blk, dtype=np.float32)
            W_blk[rr, part_idx] = vals
        else:
            W_blk = np.maximum(score_blk, 0.0)
        norms = np.linalg.norm(W_blk, axis=1, keepdims=True)
        W_spot[s0:s1] = W_blk / np.maximum(norms, 1e-8)

    return HomotypicSpatialResult(
        spot_weights=W_spot,
        global_gene_umi=global_gene_umi,
        global_expr_frac=global_expr_frac,
        valid_spot_mask=valid_spot_mask,
        kept_gene_indices=kept_gene_indices,
        section_ids=sec_ids,
        coords=pts,
        raw_library_size=raw_lib,
        stabilized_library_size=stab_lib,
        pooled_library_size=pooled_lib,
        peer_graph=A_peer,
        embedding=emb,
        n_expressed_genes=n_expr_genes,
        resolved_top_k=K,
        _counts_geno=C_geno,
        _peer_scaled=A_scaled,
        _eb_alpha=float(eb_alpha),
        _spot_chunk_size=int(spot_chunk_size),
    )


def aggregate_domain_programs(
    spatial_res: HomotypicSpatialResult,
    domain_labels: Optional[Sequence] = None,
    n_domains: int = 8,
    top_k: Optional[int] = None,
    top_frac: float = 0.01,
    min_k: int = 60,
    max_k: int = 500,
    min_domain_spots: int = 5,
    knn_connectivity: int = 15,
    from_untruncated: bool = True,
) -> DomainProgramResult:
    """
    Build equal-cardinality Top-K L2-unit micro-domain gene programs W_dom (M x G_out).

    Key mathematical fix (v2.5 — Single Domain-Level Truncation):
    - When `from_untruncated=True` (default) and sparse counts/peer operators are present on
      `spatial_res`, aggregates each domain's UN-TRUNCATED positive homotypic EB specificity
      scores first (streaming in chunks so peak RAM stays flat) and applies equal-cardinality
      Top-K truncation ONCE at the domain level (`TopK(E[S_spot])` instead of the biased
      double-truncated `TopK(E[TopK(S_spot)])`).
    - When `top_k=None`, scales K proportionally (`top_frac=1%` of expressed genotyped genes,
      clipped to `[min_k, max_k]`) for ploidy/genome-size invariance across plant species.
    """
    W_spot = spatial_res.spot_weights
    n_valid, n_genes = W_spot.shape

    if domain_labels is not None:
        raw_lab = np.asarray(domain_labels, dtype=str)
        if len(raw_lab) == len(spatial_res.valid_spot_mask):
            labels = raw_lab[spatial_res.valid_spot_mask]
        elif len(raw_lab) == n_valid:
            labels = raw_lab
        else:
            raise ValueError(
                f"domain_labels length {len(raw_lab)} matches neither raw ({len(spatial_res.valid_spot_mask)}) "
                f"nor valid ({n_valid}) spots."
            )
    else:
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.neighbors import kneighbors_graph

        emb_norm = spatial_res.embedding / np.maximum(
            np.linalg.norm(spatial_res.embedding, axis=1, keepdims=True), 1e-8
        )
        # Homotypic-denoised unit embedding: sharp at anatomical walls, immune to UMI magnitude
        emb_den = (spatial_res.peer_graph @ emb_norm).astype(np.float32)
        emb_den /= np.maximum(np.linalg.norm(emb_den, axis=1, keepdims=True), 1e-8)

        k_eff = min(int(knn_connectivity), max(2, n_valid - 1))
        conn = kneighbors_graph(emb_den, n_neighbors=k_eff, include_self=False)
        conn = 0.5 * (conn + conn.T)
        m_eff = min(int(n_domains), max(2, n_valid // max(min_domain_spots, 2)))
        clust = AgglomerativeClustering(n_clusters=m_eff, connectivity=conn, linkage="ward")
        codes = clust.fit_predict(emb_den)
        # Order clusters deterministically by size descending
        counts = np.bincount(codes, minlength=m_eff)
        order = np.argsort(-counts, kind="mergesort")
        remap = np.empty(m_eff, dtype=np.int32)
        remap[order] = np.arange(m_eff, dtype=np.int32)
        labels = np.array([f"D{c}" for c in remap[codes]], dtype=str)

    uniq, cnts = np.unique(labels, return_counts=True)
    keep_doms = [str(u) for u, c in zip(uniq, cnts) if int(c) >= int(min_domain_spots)]
    if not keep_doms:
        keep_doms = [str(u) for u in uniq]

    m_dom = len(keep_doms)
    onehot = np.zeros((n_valid, m_dom), dtype=np.float32)
    dom_sizes = np.zeros(m_dom, dtype=np.int64)
    for di, dname in enumerate(keep_doms):
        mask = labels == dname
        onehot[mask, di] = 1.0
        dom_sizes[di] = int(mask.sum())

    if from_untruncated and spatial_res._counts_geno is not None and spatial_res._peer_scaled is not None:
        C_geno = spatial_res._counts_geno
        C_geno_bin = (C_geno > 0).astype(np.float32)
        A_peer = spatial_res.peer_graph
        A_scaled = spatial_res._peer_scaled
        total_stab_umi = max(float(spatial_res.stabilized_library_size.sum()), 1.0)
        p_global = (spatial_res.global_gene_umi / total_stab_umi).astype(np.float32)
        ef_global_32 = spatial_res.global_expr_frac.astype(np.float32)
        pooled_lib = spatial_res.pooled_library_size
        alpha0 = np.float32(spatial_res._eb_alpha)
        chunk = int(spatial_res._spot_chunk_size)

        dom_sum = np.zeros((m_dom, n_genes), dtype=np.float64)
        for s0 in range(0, n_valid, chunk):
            s1 = min(n_valid, s0 + chunk)
            C_blk = (A_scaled[s0:s1] @ C_geno).toarray().astype(np.float32)
            ef_blk = (A_peer[s0:s1] @ C_geno_bin).toarray().astype(np.float32)
            mu_blk = pooled_lib[s0:s1, None] * p_global[None, :]
            score_blk = np.log2((C_blk + alpha0) / (mu_blk + alpha0))
            score_blk = np.where((score_blk > 0.0) & (ef_blk > ef_global_32[None, :]), score_blk, 0.0)
            dom_sum += (onehot[s0:s1].T @ score_blk).astype(np.float64)
        W_dom_raw = (dom_sum / np.maximum(dom_sizes[:, None], 1.0)).astype(np.float32)
    else:
        W_dom_raw = ((onehot.T @ W_spot) / np.maximum(dom_sizes[:, None], 1.0)).astype(np.float32)

    n_expr = spatial_res.n_expressed_genes or int((spatial_res.global_gene_umi > 0).sum())
    K = resolve_top_k(
        n_expressed_genes=n_expr,
        n_total_genes=n_genes,
        top_k=top_k,
        top_frac=top_frac,
        min_k=min_k,
        max_k=max_k,
    )
    W_dom = _top_k_l2_normalize_rows(W_dom_raw, top_k=K)

    return DomainProgramResult(
        domain_names=keep_doms,
        domain_labels=labels,
        domain_gene_weights=W_dom,
        spot_domain_onehot=onehot,
        domain_sizes=dom_sizes,
        domain_raw_scores=W_dom_raw,
        resolved_top_k=K,
    )


def fuse_replicate_domain_programs(
    replicate_domain_names: Sequence[Sequence[str]],
    replicate_raw_scores_bank: Sequence[np.ndarray],
    replicate_umi_bank: Sequence[np.ndarray],
    replicate_ef_bank: Sequence[np.ndarray],
    canonical_domains: Optional[Sequence[str]] = None,
    top_k: Optional[int] = None,
    top_frac: float = 0.01,
    min_k: int = 60,
    max_k: int = 500,
    target_total_umi: float = 1e7,
) -> JointDomainProgramResult:
    """
    Fuse aligned un-truncated domain specificity programs across C replicate slices
    of the same organ in common GeneBasisBank space with strict equal-chip weighting.

    - Within each chip c, each domain vector h_{c,m} is L2-normalized before averaging
      across chips so larger-spot-count chips never dominate sibling replicates.
    - Applies ONE single equal-cardinality Top-K truncation after fusion.
    - Constructs depth-equalized equal-chip baseline covariates (`global_gene_umi`,
      `global_expr_frac`) for competitive gene-score residualization in DualREMLScoreEngine.
    """
    n_rep = len(replicate_raw_scores_bank)
    if n_rep == 0:
        raise ValueError("replicate_raw_scores_bank cannot be empty.")
    if not (len(replicate_domain_names) == len(replicate_umi_bank) == len(replicate_ef_bank) == n_rep):
        raise ValueError("All replicate input sequences must have equal length.")

    g_bank = int(np.asarray(replicate_raw_scores_bank[0]).shape[1])
    if canonical_domains is None:
        seen = []
        for names in replicate_domain_names:
            for nm in names:
                s = str(nm)
                if s not in seen:
                    seen.append(s)
        dom_order = seen
    else:
        dom_order = [str(d) for d in canonical_domains]

    m_dom = len(dom_order)
    fused_raw = np.zeros((m_dom, g_bank), dtype=np.float32)
    n_rep_dom = np.zeros(m_dom, dtype=np.int32)
    cos_mean: Dict[str, float] = {}
    cos_min: Dict[str, float] = {}

    # Pre-index domain name -> row per replicate
    rep_maps = [
        {str(nm): i for i, nm in enumerate(names)}
        for names in replicate_domain_names
    ]

    for di, dname in enumerate(dom_order):
        unit_vecs: List[np.ndarray] = []
        for c in range(n_rep):
            row_i = rep_maps[c].get(dname)
            if row_i is None:
                continue
            v = np.maximum(np.asarray(replicate_raw_scores_bank[c][row_i], dtype=np.float64), 0.0)
            nv = float(np.linalg.norm(v))
            if nv > 1e-8:
                unit_vecs.append(v / nv)
        n_rep_dom[di] = len(unit_vecs)
        if unit_vecs:
            fused_raw[di] = np.mean(unit_vecs, axis=0).astype(np.float32)
            if len(unit_vecs) >= 2:
                V = np.vstack(unit_vecs)
                gram = V @ V.T
                iu = np.triu_indices(len(unit_vecs), k=1)
                pair_cos = gram[iu]
                cos_mean[dname] = float(np.mean(pair_cos))
                cos_min[dname] = float(np.min(pair_cos))
            else:
                cos_mean[dname] = float("nan")
                cos_min[dname] = float("nan")
        else:
            cos_mean[dname] = float("nan")
            cos_min[dname] = float("nan")

    # Depth-equalized equal-chip baseline expression covariates
    umi_scaled_list = []
    ef_list = []
    for c in range(n_rep):
        u_c = np.maximum(np.asarray(replicate_umi_bank[c], dtype=np.float64), 0.0)
        tot_c = float(u_c.sum())
        if tot_c > 0.0:
            umi_scaled_list.append(u_c * (float(target_total_umi) / tot_c))
        else:
            umi_scaled_list.append(np.zeros(g_bank, dtype=np.float64))
        ef_list.append(np.clip(np.asarray(replicate_ef_bank[c], dtype=np.float64), 0.0, 1.0))

    umi_joint = np.mean(umi_scaled_list, axis=0)
    ef_joint = np.mean(ef_list, axis=0)
    n_expr_joint = int((umi_joint > 0.0).sum())

    K = resolve_top_k(
        n_expressed_genes=n_expr_joint,
        n_total_genes=g_bank,
        top_k=top_k,
        top_frac=top_frac,
        min_k=min_k,
        max_k=max_k,
    )
    W_joint = _top_k_l2_normalize_rows(fused_raw, top_k=K)

    return JointDomainProgramResult(
        domain_names=dom_order,
        domain_gene_weights=W_joint,
        domain_raw_scores=fused_raw,
        global_gene_umi=umi_joint,
        global_expr_frac=ef_joint,
        n_replicates_per_domain=n_rep_dom,
        replicate_cosine_mean=cos_mean,
        replicate_cosine_min=cos_min,
        n_expressed_genes=n_expr_joint,
        resolved_top_k=K,
    )


def build_multiscale_domain_weights(
    domain_raw_scores: np.ndarray,
    n_expressed_genes: int,
    top_fracs: Sequence[float] = (0.005, 0.01, 0.02),
    min_k: int = 60,
    max_k: int = 500,
) -> Tuple[np.ndarray, List[int]]:
    """
    Build a stacked multi-scale domain weight matrix `(S * M, G)` across a fixed
    species-agnostic transcriptome proportion grid (default 0.5%, 1%, 2%) for
    simultaneous Westfall-Young permutation-calibrated multi-scale inference.
    """
    raw = np.asarray(domain_raw_scores, dtype=np.float32)
    if raw.ndim == 1:
        raw = raw[None, :]
    n_cols = raw.shape[1]
    k_list: List[int] = []
    blocks: List[np.ndarray] = []
    for frac in top_fracs:
        k_s = resolve_top_k(
            n_expressed_genes=n_expressed_genes,
            n_total_genes=n_cols,
            top_k=None,
            top_frac=float(frac),
            min_k=min_k,
            max_k=max_k,
        )
        k_list.append(k_s)
        blocks.append(_top_k_l2_normalize_rows(raw, top_k=k_s))
    return np.vstack(blocks), k_list
