"""
Verification suite for PSG v2.0.0 universal spatial-side fixes:
  A) 100% deterministic `eigh` embedding & clustering on both n >= p and n < p shapes.
  B) Elimination of double Top-K clipping bias (un-truncated domain EB pooling).
  C) Ploidy / transcriptome-size-invariant `resolve_top_k`.
  D) Adaptive `min_spots="auto"` small-slice section safety.
  E) Equal-chip cross-replicate fusion (`fuse_replicate_domain_programs`) & joint covariates.
  F) Simultaneous permutation-calibrated `map_trait_multiscale` & Stage-0 `project_major_peaks_to_domains`.
"""
from __future__ import annotations

import os
import sys
import numpy as np
import scipy.sparse as sp
import torch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")

sys.path.insert(0, "/mnt/tank/caoxiaohan/Project1/algorithm")
import psg


def test_a_deterministic_eigh(dev: str) -> None:
    print("[Test A] 100% deterministic eigh embedding & clustering (both n >= p and n < p)...")
    rng = np.random.default_rng(101)
    for tag, n_spots, n_genes in [("tall_n_lt_p", 180, 500), ("wide_n_gt_p", 600, 250)]:
        gx, gy = np.meshgrid(np.arange(int(np.sqrt(n_spots)) + 1), np.arange(int(np.sqrt(n_spots)) + 1))
        coords = np.column_stack([gx.ravel(), gy.ravel()])[:n_spots].astype(np.float64)
        rates = np.full((3, n_genes), 0.2, dtype=np.float64)
        rates[0, 0:40] = 5.0
        rates[1, 40:80] = 5.0
        rates[2, 80:120] = 5.0
        rates /= rates.sum(axis=1, keepdims=True)
        doms = np.arange(n_spots) % 3
        C = np.vstack([rng.poisson(800.0 * rates[d]) for d in doms]).astype(np.float32)
        C_csr = sp.csr_matrix(C)

        r1 = psg.compute_homotypic_specificity(C_csr, coords, split_sections=False, top_k=60, device=dev)
        r2 = psg.compute_homotypic_specificity(C_csr, coords, split_sections=False, top_k=60, device=dev)
        max_diff = float(np.max(np.abs(r1.embedding - r2.embedding)))
        assert max_diff < 1e-5, f"{tag}: embedding non-deterministic, max_diff={max_diff}"

        d1 = psg.aggregate_domain_programs(r1, domain_labels=None, n_domains=3, top_k=60)
        d2 = psg.aggregate_domain_programs(r2, domain_labels=None, n_domains=3, top_k=60)
        assert np.array_equal(d1.domain_labels, d2.domain_labels), f"{tag}: cluster labels drifted!"
        assert np.allclose(d1.domain_gene_weights, d2.domain_gene_weights, atol=1e-6), f"{tag}: weights drifted!"
        print(f"  PASS {tag} | max_emb_diff={max_diff:.2e}, exact cluster & weight match")


def test_b_single_domain_truncation_rescues_moderate_markers(dev: str) -> None:
    print("[Test B] Single domain-level truncation rescues moderate markers lost to double K=60 clipping...")
    rng = np.random.default_rng(202)
    n_spots = 600
    G = 1200
    gx, gy = np.meshgrid(np.arange(30), np.arange(20))
    coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    # 150-spot Niche (y < 5), 450-spot Background (y >= 5)
    labels = np.where(gy.ravel() < 5, "Niche", "Background")

    # Background baseline rate
    r_bg = np.full(G, 1.0, dtype=np.float64)
    # Niche: 75 very strong dominant markers (0..74, 30x enriched -> saturate spot Top-60!)
    #      + 85 genuine moderate niche markers (75..159, 4x enriched -> clipped at spot Top-60!)
    r_ni = np.full(G, 1.0, dtype=np.float64)
    r_ni[0:75] = 30.0
    r_ni[75:160] = 4.0
    r_bg /= r_bg.sum()
    r_ni /= r_ni.sum()

    C = np.zeros((n_spots, G), dtype=np.int32)
    for i, lb in enumerate(labels):
        C[i] = rng.poisson(2500.0 * (r_ni if lb == "Niche" else r_bg))

    # Spot-level top_k=60 clips out moderate markers #75..#159 at spot level
    sp_res = psg.compute_homotypic_specificity(
        sp.csr_matrix(C), coords, split_sections=False, top_k=60, device=dev
    )
    dom_new = psg.aggregate_domain_programs(sp_res, domain_labels=labels, top_k=160, from_untruncated=True)
    dom_old = psg.aggregate_domain_programs(sp_res, domain_labels=labels, top_k=160, from_untruncated=False)

    ni_idx = dom_new.domain_names.index("Niche")
    rec_new = int((dom_new.domain_gene_weights[ni_idx, 75:160] > 0).sum())
    rec_old = int((dom_old.domain_gene_weights[ni_idx, 75:160] > 0).sum())
    w_share_new = float((dom_new.domain_gene_weights[ni_idx, 75:160] ** 2).sum())
    w_share_old = float((dom_old.domain_gene_weights[ni_idx, 75:160] ** 2).sum())
    assert rec_new >= 80, f"Un-truncated domain aggregation should rescue >=80/85 moderate markers, got {rec_new}"
    assert rec_new > rec_old and w_share_new > w_share_old * 2.0, (
        f"Expected single-truncation ({rec_new}/85, share={w_share_new:.3f}) >> double-truncation "
        f"({rec_old}/85, share={w_share_old:.3f})"
    )
    assert dom_new.domain_raw_scores is not None and dom_new.domain_raw_scores.shape == (2, G)
    print(
        f"  PASS | moderate niche markers: single-truncation={rec_new}/85 (L2^2={w_share_new:.3f}) "
        f"vs double-truncation={rec_old}/85 (L2^2={w_share_old:.3f})"
    )


def test_c_proportional_top_k() -> None:
    print("[Test C] Ploidy / genome-size-invariant proportional resolve_top_k...")
    assert psg.resolve_top_k(16000, 27000, top_k=None, top_frac=0.01) == 160
    assert psg.resolve_top_k(26000, 38000, top_k=None, top_frac=0.01) == 260
    assert psg.resolve_top_k(38000, 56000, top_k=None, top_frac=0.01) == 380
    assert psg.resolve_top_k(55000, 105000, top_k=None, top_frac=0.01) == 500
    assert psg.resolve_top_k(1200, 2000, top_k=None, top_frac=0.01, min_k=60) == 60
    assert psg.resolve_top_k(55000, 105000, top_k=40) == 40
    print("  PASS | Arabidopsis=160, Rice=260, Soybean=380, Wheat=500, explicit override honored")


def test_d_auto_min_spots() -> None:
    print("[Test D] Adaptive min_spots='auto' small-slice section safety...")
    rng = np.random.default_rng(404)
    # Two small spike-like sections of 220 spots each + 10 detached debris spots (total 450)
    gx, gy = np.meshgrid(np.arange(15), np.arange(15))
    s1 = np.column_stack([gx.ravel(), gy.ravel()])[:220].astype(np.float64)
    s2 = s1 + np.array([[100.0, 0.0]])
    debris = rng.uniform(400.0, 405.0, size=(10, 2))
    coords = np.vstack([s1, s2, debris])

    sec_auto, mask_auto = psg.split_connected_sections(coords, min_spots="auto")
    assert int(mask_auto.sum()) == 440, f"Expected 440 valid spots (both 220-spot sections kept), got {mask_auto.sum()}"
    assert len(np.unique(sec_auto[mask_auto])) == 2, "Expected both small sections preserved under 'auto'"
    print("  PASS | min_spots='auto' preserved both 220-spot sections & dropped 10-spot debris")


def test_e_equal_chip_replicate_fusion() -> None:
    print("[Test E] Equal-chip cross-replicate domain fusion & depth-equalized covariates...")
    G_bank = 300
    # Chip 1 has 10x raw score magnitude & 10x total UMI, plus lacks Embryo; Chip 2 has Embryo
    raw1 = np.zeros((2, G_bank), dtype=np.float32)
    raw1[0, 0:80] = 20.0   # Aleurone (huge scale 20x!)
    raw1[1, 100:180] = 20.0  # Endosperm
    umi1 = np.full(G_bank, 1000.0, dtype=np.float64)
    umi1[0] = 50000.0
    ef1 = np.full(G_bank, 0.4, dtype=np.float64)

    raw2 = np.zeros((3, G_bank), dtype=np.float32)
    raw2[0, 0:80] = 1.0    # Aleurone (small scale 1x, same direction -> cos = 1.0!)
    raw2[0, 80:90] = 1.0   # Slight chip2-specific tail
    raw2[1, 100:180] = 1.0
    raw2[2, 200:260] = 2.0  # Embryo only on chip2
    umi2 = np.full(G_bank, 100.0, dtype=np.float64)
    umi2[1] = 5000.0
    ef2 = np.full(G_bank, 0.2, dtype=np.float64)

    joint = psg.fuse_replicate_domain_programs(
        replicate_domain_names=[["Aleurone", "Endosperm"], ["Aleurone", "Endosperm", "Embryo"]],
        replicate_raw_scores_bank=[raw1, raw2],
        replicate_umi_bank=[umi1, umi2],
        replicate_ef_bank=[ef1, ef2],
        canonical_domains=["Aleurone", "Endosperm", "Embryo"],
        top_k=60,
        target_total_umi=1e7,
    )
    assert joint.domain_gene_weights.shape == (3, G_bank)
    assert list(joint.n_replicates_per_domain) == [2, 2, 1]
    assert abs(joint.replicate_cosine_mean["Endosperm"] - 1.0) < 1e-5
    assert 0.90 < joint.replicate_cosine_mean["Aleurone"] < 1.0
    assert np.isnan(joint.replicate_cosine_mean["Embryo"])
    # Depth-equalized UMI: chip1[0] and chip2[1] had identical relative share -> must be equal in umi_joint!
    assert abs(joint.global_gene_umi[0] - joint.global_gene_umi[1]) / joint.global_gene_umi[0] < 1e-6
    assert abs(float(joint.global_expr_frac.mean()) - 0.3) < 1e-6
    row_norms = np.linalg.norm(joint.domain_gene_weights, axis=1)
    assert np.allclose(row_norms, 1.0, atol=1e-5)
    print(f"  PASS | Endosperm_cos={joint.replicate_cosine_mean['Endosperm']:.4f}, Aleurone_cos={joint.replicate_cosine_mean['Aleurone']:.4f}, equal-chip UMI parity exact")


def test_f_multiscale_and_stage0_projection(dev: str) -> None:
    print("[Test F] Permutation-calibrated map_trait_multiscale & un-truncated Stage-0 projection...")
    rng = np.random.default_rng(606)
    N = 500
    G = 300
    genos, chroms, mids, lead_cols = [], [], [], []
    for c in range(5):
        for k in range(60):
            X = (rng.normal(size=(N, 4)) > 0).astype(np.float32) * 2.0
            genos.append(X)
            chroms.append(f"chr{c+1}")
            mids.append(float(k * 200_000))
            col0 = (X[:, 0] - X[:, 0].mean()) / max(X[:, 0].std(), 1e-6)
            lead_cols.append(col0)
    L_mat = np.column_stack(lead_cols)
    bank = psg.build_gene_basis_bank(genos, [f"G{i}" for i in range(G)], chroms, mids, max_het=None, device=dev)
    engine = psg.DualREMLScoreEngine(bank)

    # 3 domains with un-truncated raw scores; gene 75 is moderate-specificity in Dom0 (outside Top-60!)
    raw_dom = np.zeros((3, G), dtype=np.float32)
    dom0_genes = np.arange(0, G, 4)  # 75 genes
    raw_dom[0, dom0_genes] = np.linspace(5.0, 1.0, len(dom0_genes))
    raw_dom[0, 75] = 0.8  # moderate specificity in Dom0 (rank 76, outside Top-60!)
    raw_dom[1, np.arange(1, G, 4)] = 3.0
    raw_dom[2, np.arange(2, G, 4)] = 3.0
    umi = np.full(G, 100.0, dtype=np.float64)
    ef = np.full(G, 0.25, dtype=np.float64)

    # Use gene 75's exact top basis column so it is an unmistakable Mendelian peak (PVE=35%, |Z| > 10)
    u75 = bank.U_cat[:, bank.col_offsets[75]].detach().cpu().numpy()
    u75 = (u75 - u75.mean()) / max(u75.std(), 1e-6)
    g_dom0 = L_mat[:, dom0_genes[:40]] @ rng.normal(size=40)
    g_dom0 /= g_dom0.std()
    y = np.sqrt(0.35) * u75 + np.sqrt(0.25) * g_dom0 + np.sqrt(0.40) * rng.normal(size=N)

    ms_res = engine.map_trait_multiscale(
        y=y,
        domain_raw_scores=raw_dom,
        global_gene_umi=umi,
        global_expr_frac=ef,
        top_fracs=(0.15, 0.25, 0.35),
        min_k=20,
        max_k=120,
        n_perm=400,
        seed=42,
    )
    assert ms_res.scale_domain_z.shape == (3, 3)
    assert ms_res.domain_significant[0], f"Dom0 should be significant in multiscale test, p_fwer={ms_res.domain_p_fwer}"
    assert ms_res.major_peaks is not None and 75 in ms_res.major_peaks.peak_gene_indices, (
        f"Expected gene 75 in Stage-0 major peaks, got {ms_res.major_peaks}"
    )

    proj = psg.project_major_peaks_to_domains(
        ms_res.major_peaks, raw_dom, ["Dom0", "Dom1", "Dom2"], global_gene_umi=umi
    )
    i75 = list(proj.peak_gene_indices).index(75)
    assert proj.peak_top_domain[i75] == "Dom0", f"Expected peak G75 -> Dom0, got {proj.peak_top_domain[i75]}"
    assert proj.peak_domain_percentiles[i75, 0] > 70.0

    # Verify multiscale null calibration does not falsely trigger on pure noise trait
    y_null = rng.normal(size=N)
    ms_null = engine.map_trait_multiscale(
        y=y_null,
        domain_raw_scores=raw_dom,
        global_gene_umi=umi,
        global_expr_frac=ef,
        top_fracs=(0.15, 0.25, 0.35),
        min_k=20,
        max_k=120,
        n_perm=400,
        seed=99,
    )
    assert not np.any(ms_null.domain_significant), f"Null trait falsely significant: {ms_null.domain_p_fwer}"
    print(
        f"  PASS | Dom0 multiscale Z_max={ms_res.domain_z_max[0]:.2f} (pFWER={ms_res.domain_p_fwer[0]:.4f}), "
        f"Stage-0 G75 -> {proj.peak_top_domain[i75]} (pct={proj.peak_domain_percentiles[i75, 0]:.1f}%), "
        f"Null min_pFWER={ms_null.domain_p_fwer.min():.3f}"
    )


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== PSG v{psg.__version__} Spatial & Multiscale Fix Verification (device={dev}) ===")
    test_a_deterministic_eigh(dev)
    test_b_single_domain_truncation_rescues_moderate_markers(dev)
    test_c_proportional_top_k()
    test_d_auto_min_spots()
    test_e_equal_chip_replicate_fusion()
    test_f_multiscale_and_stage0_projection(dev)
    print("=== ALL 6 NEW v2.0.0 TESTS PASSED ===")


if __name__ == "__main__":
    main()
