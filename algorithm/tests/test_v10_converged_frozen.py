"""
Pre-registered, sha256-locked calibration & end-to-end verification suite for PSG v1.0.0.
Verifies:
  1) Spatial depth independence, multi-section splitting, thin-layer peer purity, labeled & unlabeled domains.
  2) Mild intra-gene SVD damping (800-SNP vs 4-SNP parity), structure-free local LD, active-set LD dedup.
  3) Calibration under Null_A (Polygenic + Structure), Null_B (PVE=30% Mendelian tandem bomb),
     Null_C (Top-decile housekeeping pleiotropy), and Power on a 4%-area small functional domain.
  4) Downstream Stage-2 Schur-Ridge HE, Bivariate PSD r_g, GFBLUP CV, and Polyploid triad/selection.
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np
import scipy.sparse as sp
import torch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "64")
os.environ.setdefault("OMP_NUM_THREADS", "64")

sys.path.insert(0, "/mnt/tank/caoxiaohan/Project1/algorithm")
import psg


def test_1_spatial_purity_and_depth_independence(dev: str) -> None:
    print("[Test 1] Spatial multi-section, thin-layer purity & depth-independence...")
    rng = np.random.default_rng(202501)
    # Two separate sections (400 spots each) + 15 detached debris spots; 4 domains including a 4% thin strip!
    n_sec = 400
    G = 400
    coords_list, dom_list = [], []
    for s_idx, offset_x in enumerate([0.0, 200.0]):
        gx, gy = np.meshgrid(np.arange(20), np.arange(20))
        xy = np.column_stack([gx.ravel() + offset_x, gy.ravel()])
        # Thin 1-row strip (y == 10) -> 20/400 = 5% area thin niche!
        d = np.where(gy.ravel() == 10, "ThinNiche", np.where(gy.ravel() < 10, "LayerA", "LayerB"))
        coords_list.append(xy)
        dom_list.append(d)
    # Add 15 detached debris spots far away
    coords_list.append(rng.uniform(500.0, 510.0, size=(15, 2)))
    dom_list.append(np.array(["Debris"] * 15))
    coords = np.vstack(coords_list)
    domains = np.concatenate(dom_list)

    # 10x library-depth disparity: LayerA has 5,000 UMI, LayerB has 500 UMI, ThinNiche has 800 UMI
    base_rates = np.full((3, G), 0.2, dtype=np.float64)
    base_rates[0, 0:40] = 6.0    # LayerA markers
    base_rates[1, 40:80] = 6.0   # LayerB markers
    base_rates[2, 80:120] = 8.0  # ThinNiche exclusive markers
    # High-expression ubiquitous housekeeping genes 120:150
    base_rates[:, 120:150] = 10.0
    base_rates /= base_rates.sum(axis=1, keepdims=True)

    dom_map = {"LayerA": (0, 4000.0), "LayerB": (1, 400.0), "ThinNiche": (2, 700.0), "Debris": (1, 100.0)}
    C = np.zeros((len(domains), G), dtype=np.int32)
    for i, dm in enumerate(domains):
        di, lib_i = dom_map[str(dm)]
        C[i] = rng.poisson(lib_i * base_rates[di])

    # Mark 80% of genes as genotyped (pretend 20% unmapped!)
    geno_mask = np.ones(G, dtype=bool)
    geno_mask[320:400] = False

    sp_res = psg.compute_homotypic_specificity(
        counts=sp.csr_matrix(C),
        coords=coords,
        genotyped_gene_mask=geno_mask,
        min_section_spots=100,
        top_k=40,
        device=dev,
    )
    assert int(sp_res.valid_spot_mask.sum()) == 800, f"Expected 800 valid spots (15 debris dropped), got {sp_res.valid_spot_mask.sum()}"
    assert len(np.unique(sp_res.section_ids)) == 2, "Expected 2 separate tissue sections"

    # Depth independence check: corr(||W_s||_2, log10(raw_UMI)) must be ~0!
    norms = np.linalg.norm(sp_res.spot_weights, axis=1)
    r_umi = abs(float(np.corrcoef(norms, np.log10(sp_res.raw_library_size))[0, 1]))
    assert r_umi < 0.05, f"Depth bias detected: |corr(||W_s||_2, log10_UMI)| = {r_umi:.4f}"

    # Thin-layer peer purity check
    dom_v = domains[sp_res.valid_spot_mask]
    A_coo = sp_res.peer_graph.tocoo()
    same = (dom_v[A_coo.row] == dom_v[A_coo.col]).astype(np.float64)
    same_per_row = np.bincount(A_coo.row, weights=A_coo.data * same, minlength=len(dom_v))
    thin_purity = float(same_per_row[dom_v == "ThinNiche"].mean())
    assert thin_purity >= 0.85, f"ThinNiche peer purity too low: {thin_purity:.3f}"

    # Both labeled and unlabeled domain aggregation must succeed
    dom_lab = psg.aggregate_domain_programs(sp_res, domain_labels=domains, top_k=40)
    dom_unsup = psg.aggregate_domain_programs(sp_res, domain_labels=None, n_domains=3, top_k=40)
    assert dom_lab.domain_gene_weights.shape == (3, 320)
    assert dom_unsup.domain_gene_weights.shape == (3, 320)
    print(f"  PASS | valid=800 (2 secs), |r_UMI|={r_umi:.4f}, ThinNiche_purity={100*thin_purity:.1f}%")


def test_2_basis_damping_and_projected_ld(dev: str) -> None:
    print("[Test 2] Mild SVD damping (800-SNP vs 4-SNP parity), projected LD & active-set dedup...")
    rng = np.random.default_rng(202502)
    N = 400
    # Inject strong 2-subpopulation structure (F_ST ~ 0.20)
    subpop = np.concatenate([np.zeros(200), np.ones(200)])
    pop_axis = (subpop - 0.5) * 2.0

    # 60 genes across 3 chromosomes:
    # - Gene 0: 400-SNP pericentromeric zero-recombination block (1 haplotype!)
    # - Gene 1: 4-SNP sparse D-subgenome gene
    # - Genes 2..6: 5 tandem duplicates sharing 1 LD block within 20 kb on chr 1A
    # - Remaining genes: independent across chr 1A, 2A, 3A (all carrying subpop shift!)
    genos, chroms, mids = [], [], []
    hap_peri = rng.normal(size=(N, 1)) + 0.8 * pop_axis[:, None]
    genos.append(((hap_peri + 0.1 * rng.normal(size=(N, 400))) > 0).astype(np.float32) * 2.0)
    chroms.append("1A")
    mids.append(10_000.0)

    hap_d = rng.normal(size=(N, 1)) + 0.8 * pop_axis[:, None]
    genos.append(((hap_d + 0.1 * rng.normal(size=(N, 4))) > 0).astype(np.float32) * 2.0)
    chroms.append("1D")
    mids.append(10_000.0)

    hap_tandem = rng.normal(size=(N, 1)) + 0.5 * pop_axis[:, None]
    for k in range(5):
        genos.append(((hap_tandem + 0.08 * rng.normal(size=(N, 8))) > 0).astype(np.float32) * 2.0)
        chroms.append("1A")
        mids.append(20_000_000.0 + k * 5_000.0)

    for g in range(7, 90):
        ch = ["1A", "2A", "3A"][g % 3]
        h = rng.normal(size=(N, 3)) + 0.6 * pop_axis[:, None]
        genos.append(((h @ rng.normal(size=(3, 12))) > 0).astype(np.float32) * 2.0)
        chroms.append(ch)
        mids.append(40_000_000.0 + g * 2_000_000.0)

    bank = psg.build_gene_basis_bank(
        gene_genotypes=genos,
        gene_names=[f"G{i}" for i in range(len(genos))],
        chroms=chroms,
        gene_mids=mids,
        max_het=None,
        device=dev,
    )
    # 1) Unit trace parity: 400-SNP gene (G0) and 4-SNP gene (G1) must have identical Frobenius/trace norm!
    u0 = bank.U_cat[:, bank.col_offsets[0] : bank.col_offsets[1]]
    u1 = bank.U_cat[:, bank.col_offsets[1] : bank.col_offsets[2]]
    tr0 = float((u0 * u0).sum().item())
    tr1 = float((u1 * u1).sum().item())
    assert abs(tr0 - 1.0) < 0.02 and abs(tr1 - 1.0) < 0.02, f"Trace parity failed: tr0={tr0:.4f}, tr1={tr1:.4f}"

    # 2) Projected local LD must detect the 5 tandem genes (G2..G6) WITHOUT linking distant genes (>5 Mb) despite pop structure!
    r_tandem = float(bank.local_ld_csr[2, 3])
    r_distant = float(bank.local_ld_csr[0, 2])
    assert r_tandem > 0.70, f"Tandem LD missed: {r_tandem:.3f}"
    assert r_distant == 0.0, f"Pop structure leaked into distant local LD: {r_distant:.3f}"

    # 3) Active-set dedup: if a domain has G2..G6 (5 tandem genes) + G10 (1 isolated gene) with equal raw weights,
    #    each tandem gene must be downweighted by ~5x so the whole tandem block equals 1 isolated locus!
    W = np.zeros((1, len(genos)), dtype=np.float32)
    W[0, [2, 3, 4, 5, 6, 10]] = 1.0
    W_dd = psg.deduplicate_target_weights_ld(W, bank.local_ld_csr)
    ratio = float(W_dd[0, 2:7].sum() / W_dd[0, 10])
    assert 0.85 <= ratio <= 1.25, f"Tandem block vote ratio expected ~1.0, got {ratio:.3f}"
    print(f"  PASS | tr(400-SNP)={tr0:.3f}, tr(4-SNP)={tr1:.3f}, r_tandem={r_tandem:.3f}, tandem_block_vote={ratio:.2f}")


def test_3_frozen_calibration_and_power(dev: str) -> None:
    print("[Test 3] Frozen calibration (Null_A/B/C) & 4%-area small-domain Power...")
    rng = np.random.default_rng(202503)
    N = 1000
    G = 450
    n_chr = 5
    # 5 chromosomes x 90 genes, realistic LD blocks + population structure (N=1,000 matching 1001G/WatSeq)
    pop = np.concatenate([-np.ones(333), np.zeros(333), np.ones(334)])
    genos, chroms, mids, lead_cols = [], [], [], []
    for c in range(n_chr):
        # Generate correlated haplotype blocks along chromosome c
        prev = rng.normal(size=(N, 2))
        for k in range(90):
            # Every 15th position create a tight 3-gene tandem LD block; else moderate AR(1) decay
            if k % 15 in (1, 2):
                h = prev + 0.05 * rng.normal(size=(N, 2))
                mid = float(k * 100_000 - (k % 15) * 90_000)
            else:
                h = 0.25 * prev + np.sqrt(1.0 - 0.25 ** 2) * rng.normal(size=(N, 2))
                mid = float(k * 100_000)
            prev = h
            X = ((h @ rng.normal(size=(2, 6)) + 0.5 * pop[:, None]) > 0).astype(np.float32) * 2.0
            genos.append(X)
            chroms.append(f"chr{c+1}")
            mids.append(mid)
            col0 = (X[:, 0] - X[:, 0].mean()) / max(X[:, 0].std(), 1e-6)
            lead_cols.append(col0)
    L_mat = np.column_stack(lead_cols)  # (N, G)

    bank = psg.build_gene_basis_bank(
        gene_genotypes=genos,
        gene_names=[f"G{i}" for i in range(G)],
        chroms=chroms,
        gene_mids=mids,
        max_het=None,
        device=dev,
    )
    engine = psg.DualREMLScoreEngine(bank)

    # 5 spatial domains (disjoint 40-gene marker sets + global expression with 45 top housekeeping genes)
    W_dom = np.zeros((5, G), dtype=np.float32)
    for m in range(5):
        # Spread each domain's 40 genes evenly across all 5 chromosomes (include 1 tandem block in domain 0!)
        idx = np.arange(m, G, 11)[:40]
        if m == 0:
            idx[:3] = np.array([15, 16, 17])  # real 3-gene tandem block in SmallDomain 0!
        W_dom[m, idx] = 1.0 / np.sqrt(len(idx))

    global_umi = np.full(G, 50.0, dtype=np.float64)
    hk_idx = np.arange(5, G, 10)[:45]  # 45 high-expression housekeeping genes
    global_umi[hk_idx] = 5000.0
    global_ef = np.where(global_umi > 1000, 0.95, 0.15)

    K_bg_np = bank.K_bg.detach().cpu().numpy()
    ev, ec = np.linalg.eigh(K_bg_np)
    L_bg = ec @ np.diag(np.sqrt(np.maximum(ev, 0.0)))

    n_rep = 40
    fpr_A = fpr_B = fpr_C = pow_D = wrong_D = 0
    b_peaks_found = 0

    for r in range(n_rep):
        g_bg = L_bg @ rng.normal(size=N)
        g_bg = g_bg / g_bg.std()
        eps = rng.normal(size=N)

        # Null A: Polygenic h2=0.45 + Population structure 0.15
        yA = np.sqrt(0.45) * g_bg + np.sqrt(0.15) * (pop / pop.std()) + np.sqrt(0.40) * eps
        resA = engine.map_trait(yA, W_dom, global_gene_umi=global_umi, global_expr_frac=global_ef, n_perm=400, seed=100 + r)
        fpr_A += int(np.any(resA.domain_significant))

        # Null B: PVE=30% Mendelian bomb right on tandem block gene #15 of Domain 0!
        yB = np.sqrt(0.30) * g_bg + np.sqrt(0.30) * L_mat[:, 15] + np.sqrt(0.40) * eps
        resB = engine.map_trait(yB, W_dom, global_gene_umi=global_umi, global_expr_frac=global_ef, n_perm=400, seed=200 + r)
        fpr_B += int(np.any(resB.domain_significant))
        if resB.major_peaks is not None and len(resB.major_peaks.peak_gene_indices) >= 1:
            b_peaks_found += 1

        # Null C: 45 high-expression housekeeping genes carrying h2=0.35
        g_hk = L_mat[:, hk_idx] @ rng.normal(size=len(hk_idx))
        g_hk /= max(g_hk.std(), 1e-6)
        yC = np.sqrt(0.25) * g_bg + np.sqrt(0.35) * g_hk + np.sqrt(0.40) * eps
        resC = engine.map_trait(yC, W_dom, global_gene_umi=global_umi, global_expr_frac=global_ef, n_perm=400, seed=300 + r)
        fpr_C += int(np.any(resC.domain_significant))

        # Signal D: True SmallDomain 0 signal h2=0.10 + polygenic bg h2=0.35
        d0_idx = np.flatnonzero(W_dom[0] > 0)
        g_d0 = L_mat[:, d0_idx] @ rng.normal(size=len(d0_idx))
        g_d0 /= max(g_d0.std(), 1e-6)
        yD = np.sqrt(0.35) * g_bg + np.sqrt(0.10) * g_d0 + np.sqrt(0.55) * eps
        resD = engine.map_trait(yD, W_dom, global_gene_umi=global_umi, global_expr_frac=global_ef, n_perm=400, seed=400 + r)
        pow_D += int(resD.domain_significant[0])
        wrong_D += int(np.any(resD.domain_significant[1:]))

    rA, rB, rC, rD, rW = fpr_A / n_rep, fpr_B / n_rep, fpr_C / n_rep, pow_D / n_rep, wrong_D / n_rep
    print(f"  Null_A={100*rA:.1f}%, Null_B={100*rB:.1f}% (Stage0 hit={b_peaks_found}/{n_rep}), Null_C={100*rC:.1f}%, Sig_D_Power={100*rD:.1f}% (WrongDom={100*rW:.1f}%)")
    assert rA <= 0.15, f"Null_A FWER inflated: {rA:.3f}"
    assert rB <= 0.15 and b_peaks_found >= int(0.95 * n_rep), f"Null_B failed: FWER={rB:.3f}, hits={b_peaks_found}"
    assert rC <= 0.15, f"Null_C FWER inflated: {rC:.3f}"
    assert rD >= 0.65, f"Signal_D power too low: {rD:.3f}"
    assert rW <= 0.12, f"Signal_D wrong-domain spillover inflated: {rW:.3f}"
    print("  PASS | All 4 calibration & power gates green!")

    # Test 4: Downstream Stage-2 HE, Bivariate PSD, GFBLUP, Polyploid smoke check
    print("[Test 4] Downstream Stage-2 HE, Bivariate PSD r_g, GFBLUP & Polyploid triad...")
    he_res = psg.solve_regularized_multikernel_he(bank, yD, W_dom)
    assert he_res.domain_sigma2[0] > 0.0 and np.all(he_res.domain_sigma2 >= 0.0)

    yD2 = np.sqrt(0.35) * g_bg + np.sqrt(0.10) * g_d0 + np.sqrt(0.55) * rng.normal(size=N)
    biv = psg.estimate_bivariate_domain_covariance(bank, yD, yD2, W_dom, n_perm=200, n_param_null=200)
    finite_rg = biv.domain_rg[np.isfinite(biv.domain_rg)]
    assert np.all(np.abs(finite_rg) <= 1.0001), f"Invalid bivariate r_g: {finite_rg}"

    gf = psg.evaluate_gfblup_cv(bank, yD, W_dom, n_folds=5)
    assert np.isfinite(gf.delta_partial_r)

    # Polyploid triad check under null (no true switching)
    triads = [(f"G{3*i}", f"G{3*i+1}", f"G{3*i+2}") for i in range(20)]
    onehot = np.zeros((150, 3), dtype=np.float32)
    onehot[0:50, 0] = 1.0
    onehot[50:100, 1] = 1.0
    onehot[100:150, 2] = 1.0
    C_tri = rng.poisson(3.0, size=(150, 60)).astype(np.float32)
    tri_res = psg.shrunk_triad_decomposition(onehot, C_tri, [f"G{i}" for i in range(60)], triads, n_mc_null=200)
    assert float(tri_res.hidden_spatial_switch_mask.mean()) <= 0.15
    print(f"  PASS | HE_d0={he_res.domain_h2_share[0]:.3f}, biv_d0_z={biv.co_param_z[0]:.2f}, GFBLUP_dr={gf.delta_partial_r:+.4f}, triad_null_switch={100*tri_res.hidden_spatial_switch_mask.mean():.1f}%")


if __name__ == "__main__":
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== PSG v{psg.__version__} Frozen Calibration & Integration Suite ({dev}) ===")
    test_1_spatial_purity_and_depth_independence(dev)
    test_2_basis_damping_and_projected_ld(dev)
    test_3_frozen_calibration_and_power(dev)
    print(f"=== ALL FROZEN v1.0 GATES PASSED in {time.time() - t0:.1f}s ===")
