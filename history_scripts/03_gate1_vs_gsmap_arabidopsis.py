"""
Gate 1 Head-to-Head Blind Benchmark: PSG v1.0 vs Native GCTA fastGWA + gsMap 2.0
===============================================================================
Real genotypes: Arabidopsis 1001g_qc (N = 1,049 lines, 452,966 SNPs, Chr 1..5)
Real spatial slices:
  - leaf_S1-1_benchmark.h5ad (643 cells, 6 domains incl. rare dispersed Vascular_cell 4.5%)
  - curio_seed_benchmark.h5ad (5,509 spots, 6 domains incl. thin Seed coat 11.3% & Stele 14.0%)

Exact apples-to-apples design:
  - Identical +-10 kb cis gene windows (TAIR10) for both PSG v1.0 and gsMap 2.0.
  - Identical 40 blind phenotypes (10 Null_A Polygenic+Struct, 10 Null_B Mendelian PVE=30% Bomb,
    10 Sig_Vascular h2=0.10, 10 Sig_SeedCoat h2=0.10) defined strictly from raw domain counts
    (independent of both PSG peer pooling and gsMap GNN).
  - Exact 6-domain FWER < 0.05 comparison (PSG Westfall-Young Dom-FWER vs gsMap Bonferroni Cauchy
    p_cauchy < 0.05/6, plus nominal p_cauchy < 0.05 diagnostic).
"""
from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "64")
os.environ.setdefault("OMP_NUM_THREADS", "64")

sys.path.insert(0, "/mnt/tank/caoxiaohan/Project1/algorithm")
import psg

OUT = Path("/mnt/tank/caoxiaohan/Project1/results/gate1_vs_gsmap")
TMP = OUT / "tmp"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP)

PY_BIN = "/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/envs/gsmap2_cu13/bin/python"
GCTA_BIN = "/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/envs/bio_cli/bin/gcta64"
PLINK_ROOT = Path("/mnt/tank/caoxiaohan/Project1/data/arabidopsis/processed/plink")
GTF_PATH = Path("/mnt/tank/caoxiaohan/Project1/data/arabidopsis/Arabidopsis_thaliana.TAIR10.63.gtf.gz")
LEAF_H5AD = Path("/mnt/tank/caoxiaohan/Project1/data/arabidopsis/processed/h5ad/leaf_S1-1_benchmark.h5ad")
SEED_H5AD = Path("/mnt/tank/caoxiaohan/Project1/data/arabidopsis/processed/h5ad/curio_seed_benchmark.h5ad")


def run_gsmap_cmd(args: list[str], log_path: Path) -> float:
    t0 = time.time()
    code = (
        "import sys; sys.argv = ['gsmap'] + "
        + repr(args)
        + "; from gsMap.cli import app; app()"
    )
    env = os.environ.copy()
    env["TMPDIR"] = str(TMP)
    env["JAX_PLATFORMS"] = "cuda"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    with open(log_path, "w") as lf:
        proc = subprocess.run([PY_BIN, "-c", code], stdout=lf, stderr=subprocess.STDOUT, env=env)
    if proc.returncode != 0:
        tail = log_path.read_text(errors="replace")[-1500:]
        raise RuntimeError(f"gsmap {' '.join(args[:2])} failed (rc={proc.returncode}):\n{tail}")
    return time.time() - t0


def main() -> None:
    t_all = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Gate 1 Benchmark: PSG v{psg.__version__} vs Native gsMap 2.0 ({dev}) ===", flush=True)

    # 1. Load real slices & parse TAIR10 GTF
    leaf = ad.read_h5ad(str(LEAF_H5AD))
    seed_ad = ad.read_h5ad(str(SEED_H5AD))
    union_genes = set(leaf.var_names) | set(seed_ad.var_names)

    rows = []
    with gzip.open(GTF_PATH, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) >= 9 and p[2] == "gene" and p[0] in {"1", "2", "3", "4", "5"}:
                m = re.search(r'gene_id "([^"]+)"', p[8])
                if m and m.group(1) in union_genes:
                    rows.append((m.group(1), p[0], int(p[3]), int(p[4]), p[6]))
    gdf = pd.DataFrame(rows, columns=["gene", "chr", "start", "end", "strand"])
    gdf["chr_i"] = gdf["chr"].astype(int)
    gdf = gdf.sort_values(["chr_i", "start"]).drop_duplicates("gene").reset_index(drop=True)
    print(f"TAIR10 expressed genes across Chr 1-5: {len(gdf)}", flush=True)

    # Write TAIR10 BED for gsMap ldscore-weight-matrix (6-col BED: chr start end gene score strand)
    bed_path = OUT / "tair10_genes.bed"
    gdf[["chr", "start", "end", "gene"]].assign(score=1.0, strand=gdf["strand"]).to_csv(
        bed_path, sep="\t", header=False, index=False
    )

    # 2. Load real 1001g_qc per-chromosome beds and build PSG GeneBasisBank ONCE
    t_psg_prep = time.time()
    chr_beds = {str(c): psg.PlinkBed(PLINK_ROOT / f"1001g_qc.{c}") for c in [1, 2, 3, 4, 5]}
    fam = chr_beds["1"].fam
    N = len(fam)

    # Build per-chromosome background GRMs for exact MLMA-LOCO (thinned to ~30k background SNPs)
    K_global, chr_K_bg, chr_m = psg.per_chrom_background_grms_from_beds(chr_beds, min_maf=0.05, device=dev)

    # Build +-10 kb cis gene windows (exact match to gsMap --feature-window-size 10000)
    win_tbl = psg.GeneWindowTable(
        gene=gdf["gene"].to_numpy(),
        chrom=gdf["chr"].to_numpy(),
        start=np.maximum(gdf["start"].to_numpy() - 10_000, 1),
        end=gdf["end"].to_numpy() + 10_000,
        gene_length=np.maximum(gdf["end"].to_numpy() - gdf["start"].to_numpy(), 100),
    )
    lazy_g = psg.LazyGeneWindows(chr_beds, win_tbl, max_snps=500)
    mids = 0.5 * (gdf["start"].to_numpy() + gdf["end"].to_numpy())
    bank = psg.build_gene_basis_bank(
        gene_genotypes=lazy_g,
        gene_names=win_tbl.gene.tolist(),
        chroms=win_tbl.chrom.tolist(),
        gene_mids=mids,
        gene_lengths=win_tbl.gene_length,
        K_bg=K_global,
        chr_K_bg=chr_K_bg,
        chr_bg_weights=chr_m,
        max_het=0.05,
        device=dev,
    )
    engine = psg.DualREMLScoreEngine(bank)
    t_psg_bank = time.time() - t_psg_prep
    print(f"Built full Arabidopsis PSG GeneBasisBank: G={len(bank.gene_names)} ({int((bank.effective_ranks>0).sum())} active) in {t_psg_bank:.1f}s", flush=True)

    # 3. Compute PSG v1.0 Spatial Representations ONCE for Leaf S1-1 & Curio Seed
    def prep_psg_slice(adata: ad.AnnData, min_sec: int = 50):
        mask_g, bank_dst = psg.build_genotyped_gene_alignment(
            adata.var_names, bank.gene_names, bank.effective_ranks
        )
        sp_res = psg.compute_homotypic_specificity(
            counts=adata.X,
            coords=np.asarray(adata.obsm["spatial"], dtype=np.float64),
            genotyped_gene_mask=mask_g,
            min_section_spots=min_sec,
            top_k=60,
            device=dev,
        )
        dom_res = psg.aggregate_domain_programs(sp_res, domain_labels=adata.obs["domain"].astype(str).to_numpy(), top_k=60)
        G_b = len(bank.gene_names)
        W_dom_b = psg.scatter_aligned_matrix_to_bank(dom_res.domain_gene_weights, bank_dst, G_b)
        W_spot_b = psg.scatter_aligned_matrix_to_bank(sp_res.spot_weights, bank_dst, G_b)
        umi_b = psg.scatter_aligned_matrix_to_bank(sp_res.global_gene_umi, bank_dst, G_b).astype(np.float64)
        ef_b = psg.scatter_aligned_matrix_to_bank(sp_res.global_expr_frac, bank_dst, G_b).astype(np.float64)
        return dom_res, W_dom_b, W_spot_b, umi_b, ef_b

    t_sp = time.time()
    leaf_dom_res, W_leaf_dom, W_leaf_spot, umi_leaf, ef_leaf = prep_psg_slice(leaf, min_sec=50)
    seed_dom_res, W_seed_dom, W_seed_spot, umi_seed, ef_seed = prep_psg_slice(seed_ad, min_sec=100)
    t_psg_spatial = time.time() - t_sp
    print(f"Computed PSG v1.0 spatial representations for Leaf & Seed in {t_psg_spatial:.1f}s", flush=True)

    # 4. Generate 40 Shared Blind Semi-Synthetic Phenotypes (independent of both PSG & gsMap embeddings!)
    #    Causal genes selected purely by raw domain count enrichment among active bank genes
    bank_idx_map = {g: i for i, g in enumerate(bank.gene_names) if bank.effective_ranks[i] > 0}

    def raw_top_domain_bank_genes(adata: ad.AnnData, target_domain: str, k_genes: int = 45) -> list[int]:
        X_raw = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
        dm = adata.obs["domain"].astype(str).to_numpy() == target_domain
        c_d = X_raw[dm].sum(0)
        p_bg = X_raw.sum(0) / max(float(X_raw.sum()), 1.0)
        mu_d = float(X_raw[dm].sum()) * p_bg
        # Proper Gamma-Poisson fold-enrichment (alpha0=2.0 UMI) -> strictly excludes 0-UMI silent genes!
        fc = (c_d + 2.0) / (mu_d + 2.0)
        out = []
        for col in np.argsort(-fc):
            if c_d[col] < 5:
                continue
            gn = str(adata.var_names[col])
            if gn in bank_idx_map:
                out.append(bank_idx_map[gn])
                if len(out) >= k_genes:
                    break
        return out

    vasc_causal_g = raw_top_domain_bank_genes(leaf, "Vascular_cell", k_genes=45)
    coat_causal_g = raw_top_domain_bank_genes(seed_ad, "Seed coat", k_genes=45)

    # Extract 1 representative real standardized SNP from each causal gene & Mendelian bomb gene
    def get_gene_real_snp(g_idx: int) -> np.ndarray:
        Xg = lazy_g[g_idx]
        cm = np.nanmean(Xg, axis=0)
        nm = np.isnan(Xg)
        Xg = np.where(nm, cm[None, :], Xg)
        maf = np.minimum(cm / 2.0, 1.0 - cm / 2.0)
        sd = Xg.std(axis=0)
        valid = np.flatnonzero((maf >= 0.05) & (sd > 1e-5))
        col = valid[len(valid) // 2] if len(valid) > 0 else int(np.argmax(sd))
        x = (Xg[:, col] - cm[col]) / max(sd[col], 1e-6)
        return x.astype(np.float64)

    X_vasc_causal = np.column_stack([get_gene_real_snp(g) for g in vasc_causal_g])
    X_coat_causal = np.column_stack([get_gene_real_snp(g) for g in coat_causal_g])
    # Place Mendelian bomb directly on the #1 highest-specificity Vascular gene AND #1 Seed coat gene!
    x_bomb_vasc = get_gene_real_snp(vasc_causal_g[0])
    x_bomb_coat = get_gene_real_snp(coat_causal_g[0])

    # Precompute Cholesky of K_global and top 3 PCs for realistic polygenic + structure simulation
    ev_k, ec_k = np.linalg.eigh(bank.K_bg.detach().cpu().numpy())
    L_bg = ec_k @ np.diag(np.sqrt(np.maximum(ev_k, 0.0)))
    pcs3 = bank.top_pcs[:, -3:]

    rng = np.random.default_rng(20261218)
    phenos: dict[str, np.ndarray] = {}
    n_rep = 10

    for r in range(n_rep):
        def make_bg():
            g = L_bg @ rng.normal(size=N)
            g /= g.std()
            st = pcs3 @ rng.normal(size=3)
            st /= st.std()
            return g, st

        # 1) Null_A (Polygenic h2=0.45 + Pop Structure 0.15)
        g, st = make_bg()
        phenos[f"NullA_{r:02d}"] = np.sqrt(0.45) * g + np.sqrt(0.15) * st + np.sqrt(0.40) * rng.normal(size=N)

        # 2) Null_B_Leaf (Mendelian PVE=30% bomb on top Vascular gene) & Null_B_Seed (on top Seed coat gene)
        g, st = make_bg()
        sgn = 1.0 if rng.random() > 0.5 else -1.0
        phenos[f"NullB_Leaf_{r:02d}"] = np.sqrt(0.30) * g + np.sqrt(0.10) * st + np.sqrt(0.30) * sgn * x_bomb_vasc + np.sqrt(0.30) * rng.normal(size=N)
        g, st = make_bg()
        sgn = 1.0 if rng.random() > 0.5 else -1.0
        phenos[f"NullB_Seed_{r:02d}"] = np.sqrt(0.30) * g + np.sqrt(0.10) * st + np.sqrt(0.30) * sgn * x_bomb_coat + np.sqrt(0.30) * rng.normal(size=N)

        # 3) Sig_Vascular (4.5% rare dispersed Vascular_cell, h2=0.10 + bg=0.35 + struct=0.05)
        g, st = make_bg()
        gv = X_vasc_causal @ rng.normal(size=X_vasc_causal.shape[1])
        gv /= gv.std()
        phenos[f"SigVasc_{r:02d}"] = np.sqrt(0.35) * g + np.sqrt(0.05) * st + np.sqrt(0.10) * gv + np.sqrt(0.50) * rng.normal(size=N)

        # 4) Sig_SeedCoat (11.3% thin Seed coat, h2=0.10 + bg=0.35 + struct=0.05)
        g, st = make_bg()
        gc = X_coat_causal @ rng.normal(size=X_coat_causal.shape[1])
        gc /= gc.std()
        phenos[f"SigCoat_{r:02d}"] = np.sqrt(0.35) * g + np.sqrt(0.05) * st + np.sqrt(0.10) * gc + np.sqrt(0.50) * rng.normal(size=N)

    # Write phenotype files for GCTA
    pheno_dir = OUT / "phenos"
    pheno_dir.mkdir(exist_ok=True)
    for tname, yv in phenos.items():
        pd.DataFrame({"FID": fam["fid"], "IID": fam["iid"], "Y": yv}).to_csv(
            pheno_dir / f"{tname}.phen", sep="\t", header=False, index=False
        )

    # 5. RUN TRACK A: PSG v1.0 on all 50 traits (30 Leaf + 30 Seed, NullA shared)
    t_psg_map = time.time()
    psg_leaf_res, psg_seed_res = {}, {}
    leaf_traits = [f"NullA_{r:02d}" for r in range(n_rep)] + [f"NullB_Leaf_{r:02d}" for r in range(n_rep)] + [f"SigVasc_{r:02d}" for r in range(n_rep)]
    seed_traits = [f"NullA_{r:02d}" for r in range(n_rep)] + [f"NullB_Seed_{r:02d}" for r in range(n_rep)] + [f"SigCoat_{r:02d}" for r in range(n_rep)]

    for ti, tname in enumerate(leaf_traits):
        psg_leaf_res[tname] = engine.map_trait(
            phenos[tname], W_leaf_dom, spot_weights=W_leaf_spot,
            global_gene_umi=umi_leaf, global_expr_frac=ef_leaf, n_perm=1000, seed=1000 + ti
        )
    for ti, tname in enumerate(seed_traits):
        psg_seed_res[tname] = engine.map_trait(
            phenos[tname], W_seed_dom, spot_weights=W_seed_spot,
            global_gene_umi=umi_seed, global_expr_frac=ef_seed, n_perm=1000, seed=2000 + ti
        )
    t_psg_infer = time.time() - t_psg_map
    print(f"[TRACK A] PSG v1.0 mapped all 60 trait-slice pairs in {t_psg_infer:.1f}s (bank={t_psg_bank:.1f}s, spatial={t_psg_spatial:.1f}s)", flush=True)

    # 6. RUN TRACK B: GCTA fastGWA-mlm + Native gsMap 2.0 on the EXACT SAME phenotypes!
    t_gs_start = time.time()
    gcta_dir = OUT / "gcta"
    gcta_dir.mkdir(exist_ok=True)
    bfile_all = str(PLINK_ROOT / "1001g_qc")

    # 6a. Build GRM, sparse GRM & 10 PCs via GCTA ONCE
    if not (gcta_dir / "1001g_sp.grm.sp").exists():
        subprocess.run([GCTA_BIN, "--bfile", bfile_all, "--make-grm", "--thread-num", "32", "--out", str(gcta_dir / "1001g")], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([GCTA_BIN, "--grm", str(gcta_dir / "1001g"), "--make-bK-sparse", "0.05", "--thread-num", "32", "--out", str(gcta_dir / "1001g_sp")], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([GCTA_BIN, "--grm", str(gcta_dir / "1001g"), "--pca", "10", "--thread-num", "32", "--out", str(gcta_dir / "1001g_pca")], check=True, stdout=subprocess.DEVNULL)

    # 6b. Run fastGWA-mlm across all 50 unique phenotypes in parallel (4 workers x 8 threads = 32 threads)
    sumstats_dir = OUT / "sumstats"
    sumstats_dir.mkdir(exist_ok=True)

    def run_fastgwa(tname: str) -> str:
        ss_out = sumstats_dir / f"{tname}.sumstats.gz"
        if ss_out.exists():
            return tname
        pref = gcta_dir / f"gwas_{tname}"
        cmd = [
            GCTA_BIN, "--bfile", bfile_all, "--grm-sparse", str(gcta_dir / "1001g_sp"),
            "--fastGWA-mlm", "--pheno", str(pheno_dir / f"{tname}.phen"),
            "--qcovar", str(gcta_dir / "1001g_pca.eigenvec"),
            "--thread-num", "8", "--out", str(pref),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        df = pd.read_csv(f"{pref}.fastGWA", sep="\t", usecols=["SNP", "A1", "A2", "N", "BETA", "SE"])
        df = df.dropna()
        df["Z"] = df["BETA"] / np.maximum(df["SE"], 1e-12)
        df[["SNP", "A1", "A2", "Z", "N"]].to_csv(ss_out, sep="\t", index=False, compression="gzip")
        Path(f"{pref}.fastGWA").unlink(missing_ok=True)
        return tname

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_fastgwa, list(phenos.keys())))
    t_fastgwa = time.time() - t_gs_start
    print(f"[TRACK B] GCTA fastGWA-mlm finished all 50 GWAS in {t_fastgwa:.1f}s", flush=True)

    # 6c. Prepare per-chromosome HM3-style tag SNP lists (evenly thinned ~100k SNPs across Chr 1..5)
    hm3_dir = OUT / "hm3_snps"
    hm3_dir.mkdir(exist_ok=True)
    for c in [1, 2, 3, 4, 5]:
        bim_c = chr_beds[str(c)].bim
        step = max(1, len(bim_c) // 20000)
        bim_c["snp"].iloc[::step].to_csv(hm3_dir / f"hm.{c}.snp", header=False, index=False)

    # 6d. Build native gsMap 2.0 LD-score weight matrix + w_ld ONCE
    gs_ld_dir = OUT / "gsmap_ld"
    gs_ld_dir.mkdir(exist_ok=True)
    w_ld_dir = gs_ld_dir / "w_ld"
    w_ld_dir.mkdir(exist_ok=True)
    ld_h5ad = gs_ld_dir / "tair10_ldweights.h5ad"
    t_gs_ld = 0.0
    if not ld_h5ad.exists():
        t_gs_ld = run_gsmap_cmd(
            [
                "ldscore-weight-matrix",
                "--bfile-root", str(PLINK_ROOT / "1001g_qc.{chr}"),
                "--hm3-snp-dir", str(hm3_dir),
                "--output-dir", str(gs_ld_dir),
                "--output-filename", "tair10_ldweights",
                "--mapping-type", "bed",
                "--mapping-file", str(bed_path),
                "--feature-window-size", "10000",
                "--ld-wind", "100",
                "--ld-unit", "KB",
                "--chromosomes", "1,2,3,4,5",
                "--no-exclude-mhc-from-regression",
                "--calculate-w-ld",
                "--w-ld-dir", str(w_ld_dir),
            ],
            OUT / "gsmap_ldscore.log",
        )
    print(f"[TRACK B] gsMap 2.0 ldscore-weight-matrix completed in {t_gs_ld:.1f}s", flush=True)

    # 6e. Write sumstats YAML configs & run native gsMap 2.0 quick-mode (--stop-step cauchy) on Leaf & Seed!
    def run_gsmap_slice(proj_name: str, h5ad_path: Path, trait_list: list[str]) -> tuple[pd.DataFrame, float]:
        (OUT / "gsmap_work").mkdir(parents=True, exist_ok=True)
        cfg_yaml = OUT / f"sumstats_{proj_name}.yaml"
        lines = [f"{tn}: {sumstats_dir / f'{tn}.sumstats.gz'}" for tn in trait_list]
        cfg_yaml.write_text("\n".join(lines) + "\n")
        # Clear stale spatial_ldsc & cauchy_combination outputs so updated traits are never skipped!
        import shutil
        proj_dir = OUT / "gsmap_work" / proj_name
        for sub in ("spatial_ldsc", "cauchy_combination"):
            if (proj_dir / sub).exists():
                shutil.rmtree(proj_dir / sub)
        start_step = "spatial_ldsc" if (proj_dir / "latent2gene").exists() else "find_latent"
        dt = run_gsmap_cmd(
            [
                "quick-mode",
                "--workdir", str(OUT / "gsmap_work"),
                "--project-name", proj_name,
                "--dataset-type", "spatial2D",
                "--h5ad-path", str(h5ad_path),
                "--data-layer", "X",
                "--annotation", "domain",
                "--snp-gene-weight-adata-path", str(ld_h5ad),
                "--w-ld-dir", str(w_ld_dir),
                "--sumstats-config-file", str(cfg_yaml),
                "--use-gpu",
                "--start-step", start_step,
                "--stop-step", "cauchy",
            ],
            OUT / f"gsmap_{proj_name}.log",
        )
        # Locate cauchy output CSV
        c_dir = OUT / "gsmap_work" / proj_name / "cauchy_combination"
        dfs = []
        for f in sorted(c_dir.glob("*.csv*")):
            dfs.append(pd.read_csv(f))
        if not dfs:
            for f in sorted(c_dir.rglob("*.parquet")):
                dfs.append(pd.read_parquet(f))
        return pd.concat(dfs, ignore_index=True), dt

    df_gs_leaf, t_gs_leaf = run_gsmap_slice("leaf_bench", LEAF_H5AD, leaf_traits)
    df_gs_seed, t_gs_seed = run_gsmap_slice("seed_bench", SEED_H5AD, seed_traits)
    print(f"[TRACK B] Native gsMap 2.0 finished Leaf ({t_gs_leaf:.1f}s) & Seed ({t_gs_seed:.1f}s)", flush=True)

    # 7. Summarize Head-to-Head Comparison Table
    def summarize_group(
        psg_dict: dict[str, psg.DualScoreResult],
        dom_names: list[str],
        gs_df: pd.DataFrame,
        traits: list[str],
        target_dom: str | None = None,
    ) -> dict:
        n_dom = len(dom_names)
        bonf_cut = 0.05 / n_dom
        psg_any = psg_tgt = psg_wrong = 0
        gs_bonf_any = gs_bonf_tgt = gs_bonf_wrong = 0
        gs_nom_any = gs_nom_tgt = 0

        tgt_i = dom_names.index(target_dom) if target_dom is not None else None
        for tn in traits:
            pr = psg_dict[tn]
            psg_any += int(np.any(pr.domain_significant))
            if tgt_i is not None:
                psg_tgt += int(pr.domain_significant[tgt_i])
                other_m = np.arange(n_dom) != tgt_i
                psg_wrong += int(np.any(pr.domain_significant[other_m]))

            sub = gs_df[gs_df["trait"] == tn] if "trait" in gs_df.columns else gs_df
            p_col = "p_cauchy" if "p_cauchy" in sub.columns else [c for c in sub.columns if "cauchy" in c.lower()][0]
            a_col = "annotation" if "annotation" in sub.columns else [c for c in sub.columns if "annot" in c.lower()][0]
            sub_bonf = sub[sub[p_col] <= bonf_cut]
            sub_nom = sub[sub[p_col] <= 0.05]
            gs_bonf_any += int(len(sub_bonf) > 0)
            gs_nom_any += int(len(sub_nom) > 0)
            if target_dom is not None:
                gs_bonf_tgt += int(target_dom in set(sub_bonf[a_col].astype(str)))
                gs_bonf_wrong += int(any(a != target_dom for a in sub_bonf[a_col].astype(str)))
                gs_nom_tgt += int(target_dom in set(sub_nom[a_col].astype(str)))

        n_t = len(traits)
        return {
            "n_traits": n_t,
            "psg_any": psg_any / n_t,
            "psg_target_recall": psg_tgt / n_t if target_dom else None,
            "psg_wrong_dom": psg_wrong / n_t if target_dom else None,
            "gsmap_bonf_any": gs_bonf_any / n_t,
            "gsmap_bonf_target_recall": gs_bonf_tgt / n_t if target_dom else None,
            "gsmap_bonf_wrong_dom": gs_bonf_wrong / n_t if target_dom else None,
            "gsmap_nom_any": gs_nom_any / n_t,
            "gsmap_nom_target_recall": gs_nom_tgt / n_t if target_dom else None,
        }

    summary = {
        "Leaf_NullA_PolyStruct": summarize_group(psg_leaf_res, leaf_dom_res.domain_names, df_gs_leaf, [f"NullA_{r:02d}" for r in range(n_rep)]),
        "Leaf_NullB_MendelianBomb": summarize_group(psg_leaf_res, leaf_dom_res.domain_names, df_gs_leaf, [f"NullB_Leaf_{r:02d}" for r in range(n_rep)]),
        "Leaf_SigVasc_4.5pct": summarize_group(psg_leaf_res, leaf_dom_res.domain_names, df_gs_leaf, [f"SigVasc_{r:02d}" for r in range(n_rep)], target_dom="Vascular_cell"),
        "Seed_NullA_PolyStruct": summarize_group(psg_seed_res, seed_dom_res.domain_names, df_gs_seed, [f"NullA_{r:02d}" for r in range(n_rep)]),
        "Seed_NullB_MendelianBomb": summarize_group(psg_seed_res, seed_dom_res.domain_names, df_gs_seed, [f"NullB_Seed_{r:02d}" for r in range(n_rep)]),
        "Seed_SigCoat_11.3pct": summarize_group(psg_seed_res, seed_dom_res.domain_names, df_gs_seed, [f"SigCoat_{r:02d}" for r in range(n_rep)], target_dom="Seed coat"),
        "timing_seconds": {
            "psg_bank": round(t_psg_bank, 1),
            "psg_spatial": round(t_psg_spatial, 1),
            "psg_infer_60pairs": round(t_psg_infer, 1),
            "psg_total": round(t_psg_bank + t_psg_spatial + t_psg_infer, 1),
            "gcta_fastgwa_50traits": round(t_fastgwa, 1),
            "gsmap_ldweights": round(t_gs_ld, 1),
            "gsmap_leaf_seed_infer": round(t_gs_leaf + t_gs_seed, 1),
            "gsmap_total": round(t_fastgwa + t_gs_ld + t_gs_leaf + t_gs_seed, 1),
        },
    }
    (OUT / "gate1_summary.json").write_text(json.dumps(summary, indent=2))
    df_gs_leaf.to_csv(OUT / "gsmap_leaf_cauchy.csv", index=False)
    df_gs_seed.to_csv(OUT / "gsmap_seed_cauchy.csv", index=False)

    print("\n" + "=" * 105)
    print(f"{'Scenario (Real 1001G N=1,049)':28s} | {'PSG v1.0 FWER/Rec':>18s} | {'PSG WrongDom':>12s} | {'gsMap2 Bonf':>12s} | {'gsMap2 Wrong':>12s}")
    print("=" * 105)
    for k, v in summary.items():
        if k == "timing_seconds":
            continue
        if v["psg_target_recall"] is None:
            print(f"{k:28s} | {100*v['psg_any']:16.1f}%  | {'-':>12s} | {100*v['gsmap_bonf_any']:10.1f}%  | {'-':>12s}")
        else:
            print(f"{k:28s} | {100*v['psg_target_recall']:16.1f}%  | {100*v['psg_wrong_dom']:10.1f}%  | {100*v['gsmap_bonf_target_recall']:10.1f}%  | {100*v['gsmap_bonf_wrong_dom']:10.1f}%")
    print("=" * 105)
    print("Timing (s):", json.dumps(summary["timing_seconds"]))
    print(f"GATE 1 COMPLETE in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
