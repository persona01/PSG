"""
Fair-Baseline Re-Evaluation of Native gsMap 2.0 on Real Wheat WatSeq (chip1, N=740-821), PSG v2.5.1
=======================================================================================
Strictly adheres to standard bioinformatics benchmarking fairness:
  1. Upstream GWAS aligned to dense-GRM `gcta64 --mlma-loco` (standard for N~1,000 structured
     cohorts, fixing the sparse-GRM fastGWA-mlm lambda_GC=0.83 deflation).
  2. Basic documented gsMap 2.0 parameter grid ONLY (NO custom wheat baseline annotations!):
       - ld_wind in {1000 KB, 5000 KB} (symmetric with PSG's 5 Mb wheat LD scale)
       - chisq_max in {80 (default), 500 (relaxed for wheat major loci)}
  3. Reuses identical watseq_1m (1.05M SNPs, chr 1..21), hm.{1..21}.snp (315k), chip1_v11_for_gsmap.h5ad
     (25,533 spots x 51,808 genes, 8 domains), and chip1 latent/marker scores.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/mnt/tank/caoxiaohan/Project1/results/gate2_wheat_gsmap")
OUT = Path("/mnt/tank/caoxiaohan/Project1/results/gate2_wheat_gsmap_fair")
TMP = OUT / "tmp"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP)

PY_BIN = "/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/envs/gsmap2_cu13/bin/python"
GCTA_BIN = "/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/envs/bio_cli/bin/gcta64"
WHEAT_BED = "/mnt/tank/caoxiaohan/Project1/data/wheat/processed/annot/wheat_genes.bed"

TRAITS = [
    ("UK_Awns", "neg_ctrl"),
    ("UK_PH", "neg_ctrl"),
    ("UK_Hd", "neg_ctrl"),
    ("UK_YR_Seedling", "neg_ctrl"),
    ("UK_GLng", "grain"),
    ("UK_GWid", "grain"),
    ("UK_GW", "grain"),
    ("UK_Gprot", "grain_comp"),
    ("UK_GStarch", "grain_comp"),
    ("UK_GHrd", "grain_comp"),
    ("CN_GLng", "grain"),
    ("CN_GW", "grain"),
]


def run_gsmap(args: list[str], log_path: Path) -> float:
    t0 = time.time()
    code = "import sys; sys.argv = ['gsmap'] + " + repr(args) + "; from gsMap.cli import app; app()"
    env = os.environ.copy()
    env["TMPDIR"] = str(TMP)
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["JAX_PLATFORMS"] = "cuda"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.55"
    env["OPENBLAS_NUM_THREADS"] = "16"
    env["OMP_NUM_THREADS"] = "16"
    env["MKL_NUM_THREADS"] = "16"
    with open(log_path, "w") as lf:
        p = subprocess.run([PY_BIN, "-c", code], stdout=lf, stderr=subprocess.STDOUT, env=env)
    if p.returncode != 0:
        tail = log_path.read_text(errors="replace")[-1800:]
        raise RuntimeError(f"gsmap {' '.join(args[:2])} failed (rc={p.returncode}):\n{tail}")
    return time.time() - t0


def run_mlma_loco_one(tname: str) -> dict:
    mlma_dir = OUT / "mlma_loco"
    ss_dir = OUT / "sumstats_loco"
    mlma_dir.mkdir(exist_ok=True)
    ss_dir.mkdir(exist_ok=True)
    ss_out = ss_dir / f"{tname}.sumstats.gz"

    phen_file = BASE / "gcta/phenos" / f"{tname}.phen"
    qcov_file = BASE / "gcta/phenos" / f"{tname}.qcovar"
    # Count exact overlapping non-missing N_eff
    df_p = pd.read_csv(phen_file, sep="\t", header=None, names=["fid", "iid", "y"])
    df_q = pd.read_csv(qcov_file, sep="\t", header=None)
    valid_p = df_p[pd.to_numeric(df_p["y"], errors="coerce").notna()]["iid"]
    n_eff = int(df_q[1].isin(set(valid_p)).sum())

    if not ss_out.exists():
        pref = mlma_dir / f"loco_{tname}"
        cmd = [
            GCTA_BIN,
            "--bfile", str(BASE / "plink/watseq_1m"),
            "--mlma-loco",
            "--autosome-num", "21",
            "--pheno", str(phen_file),
            "--qcovar", str(qcov_file),
            "--thread-num", "8",
            "--out", str(pref),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if res.returncode != 0 or not Path(f"{pref}.loco.mlma").exists():
            raise RuntimeError(f"GCTA mlma-loco failed for {tname} (rc={res.returncode}):\n{res.stdout[-1500:]}")
        df = pd.read_csv(f"{pref}.loco.mlma", sep="\t")
        df = df.dropna(subset=["SNP", "A1", "A2", "b", "se"])
        df = df[df["se"] > 1e-12].copy()
        df["Z"] = df["b"] / df["se"]
        df["N"] = n_eff
        df[["SNP", "A1", "A2", "Z", "N"]].to_csv(ss_out, sep="\t", index=False, compression="gzip")
        Path(f"{pref}.loco.mlma").unlink(missing_ok=True)

    df_s = pd.read_csv(ss_out, sep="\t")
    chi2 = (df_s["Z"].to_numpy(dtype=np.float64)) ** 2
    lam_gc = float(np.median(chi2) / 0.4549364)
    return {
        "trait": tname,
        "n_eff": n_eff,
        "n_snps": int(len(df_s)),
        "lambda_gc": round(lam_gc, 4),
        "mean_chi2": round(float(np.mean(chi2)), 4),
        "max_chi2": round(float(np.max(chi2)), 2),
        "n_chi2_gt80": int(np.sum(chi2 > 80.0)),
    }


def load_spot_z_stats(proj_dir: Path, trait: str) -> tuple[float, float, int]:
    """Read spot-level LDSC p-values for a trait to compute median Z, min p, and count(p<0.05)."""
    from scipy.stats import norm

    ldsc_dir = proj_dir / "spatial_ldsc"
    cand = (
        list(ldsc_dir.glob(f"*_{trait}.csv*"))
        + list(ldsc_dir.glob(f"*_{trait}.parquet"))
        + list(ldsc_dir.glob(f"{trait}.csv*"))
        + list(ldsc_dir.glob(f"{trait}.parquet"))
    )
    if not cand:
        cand = [p for p in ldsc_dir.iterdir() if p.stem.endswith(f"_{trait}") or p.stem == trait or p.name.endswith(f"_{trait}.csv.gz")]
    if not cand:
        return float("nan"), float("nan"), 0
    f = cand[0]
    df = pd.read_parquet(f) if str(f).endswith(".parquet") else pd.read_csv(f)
    pcol = "p" if "p" in df.columns else [c for c in df.columns if "p" in c.lower()][0]
    pvals = np.clip(df[pcol].dropna().to_numpy(dtype=np.float64), 1e-300, 1.0 - 1e-15)
    zvals = norm.isf(pvals)
    return float(np.median(zvals)), float(np.min(pvals)), int(np.sum(pvals < 0.05))


def main() -> None:
    t0 = time.time()
    print("=== Fair gsMap 2.0 Wheat Re-Evaluation: Dense-GRM MLMA-LOCO + Basic Parameter Grid ===", flush=True)

    # Phase 1: Dense-GRM MLMA-LOCO across all 12 traits (4 parallel workers x 8 threads = 32 CPU threads, 0 GB VRAM)
    t_mlma = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        gwas_stats = list(pool.map(run_mlma_loco_one, [t for t, _ in TRAITS]))
    dt_mlma = time.time() - t_mlma
    print(f"\n[Phase 1] GCTA --mlma-loco finished all 12 wheat traits in {dt_mlma:.1f}s:", flush=True)
    for gs in gwas_stats:
        print(
            f"  {gs['trait']:15s}: N={gs['n_eff']:3d}, SNPs={gs['n_snps']:,}, "
            f"lambda_GC={gs['lambda_gc']:.3f}, mean_chi2={gs['mean_chi2']:.3f}, "
            f"max_chi2={gs['max_chi2']:.1f} (n>80: {gs['n_chi2_gt80']})",
            flush=True,
        )

    # Write sumstats YAML for MLMA-LOCO
    ss_yaml = OUT / "sumstats_loco_12traits.yaml"
    ss_yaml.write_text("\n".join(f"{t}: {OUT / 'sumstats_loco' / f'{t}.sumstats.gz'}" for t, _ in TRAITS) + "\n")

    # Phase 2: Build 5 Mb LD-score weight matrix (basic parameter --ld-wind 5000 KB, NO custom baseline annotations!)
    ld_1mb_h5ad = BASE / "gsmap_ld/wheat_v11_ldweights.h5ad"
    wld_1mb_dir = BASE / "gsmap_ld/w_ld"

    ld_5mb_dir = OUT / "gsmap_ld_5mb"
    wld_5mb_dir = ld_5mb_dir / "w_ld"
    ld_5mb_dir.mkdir(exist_ok=True)
    wld_5mb_dir.mkdir(exist_ok=True)
    ld_5mb_h5ad = ld_5mb_dir / "wheat_v11_ldweights_5mb.h5ad"

    dt_ld5 = 0.0
    if not ld_5mb_h5ad.exists():
        print("\n[Phase 2] Computing gsMap 2.0 ldscore-weight-matrix at --ld-wind 5000 KB (21 chrs)...", flush=True)
        dt_ld5 = run_gsmap(
            [
                "ldscore-weight-matrix",
                "--bfile-root", str(BASE / "plink/watseq_1m.{chr}"),
                "--hm3-snp-dir", str(BASE / "hm3_snps"),
                "--output-dir", str(ld_5mb_dir),
                "--output-filename", "wheat_v11_ldweights_5mb",
                "--mapping-type", "bed",
                "--mapping-file", WHEAT_BED,
                "--feature-window-size", "25000",
                "--ld-wind", "5000",
                "--ld-unit", "KB",
                "--chromosomes", ",".join(str(i) for i in range(1, 22)),
                "--no-exclude-mhc-from-regression",
                "--calculate-w-ld",
                "--w-ld-dir", str(wld_5mb_dir),
            ],
            OUT / "gsmap_ldscore_5mb.log",
        )
        print(f"  Completed 5 Mb ldscore-weight-matrix in {dt_ld5:.1f}s", flush=True)

    # Phase 3: Run 4 basic-parameter conditions reusing chip1 latent2gene from BASE!
    # Copy latent2gene & find_latent symlinks cleanly into a fresh workdir per condition so BASE is never touched
    src_proj = BASE / "gsmap_work/wheat_chip1"
    work_root = OUT / "gsmap_work"
    work_root.mkdir(exist_ok=True)

    grid = [
        ("loco_1mb_chi80", ld_1mb_h5ad, wld_1mb_dir, 80),
        ("loco_1mb_chi500", ld_1mb_h5ad, wld_1mb_dir, 500),
        ("loco_5mb_chi80", ld_5mb_h5ad, wld_5mb_dir, 80),
        ("loco_5mb_chi500", ld_5mb_h5ad, wld_5mb_dir, 500),
    ]

    all_cond_results = {}
    for cname, ld_path, wld_path, cmax in grid:
        proj_dir = work_root / cname
        if proj_dir.exists():
            shutil.rmtree(proj_dir)
        proj_dir.mkdir(parents=True)
        # Symlink read-only precomputed find_latent & latent2gene + input metadata from BASE
        for item in src_proj.iterdir():
            if item.name in ("spatial_ldsc", "cauchy_combination", "report", "logs"):
                continue
            (proj_dir / item.name).symlink_to(item)

        dt_c = run_gsmap(
            [
                "quick-mode",
                "--workdir", str(work_root),
                "--project-name", cname,
                "--dataset-type", "spatial2D",
                "--h5ad-path", str(BASE / "chip1_v11_for_gsmap.h5ad"),
                "--data-layer", "X",
                "--annotation", "domain",
                "--snp-gene-weight-adata-path", str(ld_path),
                "--w-ld-dir", str(wld_path),
                "--sumstats-config-file", str(ss_yaml),
                "--chisq-max", str(cmax),
                "--memmap-tmp-dir", str(TMP),
                "--use-gpu",
                "--start-step", "spatial_ldsc",
                "--stop-step", "cauchy",
            ],
            OUT / f"gsmap_{cname}.log",
        )

        # Parse deduplicated Cauchy results
        c_dir = proj_dir / "cauchy_combination"
        dfs = [pd.read_csv(f) for f in sorted(c_dir.glob("*.csv*"))]
        if not dfs:
            dfs = [pd.read_parquet(f) for f in sorted(c_dir.rglob("*.parquet"))]
        df_c = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["trait", "annotation"])
        df_c.to_csv(OUT / f"cauchy_{cname}.csv", index=False)

        bonf_cut = 0.05 / 8.0
        trait_rows = {}
        neg_bonf = neg_nom = grain_bonf = grain_nom = 0
        for tname, cat in TRAITS:
            sub = df_c[df_c["trait"] == tname].sort_values("p_cauchy")
            min_p = float(sub["p_cauchy"].iloc[0])
            top_dom = str(sub["annotation"].iloc[0])
            n_b = int((sub["p_cauchy"] <= bonf_cut).sum())
            n_n = int((sub["p_cauchy"] <= 0.05).sum())
            z_med, sp_pmin, n_sp05 = load_spot_z_stats(proj_dir, tname)
            if cat == "neg_ctrl":
                neg_bonf += int(n_b > 0)
                neg_nom += int(n_n > 0)
            else:
                grain_bonf += int(n_b > 0)
                grain_nom += int(n_n > 0)
            trait_rows[tname] = {
                "category": cat,
                "top_domain": top_dom,
                "min_p_cauchy": round(min_p, 5),
                "n_bonf": n_b,
                "n_nom": n_n,
                "spot_z_med": round(z_med, 3),
                "spot_p_min": float(f"{sp_pmin:.3e}"),
                "n_spots_p05": n_sp05,
                "all_domains": {str(r["annotation"]): round(float(r["p_cauchy"]), 5) for _, r in sub.iterrows()},
            }

        all_cond_results[cname] = {
            "seconds": round(dt_c, 1),
            "neg_ctrl_bonf_fp": f"{neg_bonf}/4",
            "neg_ctrl_nom_fp": f"{neg_nom}/4",
            "grain_bonf_hits": f"{grain_bonf}/8",
            "grain_nom_hits": f"{grain_nom}/8",
            "traits": trait_rows,
        }
        print(
            f"\n[{cname}] ({dt_c:.1f}s) | NegCtrl FP: Bonf={neg_bonf}/4, Nom={neg_nom}/4 | "
            f"Grain Hits: Bonf={grain_bonf}/8, Nom={grain_nom}/8",
            flush=True,
        )
        for tname, cat in TRAITS:
            tr = trait_rows[tname]
            flag = " **BONF**" if tr["n_bonf"] > 0 else (" *NOM*" if tr["n_nom"] > 0 else "")
            print(
                f"  {tname:15s} [{cat:10s}]: top={tr['top_domain']:20s} min_p={tr['min_p_cauchy']:.4f} | "
                f"spot_z_med={tr['spot_z_med']:+.2f} (p<0.05: {tr['n_spots_p05']:4d}/25533){flag}",
                flush=True,
            )

    out_obj = {
    "psg_version": "2.5.1",
        "gwas_mlma_loco": gwas_stats,
        "timing_seconds": {"mlma_loco_12traits": round(dt_mlma, 1), "ldscore_5mb": round(dt_ld5, 1), "total": round(time.time() - t0, 1)},
        "conditions": all_cond_results,
    }
    (OUT / "fair_gsmap_summary.json").write_text(json.dumps(out_obj, indent=2))
    print(f"\n=== FAIR GSMAP 2.0 WHEAT COMPLETE in {time.time() - t0:.1f}s -> {OUT / 'fair_gsmap_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
