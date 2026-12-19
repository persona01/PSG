# PSG v2.5.1 — Plant-Native Spatial Quantitative Genetics Engine

`psg` (Plant Spatial Genetics `v2.5.1`) is an organ-agnostic, species-agnostic, GPU-accelerated individual-level spatial quantitative genetics framework built in PyTorch + NumPy/SciPy for diploid and allopolyploid plant populations (`N ≈ 500–5,000`).

Rather than relying on summary-statistic S-LDSC + external LD panels (e.g., `gsMap 2.0`), `PSG v2.5.1` exploits plant population sample sizes directly at the individual-genotype level on a single GPU.

---

## Repository Structure

```text
/mnt/tank/caoxiaohan/Project1/algorithm/
├── README.md
├── psg/
│   ├── __init__.py                         # Public API (v2.5.1) & OpenBLAS thread guard
│   ├── spatial.py                          # Module 1: Multi-section split, dual-anchor homotypic specificity, domain aggregation
│   ├── genetics.py                         # Module 2: Per-gene damped SVD, LOCO-PC LD structure, Stage-0 peak decoupling,
│   │                                       #           Dual REML-Score engine, LD de-duplication, WY circular-shift FWER,
│   │                                       #           multi-kernel HE, bivariate PSD covariance & GFBLUP CV
│   ├── polyploid.py                        # Module 3 (optional): Allopolyploid triad spatial switching & stratified selection
│   ├── io_align.py                         # Chromosome normalization, R1/R2/C recombination zones, collision-safe ID mapper
│   ├── io_genotype.py                      # Memory-mapped PLINK .bed reader, cis gene windows & per-chromosome LOCO GRMs
│   └── io_spatial.py                       # Raw Stereo-seq/h5ad loader & genotyped-first gene alignment
├── tests/
│   ├── test_v10_converged_frozen.py        # v1.0 frozen verification suite (4 tests, N=1,000)
│   ├── test_v10_converged_frozen.py.sha256 # Integrity lock for frozen thresholds
│   └── test_v20_spatial_fixes.py           # v2.0 spatial-side fixes verification suite
└── tools/
    ├── 01_watseq_vcf_to_bed.sh             # WatSeq 21-chr VCF -> PLINK BED + QC
    └── 08_rebuild_watseq_full_bank.py      # Rebuild full WatSeq gene-basis bank

历史实验脚本 03–07 位于 `history_scripts/`：03 为 v1.0，04 为 v2.5，05/06 为 v2.0，07 为 v2.5.1。
```

---

## Four-Module Core Architecture (`v2.5.1`)

1. **Homotypic Dual-Anchor Spatial Specificity (`psg/spatial.py`)**
   - Splits detached tissue sections (`split_connected_sections`), embeds `log1p(CP10K)` expression via top-20 SVD, and builds a dual-priority homotypic peer graph (local anchor bonus `+0.12` + section-wide cosine `>= 0.45` dispersed-island rescue) to eliminate cross-boundary leakage across thin niches (`1–2` spots wide) and decouple raw capture depth (`|r_UMI| < 0.01`).
   - Aligns to genotyped bank genes (`r_g > 0`) *before* `Top-K` L2 unit normalization (`psg/io_spatial.py`).
2. **Damped Intra-Gene SVD & LOCO-PC Projected Inter-Gene LD (`psg/genetics.py`)**
   - Normalizes every gene cis-window to equal unit trace (`tr(K_g) = 1`) via damped SVD (`alpha_damping = 0.40`, `max_rank = 16`), equalizing pericentromeric long-LD genes and sparse D-subgenome genes.
   - Projects each chromosome's gene kernels orthogonal to leave-one-chromosome-out (LOCO) population-structure PCs to measure true within-chromosome LD without absorbing single-chromosome tandem blocks.
3. **Exact Per-Chromosome LOCO REML-Score + Calibrated Omnibus Inference (`psg/genetics.py`)**
   - **Stage 0**: Automatically scans `U_cat` to decouple major Mendelian peaks (`|Z_GWA| > 8.5`) as fixed effects before polygenic enrichment.
   - **Competitive Calibration**: Exact per-chromosome LOCO spectral REML + Satterthwaite–Wilson–Hilferty normal transform, quantile-spline residualization on `(Baseline LD, Expression)` + 5-stratum LD MAD leveling, within-target active-set LD de-duplication, Winsorized (`z_cap = 3.5`) Linear + Positive-Quadratic omnibus score, and within-chromosome circular-shift + reflection Westfall–Young `max-Z` FWER.
4. **Allopolyploid Evolution Extension (`psg/polyploid.py`, optional)**
   - Conservative Dirichlet-Multinomial triad shrinkage (`FDR < 0.05`) separating Dosage Conservation vs. Spatial Triad Switching, and `[subgenome × recombination-zone]` stratified `F_ST` / `π`-ratio selection enrichment.

---

## Quick Verification (RTX 5090, GPU 1)

```bash
cd /mnt/tank/caoxiaohan/Project1/algorithm/tests && sha256sum -c test_v10_converged_frozen.py.sha256
OPENBLAS_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=1 \
  /mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/envs/gsmap2_cu13/bin/python \
  /mnt/tank/caoxiaohan/Project1/algorithm/tests/test_v10_converged_frozen.py
```
