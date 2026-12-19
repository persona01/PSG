"""
Rebuild unbiased full-genome WatSeq GeneBasisBank (PSG v2.5)
=============================================================
- Gene universe: ALL RefSeq v1.1 HC genes in wheat_gene_coords.tsv (no triad filter,
  no grain-chip expression filter). Same genotype QC / window / damping params as the
  original watseq_v25_bank.pt so the only change is the gene universe.
- Output: /mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/cache/watseq_full105k_v25_bank.pt
- Old bank is left untouched (for back-comparison).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/mnt/tank/caoxiaohan/Project1/algorithm")
import psg  # noqa: E402

DATA = Path("/mnt/tank/caoxiaohan/Project1/data/wheat")
GENO_ROOT = Path("/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/genotype/watseq")
CACHE_DIR = Path("/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/cache")
COORDS = DATA / "processed/annot/wheat_gene_coords.tsv"
OUT_BANK = CACHE_DIR / "watseq_full105k_v25_bank.pt"
OLD_BANK = CACHE_DIR / "watseq_v25_bank.pt"
MANIFEST = CACHE_DIR / "watseq_full105k_v25_bank.manifest.json"

PARAMS = dict(window_bp=25_000, max_snps=1500, bg_min_maf=0.05, min_maf=0.02,
              max_missing=0.10, max_het=0.02, alpha_damping=0.40, max_ld_bp=5_000_000.0)


def main() -> None:
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[rebuild] PSG v{psg.__version__} device={dev}", flush=True)
    if OUT_BANK.exists():
        raise SystemExit(f"{OUT_BANK} already exists; refusing to overwrite.")

    coords = pd.read_csv(COORDS, sep="\t")
    chr_vals = pd.to_numeric(coords["CHR"], errors="coerce")
    keep = coords.loc[chr_vals.between(1, 21), "GENE"].astype(str).tolist()
    n_drop = len(coords) - len(keep)
    print(f"[rebuild] coords genes={len(coords)}, on chr1A..7D={len(keep)}, dropped(chrUn/invalid)={n_drop}", flush=True)

    windows = psg.build_gene_windows(COORDS, keep_genes=keep, window_bp=PARAMS["window_bp"])
    print(f"[rebuild] gene windows G={len(windows.gene)}", flush=True)

    cis_beds = psg.open_chromosome_beds(GENO_ROOT, subdir="cis")
    bg_beds = psg.open_chromosome_beds(GENO_ROOT, subdir="bg")
    n_samp = len(cis_beds["1A"].fam)
    print(f"[rebuild] WatSeq samples N={n_samp}", flush=True)

    t_g = time.time()
    K_global, chr_K_bg, chr_m = psg.per_chrom_background_grms_from_beds(bg_beds, min_maf=PARAMS["bg_min_maf"], device=dev)
    print(f"[rebuild] background LOCO GRMs done in {time.time()-t_g:.1f}s", flush=True)

    lazy_g = psg.LazyGeneWindows(cis_beds, windows, max_snps=PARAMS["max_snps"])
    mids = 0.5 * (windows.start + windows.end)
    t_b = time.time()
    bank = psg.build_gene_basis_bank(
        gene_genotypes=lazy_g,
        gene_names=windows.gene.tolist(),
        chroms=windows.chrom.tolist(),
        gene_mids=mids,
        gene_lengths=windows.gene_length,
        K_bg=K_global,
        chr_K_bg=chr_K_bg,
        chr_bg_weights=chr_m,
        min_maf=PARAMS["min_maf"],
        max_missing=PARAMS["max_missing"],
        max_het=PARAMS["max_het"],
        alpha_damping=PARAMS["alpha_damping"],
        max_ld_bp=PARAMS["max_ld_bp"],
        device=dev,
    )
    t_bank = time.time() - t_b
    torch.save(bank, OUT_BANK)

    ranks = np.asarray(bank.effective_ranks.detach().cpu() if torch.is_tensor(bank.effective_ranks) else bank.effective_ranks)
    names = list(bank.gene_names)
    chroms = np.asarray(windows.chrom)
    n_active = int((ranks > 0).sum())
    sub = {}
    for s in ("A", "B", "D"):
        m = np.array([c.endswith(s) for c in chroms])
        sub[s] = {"genes": int(m.sum()), "active": int((ranks[m] > 0).sum())}

    # Back-comparison with old (grain/triad-filtered) bank
    comp = {}
    if OLD_BANK.exists():
        old = torch.load(OLD_BANK, weights_only=False, map_location="cpu")
        old_names = list(old.gene_names)
        old_ranks = np.asarray(old.effective_ranks.cpu() if torch.is_tensor(old.effective_ranks) else old.effective_ranks)
        new_idx = {g: i for i, g in enumerate(names)}
        shared = [g for g in old_names if g in new_idx]
        o_r = np.array([old_ranks[i] for i, g in enumerate(old_names) if g in new_idx])
        n_r = np.array([ranks[new_idx[g]] for g in shared])
        new_only = [g for g in names if g not in set(old_names)]
        new_only_r = np.array([ranks[new_idx[g]] for g in new_only])
        comp = {
            "old_genes": len(old_names), "old_active": int((old_ranks > 0).sum()),
            "shared_genes": len(shared),
            "shared_rank_identical_frac": float(np.mean(o_r == n_r)) if len(shared) else None,
            "new_only_genes": len(new_only), "new_only_active": int((new_only_r > 0).sum()),
        }
        del old

    manifest = {
        "bank_path": str(OUT_BANK), "psg_version": psg.__version__,
        "gene_universe": "ALL RefSeq v1.1 HC genes on chr1A..7D (no triad / no expression filter)",
        "n_genes": len(names), "n_active": n_active, "n_samples": n_samp,
        "subgenome": sub, "params": PARAMS, "comparison_vs_old": comp,
        "timing_s": {"bank": round(t_bank, 1), "total": round(time.time() - t0, 1)},
        "file_size_gb": round(OUT_BANK.stat().st_size / 1e9, 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev == "cuda" else None,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
