"""
Step 2: Real Wheat WatSeq (N = 1,051) GCTA fastGWA-mlm + Native gsMap 2.0 Baseline on chip1
===========================================================================================
Exact head-to-head baseline against PSG v2.0 (04_gate2_wheat_watseq.py) on 12 core wheat traits:
  - 4 Negative Controls: UK_Awns, UK_PH, UK_Hd, UK_YR_Seedling
  - 8 Grain Traits:      UK_GLng, UK_GWid, UK_GW, UK_Gprot, UK_GStarch, UK_GHrd (cov: UK_Hd)
                         CN_GLng, CN_GW                                         (cov: CN_Hd)

Strict execution discipline:
  - Phase 1 (100% pure CPU, 0 GB VRAM):
      * plink2 thinning of WatSeq cis/chr{1A..7D} (MAF>=0.02, geno<=0.10, bp-space 500,
        evenly capped at 50k/chr -> ~1.05M SNPs) with integer chrom codes 1..21 matching
        wheat_genes.bed, saved per-chr watseq_1m.{1..21} and merged watseq_1m.
      * hm.{1..21}.snp (~15k evenly spaced SNPs/chr = ~315k HM3 regression SNPs).
      * Merged bg/chr{1A..7D} (254k genome-wide LD-pruned background SNPs) ->
        gcta64 --make-grm, --make-bK-sparse 0.05, --pca 10.
      * gcta64 --fastGWA-mlm in parallel (4 workers x 8 threads = 32 threads) across 12 traits
        with exact matched covariates (top 10 PCs + UK_Hd / CN_Hd for grain traits).
  - Phase 2 (GPU 1 only):
      * Prepare chip1_v11_for_gsmap.h5ad (25,533 valid spots x 51,808 unique v1.1 genes) with
        exact 8 unsupervised micro-domain labels matching 04_gate2_wheat_watseq.py.
      * Native gsmap ldscore-weight-matrix (chromosomes 1..21, +-25kb gene windows, 1000 KB LD,
        --no-exclude-mhc-from-regression, --calculate-w-ld).
      * Native gsmap quick-mode (--dataset-type spatial2D --annotation domain --use-gpu
        --stop-step cauchy) across all 12 traits.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

# Strict output and temp directories
OUT = Path("/mnt/tank/caoxiaohan/Project1/results/gate2_wheat_gsmap")
TMP = OUT / "tmp"
PLINK_DIR = OUT / "plink"
HM3_DIR = OUT / "hm3_snps"
GCTA_DIR = OUT / "gcta"
PHENO_DIR = GCTA_DIR / "phenos"
SUMSTATS_DIR = OUT / "sumstats"
GS_LD_DIR = OUT / "gsmap_ld"
W_LD_DIR = GS_LD_DIR / "w_ld"
GS_WORK_DIR = OUT / "gsmap_work"

for d in (OUT, TMP, PLINK_DIR, HM3_DIR, GCTA_DIR, PHENO_DIR, SUMSTATS_DIR, GS_LD_DIR, W_LD_DIR, GS_WORK_DIR):
    d.mkdir(parents=True, exist_ok=True)

os.environ["TMPDIR"] = str(TMP)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.55")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PY_BIN = "/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/envs/gsmap2_cu13/bin/python"
PLINK2_BIN = "/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/envs/bio_cli/bin/plink2"
GCTA_BIN = "/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/envs/bio_cli/bin/gcta64"

DATA = Path("/mnt/tank/caoxiaohan/Project1/data/wheat")
GENO_ROOT = Path("/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/genotype/watseq")
CACHE_DIR = Path("/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/cache")
WHEAT_BED = DATA / "processed/annot/wheat_genes.bed"
LOC2V11_PATH = DATA / "processed/annot/loc_v21_v11_unique.tsv"
CHIP1_RAW_H5AD = DATA / "processed/h5ad/GSM9004714_D02266A4_chip1_bin50.h5ad"
GENE_DESC_TSV = Path("/mnt/tank/caoxiaohan/Project1/results/gate0/wheat_gene_info_4565.tsv")
PSG_SUMMARY_JSON = Path("/mnt/tank/caoxiaohan/Project1/results/gate2_wheat/gate2_wheat_summary.json")

# Exact integer chromosome order matching wheat_genes.bed (1..21)
CHROM_ORDER = [
    "1A", "1B", "1D",
    "2A", "2B", "2D",
    "3A", "3B", "3D",
    "4A", "4B", "4D",
    "5A", "5B", "5D",
    "6A", "6B", "6D",
    "7A", "7B", "7D",
]
CHROM_TO_INT = {ch: i + 1 for i, ch in enumerate(CHROM_ORDER)}

CORE_12_TRAITS = [
    # 4 Negative Controls
    "UK_Awns", "UK_PH", "UK_Hd", "UK_YR_Seedling",
    # 8 Grain Traits
    "UK_GLng", "UK_GWid", "UK_GW", "UK_Gprot", "UK_GStarch", "UK_GHrd",
    "CN_GLng", "CN_GW",
]
NEG_CTRL_TRAITS = ["UK_Awns", "UK_PH", "UK_Hd", "UK_YR_Seedling"]
GRAIN_TRAITS = ["UK_GLng", "UK_GWid", "UK_GW", "UK_Gprot", "UK_GStarch", "UK_GHrd", "CN_GLng", "CN_GW"]

MARKER_FAMILIES = {
    "NP_PCD": r"vacuolar-processing enzyme|nucellain|cysteine protease|cysteine proteinase",
    "ETC_Sugar": r"bidirectional sugar transporter SWEET|sucrose transport protein SUT|invertase",
    "Aleurone_LTP": r"non-specific lipid-transfer protein 2P|oleosin|peroxiredoxin",
    "Storage_Endo": r"glutenin|gliadin|avenin|prolamin|farinin|purinin|alpha-amylase/trypsin",
    "Starch_Endo": r"starch synthase|granule-bound starch|ADP-glucose|isoamylase|pullulanase",
    "Embryo_LEA": r"late embryogenesis|LEA|dehydrin|Em protein|seed maturation",
    "Photo_Chl": r"chlorophyll a-b binding|ribulose bisphosphate carboxylase|photosystem",
    "CellWall_Cut": r"expansin|xyloglucan|pectin|cellulose synthase|cuticle|wax",
}


# ---------------------------------------------------------------------------
# Phenotype parsing (exact match to 04_gate2_wheat_watseq.py)
# ---------------------------------------------------------------------------
def _col_letters_to_idx(ref: str) -> int:
    m = re.match(r"([A-Z]+)", ref)
    if not m:
        return 0
    idx = 0
    for ch in m.group(1):
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_rows(path: Path, sheet_name: str | None = None, sheet_idx: int = 1) -> list[list[str]]:
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets = [e.attrib["name"] for e in wb.findall(".//s:sheet", ns)]
        if sheet_name is not None:
            sheet_idx = sheets.index(sheet_name) + 1
        ss = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall("s:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        sh = ET.fromstring(zf.read(f"xl/worksheets/sheet{sheet_idx}.xml"))
        rows = []
        for r in sh.findall(".//s:sheetData/s:row", ns):
            cells = {}
            max_c = -1
            for c in r.findall("s:c", ns):
                ci = _col_letters_to_idx(c.attrib.get("r", "A1"))
                max_c = max(max_c, ci)
                t = c.attrib.get("t", "")
                v = c.find("s:v", ns)
                if v is None:
                    val = ""
                elif t == "s":
                    val = ss[int(v.text)]
                else:
                    val = v.text or ""
                cells[ci] = val
            if max_c >= 0:
                rows.append([cells.get(i, "") for i in range(max_c + 1)])
    return rows


def to_float_or_nan(val: str) -> float:
    s = str(val).strip()
    if s in ("", "NA", "NaN", "nan", "*", "/", "-", "null"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_watseq_phenotypes(vcf_iids: list[str]) -> dict[str, dict]:
    """Exact copy of 04_gate2_wheat_watseq.py phenotype alignment."""
    N = len(vcf_iids)
    iid_to_idx = {iid: i for i, iid in enumerate(vcf_iids)}

    s1_rows = read_xlsx_rows(DATA / "watseq/springer_esm/41586_2024_7682_MOESM4_ESM.xlsx", sheet_name="S1")
    hdr = s1_rows[1]
    s1_df = pd.DataFrame([r[: len(hdr)] + [""] * max(0, len(hdr) - len(r)) for r in s1_rows[2:]], columns=hdr)
    s1_df = s1_df[s1_df["Accession name"].str.strip() != ""].reset_index(drop=True)

    stor_to_vcf = {}
    name_to_vcf = {}
    for row in s1_df.itertuples(index=False):
        acc = str(row[0]).strip()
        stor = str(row[2]).strip()
        idx = None
        if stor in iid_to_idx:
            idx = iid_to_idx[stor]
        elif acc in iid_to_idx:
            idx = iid_to_idx[acc]
        else:
            acc_u = acc.replace(" ", "_")
            if acc_u in iid_to_idx:
                idx = iid_to_idx[acc_u]
        if idx is None:
            for col_alt in (row[4], row[5], row[1]):
                alt = str(col_alt).strip()
                if alt in iid_to_idx:
                    idx = iid_to_idx[alt]
                    break
                alt_u = alt.replace(" ", "_").replace("-", "_")
                if alt_u in iid_to_idx:
                    idx = iid_to_idx[alt_u]
                    break
        if idx is not None:
            stor_to_vcf[stor] = idx
            name_to_vcf[acc] = idx

    traits: dict[str, dict] = {}

    # China Quzhou 2022
    china_tar = DATA / "watseq/phenotype/China_phenotype.tar.gz"
    china_map = {
        "CN_GLng": ("GLng_Quzhou_2022_Natural.txt", "grain", "CN_Hd"),
        "CN_GWid": ("GWid_Quzhou_2022_Natural.txt", "grain", "CN_Hd"),
        "CN_GW": ("GW_Quzhou_2022_Natural_1000Xu.txt", "grain", "CN_Hd"),
        "CN_Hd": ("Hd_Quzhou_2022_Natural.txt", "neg_ctrl", None),
        "CN_PH": ("PH_Quzhou_2022_Natural.txt", "neg_ctrl", None),
    }
    with tarfile.open(china_tar, "r:gz") as tf:
        members = {Path(m.name).name: m for m in tf.getmembers()}
        for tkey, (fname, cat, cov_key) in china_map.items():
            y = np.full(N, np.nan, dtype=np.float64)
            if fname in members:
                lines = tf.extractfile(members[fname]).read().decode("utf-8", "replace").splitlines()[1:]
                for ln in lines:
                    parts = ln.strip().split("\t")
                    if len(parts) >= 2 and parts[0] in iid_to_idx:
                        y[iid_to_idx[parts[0]]] = to_float_or_nan(parts[1])
            traits[tkey] = {"y": y, "category": cat, "cohort": "China_Quzhou22", "cov_key": cov_key}

    # UK JIC
    jic_path = DATA / "watseq/phenotype/Watkins_Collection_WGIN_WISP_DFW_watseq_phenotype_data_JIC.xlsx"

    def extract_jic_sheet(sname: str, col_map: dict[str, tuple[str, str, str | None]]):
        rws = read_xlsx_rows(jic_path, sheet_name=sname)
        h_idx = next(i for i, r in enumerate(rws[:15]) if any("StoreCode" in c for c in r))
        header = [c.strip() for c in rws[h_idx]]
        sc_col = next(i for i, c in enumerate(header) if "StoreCode" in c)
        for tkey, (col_substr, cat, cov_key) in col_map.items():
            t_col = next(i for i, c in enumerate(header) if col_substr in c)
            y = np.full(N, np.nan, dtype=np.float64)
            for r in rws[h_idx + 1 :]:
                if len(r) <= max(sc_col, t_col):
                    continue
                sc = r[sc_col].strip()
                if sc in stor_to_vcf:
                    y[stor_to_vcf[sc]] = to_float_or_nan(r[t_col])
            traits[tkey] = {"y": y, "category": cat, "cohort": f"UK_JIC_{sname}", "cov_key": cov_key}

    extract_jic_sheet("WISP_Watkins_JIC_CFLN10", {
        "UK_GLng": ("GLng_M_mm-CFLN10", "grain", "UK_Hd"),
        "UK_GWid": ("GWid_M_mm-CFLN10", "grain", "UK_Hd"),
        "UK_GW": ("GW_M_g1000grn-CFLN10", "grain", "UK_Hd"),
        "UK_Awns": ("Awns_E_0to1-CFLN10", "neg_ctrl", None),
        "UK_Hd": ("Hd_dto_day-CFLN10", "neg_ctrl", None),
    })
    extract_jic_sheet("DFW_Watkins_JI_CFLN14", {
        "UK_Gprot": ("Gprot_NIR_pct-CFLN14", "grain_comp", "UK_Hd"),
        "UK_GStarch": ("GStarch_NIR_pct-CFLN14", "grain_comp", "UK_Hd"),
        "UK_GHrd": ("GHrd_M_pct-CFLN14", "grain_comp", "UK_Hd"),
    })
    extract_jic_sheet("WGIN_Watkins_JIC_CFLN06", {
        "UK_PH": ("PH_M_cm-CFLN06", "neg_ctrl", None),
    })

    # UK Seedling Yellow Rust
    yr_rows = read_xlsx_rows(DATA / "watseq/phenotype/Watkins_and_modern_LG_seedling_test_autumn_2020.xlsx", sheet_idx=1)
    y_yr = np.full(N, np.nan, dtype=np.float64)
    for r in yr_rows[2:]:
        if len(r) >= 3:
            sc = r[0].strip()
            if sc in stor_to_vcf:
                y_yr[stor_to_vcf[sc]] = to_float_or_nan(r[2])
        if len(r) >= 11:
            cname = r[9].strip()
            if cname in name_to_vcf:
                y_yr[name_to_vcf[cname]] = to_float_or_nan(r[11])
    traits["UK_YR_Seedling"] = {"y": y_yr, "category": "neg_ctrl", "cohort": "UK_Seedling20", "cov_key": None}
    return traits


# ---------------------------------------------------------------------------
# Subprocess helpers
# ---------------------------------------------------------------------------
def run_cmd(cmd: list[str], log_path: Path | None = None, env_extra: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    env["TMPDIR"] = str(TMP)
    if env_extra:
        env.update(env_extra)
    if log_path is not None:
        with open(log_path, "w") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        if proc.returncode != 0:
            tail = log_path.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd[:6])}\n{tail}")
    else:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd[:6])}\n{proc.stdout[-2000:]}")


def run_gsmap_cmd(args: list[str], log_path: Path) -> float:
    t0 = time.time()
    code = (
        "import sys; sys.argv = ['gsmap'] + "
        + repr(args)
        + "; from gsMap.cli import app; app()"
    )
    env_extra = {
        "CUDA_VISIBLE_DEVICES": "1",
        "JAX_PLATFORMS": "cuda",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.55",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "OPENBLAS_NUM_THREADS": "16",
        "OMP_NUM_THREADS": "16",
        "MKL_NUM_THREADS": "16",
        "TMPDIR": str(TMP),
    }
    run_cmd([PY_BIN, "-c", code], log_path=log_path, env_extra=env_extra)
    return time.time() - t0


def rewrite_bim_chr(bim_path: Path, new_chr_int: int) -> int:
    """Rewrite col 1 of PLINK1 .bim cleanly to integer 1..21 matching wheat_genes.bed."""
    lines = bim_path.read_text().splitlines()
    out_lines = []
    chr_s = str(new_chr_int)
    for ln in lines:
        parts = ln.split("\t")
        if len(parts) != 6:
            parts = ln.split()
        parts[0] = chr_s
        out_lines.append("\t".join(parts))
    bim_path.write_text("\n".join(out_lines) + "\n")
    return len(out_lines)


# ---------------------------------------------------------------------------
# Phase 1: Pure CPU (PLINK2 1M thinning + HM3 + bg GRM/PCA + GCTA fastGWA-mlm)
# ---------------------------------------------------------------------------
def phase1_plink_and_gcta() -> dict:
    t_p1 = time.time()
    print("\n================ PHASE 1 (PURE CPU): PLINK2 + GCTA fastGWA-mlm ================", flush=True)
    ref_fam_path = GENO_ROOT / "cis/chr1A.fam"
    ref_fam_text = ref_fam_path.read_text()
    fam_df = pd.read_csv(ref_fam_path, sep=r"\s+", header=None, names=["fid", "iid", "pat", "mat", "sex", "pheno"], dtype=str)
    vcf_iids = fam_df["iid"].tolist()
    print(f"Reference WatSeq panel: N = {len(vcf_iids)} accessions (from chr1A.fam)", flush=True)

    # 1a. Per-chromosome thinning of cis/chr{1A..7D} -> watseq_1m.{1..21} (~50k/chr = ~1.05M SNPs)
    t_plink0 = time.time()
    target_per_chr = 50_000
    hm3_per_chr = 15_000

    def thin_one_chr(ch_name: str) -> tuple[int, str, int, int]:
        c_int = CHROM_TO_INT[ch_name]
        out_pref = PLINK_DIR / f"watseq_1m.{c_int}"
        out_bed = Path(f"{out_pref}.bed")
        out_bim = Path(f"{out_pref}.bim")
        out_fam = Path(f"{out_pref}.fam")
        hm3_out = HM3_DIR / f"hm.{c_int}.snp"
        if not (out_bed.exists() and out_bim.exists() and out_fam.exists()):
            pass_pref = TMP / f"pass_chr{c_int}"
            keep_list = TMP / f"keep_chr{c_int}.snplist"
            run_cmd([
                PLINK2_BIN,
                "--bfile", str(GENO_ROOT / f"cis/chr{ch_name}"),
                "--allow-extra-chr",
                "--maf", "0.02",
                "--geno", "0.10",
                "--snps-only", "just-acgt",
                "--max-alleles", "2",
                "--bp-space", "500",
                "--threads", "8",
                "--write-snplist",
                "--out", str(pass_pref),
            ])
            snps = Path(f"{pass_pref}.snplist").read_text().splitlines()
            if len(snps) > target_per_chr:
                idx = np.unique(np.linspace(0, len(snps) - 1, target_per_chr, dtype=np.int64))
                sel_snps = [snps[i] for i in idx]
            else:
                sel_snps = snps
            keep_list.write_text("\n".join(sel_snps) + "\n")
            run_cmd([
                PLINK2_BIN,
                "--bfile", str(GENO_ROOT / f"cis/chr{ch_name}"),
                "--allow-extra-chr",
                "--extract", str(keep_list),
                "--threads", "8",
                "--make-bed",
                "--out", str(out_pref),
            ])
            rewrite_bim_chr(out_bim, c_int)
            # Cleanup temp snplists
            for p in TMP.glob(f"pass_chr{c_int}.*"):
                p.unlink(missing_ok=True)
            keep_list.unlink(missing_ok=True)

        bim_lines = out_bim.read_text().splitlines()
        n_snps = len(bim_lines)
        if not hm3_out.exists():
            snp_ids = [ln.split("\t")[1] for ln in bim_lines]
            if len(snp_ids) > hm3_per_chr:
                h_idx = np.unique(np.linspace(0, len(snp_ids) - 1, hm3_per_chr, dtype=np.int64))
                hm_sel = [snp_ids[i] for i in h_idx]
            else:
                hm_sel = snp_ids
            hm3_out.write_text("\n".join(hm_sel) + "\n")
        n_hm3 = len(hm3_out.read_text().splitlines())
        return c_int, ch_name, n_snps, n_hm3

    with ThreadPoolExecutor(max_workers=4) as pool:
        chr_stats = list(pool.map(thin_one_chr, CHROM_ORDER))
    chr_stats.sort(key=lambda x: x[0])
    total_1m = sum(x[2] for x in chr_stats)
    total_hm3 = sum(x[3] for x in chr_stats)
    print(f"Per-chr thinning complete: {total_1m:,} SNPs across 21 chroms | {total_hm3:,} HM3 regression SNPs", flush=True)

    # 1b. Merge watseq_1m.{1..21} -> watseq_1m.{bed,bim,fam} preserving exact sample order
    merged_1m = PLINK_DIR / "watseq_1m"
    if not Path(f"{merged_1m}.bed").exists():
        mlist = TMP / "merge_1m.list"
        mlist.write_text("\n".join(str(PLINK_DIR / f"watseq_1m.{c}") for c in range(1, 22)) + "\n")
        run_cmd([
            PLINK2_BIN,
            "--pmerge-list", str(mlist), "bfile",
            "--indiv-sort", "none",
            "--threads", "16",
            "--make-bed",
            "--out", str(merged_1m),
        ], log_path=PLINK_DIR / "merge_1m.log")
        mlist.unlink(missing_ok=True)
    assert Path(f"{merged_1m}.fam").read_text() == ref_fam_text, "Merged watseq_1m.fam sample order mismatch!"

    # 1c. Merge bg/chr{1A..7D} (254k genome-wide LD-pruned background SNPs) -> watseq_bg.{bed,bim,fam}
    merged_bg = PLINK_DIR / "watseq_bg"
    if not Path(f"{merged_bg}.bed").exists():
        bg_tmp_list = []
        for ch_name in CHROM_ORDER:
            c_int = CHROM_TO_INT[ch_name]
            pref = TMP / f"bg_chr{c_int}"
            shutil.copy2(GENO_ROOT / f"bg/chr{ch_name}.bed", Path(f"{pref}.bed"))
            shutil.copy2(GENO_ROOT / f"bg/chr{ch_name}.fam", Path(f"{pref}.fam"))
            shutil.copy2(GENO_ROOT / f"bg/chr{ch_name}.bim", Path(f"{pref}.bim"))
            rewrite_bim_chr(Path(f"{pref}.bim"), c_int)
            bg_tmp_list.append(str(pref))
        bg_mlist = TMP / "merge_bg.list"
        bg_mlist.write_text("\n".join(bg_tmp_list) + "\n")
        run_cmd([
            PLINK2_BIN,
            "--pmerge-list", str(bg_mlist), "bfile",
            "--indiv-sort", "none",
            "--threads", "16",
            "--make-bed",
            "--out", str(merged_bg),
        ], log_path=PLINK_DIR / "merge_bg.log")
        bg_mlist.unlink(missing_ok=True)
        for c_int in range(1, 22):
            for ext in (".bed", ".bim", ".fam"):
                (TMP / f"bg_chr{c_int}{ext}").unlink(missing_ok=True)
    assert Path(f"{merged_bg}.fam").read_text() == ref_fam_text, "Merged watseq_bg.fam sample order mismatch!"
    n_bg_snps = len(Path(f"{merged_bg}.bim").read_text().splitlines())
    t_plink = time.time() - t_plink0
    print(f"Merged watseq_1m ({total_1m:,} SNPs) and watseq_bg ({n_bg_snps:,} SNPs) in {t_plink:.1f}s (exact FAM verified)", flush=True)

    # 1d. GCTA GRM + sparse GRM (0.05) + PCA (10 PCs) on genome-wide background SNPs (watseq_bg)
    t_grm0 = time.time()
    grm_pref = GCTA_DIR / "watseq_bg"
    sp_grm_pref = GCTA_DIR / "watseq_bg_sp"
    pca_pref = GCTA_DIR / "watseq_bg_pca"
    if not Path(f"{grm_pref}.grm.bin").exists():
        run_cmd([
            GCTA_BIN, "--bfile", str(merged_bg),
            "--make-grm", "--thread-num", "16",
            "--out", str(grm_pref),
        ], log_path=GCTA_DIR / "make_grm.log")
    if not Path(f"{sp_grm_pref}.grm.sp").exists():
        run_cmd([
            GCTA_BIN, "--grm", str(grm_pref),
            "--make-bK-sparse", "0.05", "--thread-num", "16",
            "--out", str(sp_grm_pref),
        ], log_path=GCTA_DIR / "make_sparse_grm.log")
    if not Path(f"{pca_pref}.eigenvec").exists():
        run_cmd([
            GCTA_BIN, "--grm", str(grm_pref),
            "--pca", "10", "--thread-num", "16",
            "--out", str(pca_pref),
        ], log_path=GCTA_DIR / "make_pca.log")
    t_grm = time.time() - t_grm0
    print(f"GCTA GRM + sparse GRM (0.05) + 10 PCs built on {n_bg_snps:,} bg SNPs in {t_grm:.1f}s", flush=True)

    # Load 10 PCs aligned strictly to fam_df
    pca_df = pd.read_csv(Path(f"{pca_pref}.eigenvec"), sep=r"\s+", header=None)
    pca_df.columns = ["fid", "iid"] + [f"PC{i}" for i in range(1, 11)]
    pca_df["fid"] = pca_df["fid"].astype(str)
    pca_df["iid"] = pca_df["iid"].astype(str)
    assert pca_df["iid"].tolist() == vcf_iids, "PCA eigenvec IID order mismatch!"

    # 1e. Parse 12 real wheat phenotypes and write .phen & matched .qcovar files
    traits = parse_watseq_phenotypes(vcf_iids)
    trait_meta = {}
    for tkey in CORE_12_TRAITS:
        td = traits[tkey]
        y = td["y"]
        cov_key = td["cov_key"]
        valid = np.isfinite(y)
        cov_arr = None
        if cov_key is not None:
            cov_arr = traits[cov_key]["y"]
            valid = valid & np.isfinite(cov_arr)
        idx = np.flatnonzero(valid)
        n_eff = int(len(idx))

        phen_df = pd.DataFrame({
            "fid": fam_df["fid"].to_numpy()[idx],
            "iid": fam_df["iid"].to_numpy()[idx],
            "y": y[idx],
        })
        phen_df.to_csv(PHENO_DIR / f"{tkey}.phen", sep="\t", header=False, index=False)

        qcov_df = pca_df.iloc[idx].copy()
        if cov_arr is not None:
            c_sub = cov_arr[idx]
            c_std = (c_sub - c_sub.mean()) / max(float(c_sub.std()), 1e-8)
            qcov_df[cov_key] = c_std
        qcov_df.to_csv(PHENO_DIR / f"{tkey}.qcovar", sep="\t", header=False, index=False)

        trait_meta[tkey] = {
            "category": td["category"],
            "cohort": td["cohort"],
            "cov_key": cov_key,
            "n_eff": n_eff,
        }
        print(f"  Prepared {tkey:15s} [{td['category']:10s}]: N_eff={n_eff:4d}, qcovar=PC1-10{('+' + cov_key) if cov_key else ''}", flush=True)

    # 1f. Run GCTA --fastGWA-mlm in parallel (4 workers x 8 threads = 32 threads)
    t_gwas0 = time.time()

    def run_fastgwa_one(tkey: str) -> tuple[str, dict]:
        ss_out = SUMSTATS_DIR / f"{tkey}.sumstats.gz"
        diag_out = SUMSTATS_DIR / f"{tkey}.diag.json"
        if ss_out.exists() and diag_out.exists():
            return tkey, json.loads(diag_out.read_text())

        pref = GCTA_DIR / f"gwas_{tkey}"
        log_p = GCTA_DIR / f"fastgwa_{tkey}.log"
        cmd = [
            GCTA_BIN,
            "--bfile", str(merged_1m),
            "--grm-sparse", str(sp_grm_pref),
            "--fastGWA-mlm",
            "--pheno", str(PHENO_DIR / f"{tkey}.phen"),
            "--qcovar", str(PHENO_DIR / f"{tkey}.qcovar"),
            "--thread-num", "8",
            "--out", str(pref),
        ]
        run_cmd(cmd, log_path=log_p)
        fg_path = Path(f"{pref}.fastGWA")
        df = pd.read_csv(fg_path, sep="\t", usecols=["CHR", "SNP", "POS", "A1", "A2", "N", "BETA", "SE", "P"])
        df = df.dropna(subset=["SNP", "A1", "A2", "N", "BETA", "SE"])
        df = df[df["SE"] > 0].copy()
        df["Z"] = df["BETA"] / df["SE"]
        chi2 = (df["Z"].to_numpy(dtype=np.float64)) ** 2
        lam_gc = float(np.median(chi2) / stats.chi2.ppf(0.5, df=1))
        top_i = int(np.argmax(chi2))
        top_row = df.iloc[top_i]
        diag = {
            "n_snps_tested": int(len(df)),
            "median_N": int(np.median(df["N"])),
            "lambda_gc": round(lam_gc, 4),
            "max_chi2": round(float(chi2[top_i]), 2),
            "top_snp": str(top_row["SNP"]),
            "top_chr_int": int(top_row["CHR"]),
            "top_chr_name": CHROM_ORDER[int(top_row["CHR"]) - 1],
            "top_pos": int(top_row["POS"]),
            "top_p": float(top_row["P"]),
        }
        df[["SNP", "A1", "A2", "Z", "N"]].to_csv(ss_out, sep="\t", index=False, compression="gzip")
        diag_out.write_text(json.dumps(diag, indent=2))
        fg_path.unlink(missing_ok=True)
        return tkey, diag

    with ThreadPoolExecutor(max_workers=4) as pool:
        gwas_diags = dict(pool.map(run_fastgwa_one, CORE_12_TRAITS))
    t_gwas = time.time() - t_gwas0

    print(f"\nGCTA fastGWA-mlm finished all 12 traits in {t_gwas:.1f}s:", flush=True)
    for tk in CORE_12_TRAITS:
        d = gwas_diags[tk]
        print(
            f"  {tk:15s}: N={d['median_N']:4d}, M={d['n_snps_tested']:,}, "
            f"lambda_GC={d['lambda_gc']:.3f}, max_chi2={d['max_chi2']:7.1f} "
            f"({d['top_chr_name']}:{d['top_pos']}, P={d['top_p']:.2e})",
            flush=True,
        )

    return {
        "n_samples": len(vcf_iids),
        "n_1m_snps": total_1m,
        "n_hm3_snps": total_hm3,
        "n_bg_snps": n_bg_snps,
        "per_chr_snps": {CHROM_ORDER[c - 1]: {"chr_int": c, "n_snps": n, "n_hm3": nh} for c, _, n, nh in chr_stats},
        "trait_meta": trait_meta,
        "gwas_diagnostics": gwas_diags,
        "timing": {
            "plink_thin_and_merge_s": round(t_plink, 1),
            "gcta_grm_sparse_pca_s": round(t_grm, 1),
            "gcta_fastgwa_12traits_s": round(t_gwas, 1),
            "phase1_total_s": round(time.time() - t_p1, 1),
        },
    }


# ---------------------------------------------------------------------------
# Phase 2: GPU 1 (chip1_v11_for_gsmap.h5ad + gsMap 2.0 ldweights + quick-mode)
# ---------------------------------------------------------------------------
def build_chip1_v11_h5ad() -> tuple[Path, list[dict], float]:
    t0 = time.time()
    out_h5ad = OUT / "chip1_v11_for_gsmap.h5ad"
    dom_meta_path = OUT / "chip1_domains_meta.json"

    import torch
    sys.path.insert(0, "/mnt/tank/caoxiaohan/Project1/algorithm")
    import psg

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nBuilding chip1_v11_for_gsmap.h5ad (reproducing exact 8 chip1 PSG micro-domains on {dev})...", flush=True)

    # Load only gene names & effective ranks from cached WatSeq bank on CPU (0 VRAM!)
    bank_cpu = torch.load(CACHE_DIR / "watseq_v25_bank.pt", weights_only=False, map_location="cpu")
    bank_gene_names = list(bank_cpu.gene_names)
    bank_eff_ranks = np.asarray(bank_cpu.effective_ranks)
    G_bank = len(bank_gene_names)
    del bank_cpu

    loc2v11 = psg.load_loc_to_v11(LOC2V11_PATH)
    desc_df = pd.read_csv(GENE_DESC_TSV, sep="\t", header=None, names=["gid", "sym", "desc"], dtype=str)
    desc_map = dict(zip(desc_df["sym"], desc_df["desc"].fillna("")))
    v11_to_loc = {v: k for k, v in loc2v11.items()}
    bank_descs = [desc_map.get(v11_to_loc.get(g, ""), "") for g in bank_gene_names]

    sl = psg.load_raw_bin50(CHIP1_RAW_H5AD)
    mask_loc, bank_dst = psg.build_genotyped_gene_alignment(
        sl.loc_genes, bank_gene_names, bank_eff_ranks, slice_to_bank_map=loc2v11
    )
    sp_res = psg.compute_homotypic_specificity(
        counts=sl.counts, coords=sl.coords, genotyped_gene_mask=mask_loc,
        min_section_spots=300, top_k=60, device=dev,
    )
    dom_res = psg.aggregate_domain_programs(sp_res, domain_labels=None, n_domains=8, top_k=60)
    W_dom_b = psg.scatter_aligned_matrix_to_bank(dom_res.domain_gene_weights, bank_dst, G_bank)

    dom_annots = []
    dom_meta = []
    n_valid = int(len(sp_res.coords))
    for m in range(len(dom_res.domain_names)):
        top_g = np.argsort(-W_dom_b[m])[:60]
        fam_hits = {}
        for fname, pat in MARKER_FAMILIES.items():
            fam_hits[fname] = int(sum(1 for g in top_g if re.search(pat, bank_descs[g], re.I)))
        best_fam = max(fam_hits, key=fam_hits.get)
        tag = f"{dom_res.domain_names[m]}:{best_fam}({fam_hits[best_fam]})" if fam_hits[best_fam] >= 2 else f"{dom_res.domain_names[m]}:Mixed"
        dom_annots.append(tag)
        pct = round(100.0 * float(dom_res.domain_sizes[m]) / n_valid, 2)
        dom_meta.append({"raw_id": dom_res.domain_names[m], "name": tag, "n_spots": int(dom_res.domain_sizes[m]), "area_pct": pct})
        print(f"  {tag:24s} area={pct:5.2f}% (n={dom_res.domain_sizes[m]:5d})", flush=True)

    # Map spot raw domain_labels (D0..D7) -> full biological marker tags
    raw_to_tag = {dom_res.domain_names[m]: dom_annots[m] for m in range(len(dom_annots))}
    spot_tags = np.array([raw_to_tag[str(x)] for x in dom_res.domain_labels], dtype=object)

    # Build clean v1.1 AnnData from raw chip1_bin50.h5ad keeping all 25,533 valid spots & unique v1.1 genes
    raw_ad = ad.read_h5ad(str(CHIP1_RAW_H5AD))
    valid_mask = np.asarray(sp_res.valid_spot_mask, dtype=bool)
    assert int(valid_mask.sum()) == 25533, f"Expected 25,533 valid spots, got {int(valid_mask.sum())}"

    keep_cols = [i for i, g in enumerate(raw_ad.var_names) if str(g) in loc2v11]
    v11_names = [loc2v11[str(raw_ad.var_names[i])] for i in keep_cols]
    X_valid = raw_ad.X[valid_mask][:, keep_cols].tocsr().astype(np.float32)

    obs_df = raw_ad.obs.iloc[valid_mask].copy()
    obs_df["domain"] = pd.Categorical(spot_tags, categories=dom_annots)
    obs_df["domain_id"] = pd.Categorical(dom_res.domain_labels, categories=dom_res.domain_names)
    obs_df["section_id"] = sp_res.section_ids.astype(int)

    var_df = pd.DataFrame(index=pd.Index(v11_names, name="gene"))
    var_df["loc_id"] = [str(raw_ad.var_names[i]) for i in keep_cols]

    ad_out = ad.AnnData(X=X_valid, obs=obs_df, var=var_df)
    ad_out.obsm["spatial"] = np.asarray(sp_res.coords, dtype=np.float64)
    ad_out.write_h5ad(str(out_h5ad))
    dom_meta_path.write_text(json.dumps(dom_meta, indent=2))

    # Free GPU memory cleanly before launching gsMap subprocesses
    del raw_ad, ad_out, sp_res, dom_res, W_dom_b
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dt = time.time() - t0
    print(f"Wrote {out_h5ad} ({n_valid} spots x {len(v11_names)} v1.1 genes) in {dt:.1f}s", flush=True)
    return out_h5ad, dom_meta, dt


def phase2_gsmap(phase1_info: dict) -> dict:
    t_p2 = time.time()
    print("\n================ PHASE 2 (GPU 1): NATIVE gsMap 2.0 ON WHEAT chip1 ================", flush=True)

    # Log current GPU status before Phase 2 starts
    gpu_stat = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    print(f"GPU status entering Phase 2:\n{gpu_stat}", flush=True)

    # 2a. Prepare chip1_v11_for_gsmap.h5ad
    chip1_h5ad, dom_meta, t_prep_h5ad = build_chip1_v11_h5ad()

    # 2b. Native gsmap ldscore-weight-matrix (21 wheat chromosomes, +-25kb gene windows, 1000 KB LD)
    ld_h5ad = GS_LD_DIR / "wheat_v11_ldweights.h5ad"
    chrom_arg = ",".join(str(c) for c in range(1, 22))
    t_ld = 0.0
    if not (ld_h5ad.exists() and any(W_LD_DIR.glob("*"))):
        print("Running native gsmap ldscore-weight-matrix (21 chromosomes, +-25kb, 1000 KB LD, w_ld)...", flush=True)
        t_ld = run_gsmap_cmd(
            [
                "ldscore-weight-matrix",
                "--bfile-root", str(PLINK_DIR / "watseq_1m.{chr}"),
                "--hm3-snp-dir", str(HM3_DIR),
                "--output-dir", str(GS_LD_DIR),
                "--output-filename", "wheat_v11_ldweights",
                "--mapping-type", "bed",
                "--mapping-file", str(WHEAT_BED),
                "--feature-window-size", "25000",
                "--ld-wind", "1000",
                "--ld-unit", "KB",
                "--chromosomes", chrom_arg,
                "--no-exclude-mhc-from-regression",
                "--calculate-w-ld",
                "--w-ld-dir", str(W_LD_DIR),
            ],
            OUT / "gsmap_ldscore.log",
        )
        print(f"gsmap ldscore-weight-matrix completed in {t_ld:.1f}s -> {ld_h5ad}", flush=True)
    else:
        print(f"Reusing existing {ld_h5ad}", flush=True)

    # 2c. Native gsmap quick-mode on chip1_v11_for_gsmap.h5ad across all 12 traits
    proj_name = "wheat_chip1"
    cfg_yaml = OUT / "sumstats_wheat_12traits.yaml"
    cfg_yaml.write_text("\n".join(f"{tk}: {SUMSTATS_DIR / f'{tk}.sumstats.gz'}" for tk in CORE_12_TRAITS) + "\n")

    proj_dir = GS_WORK_DIR / proj_name
    for sub in ("spatial_ldsc", "cauchy_combination"):
        if (proj_dir / sub).exists():
            shutil.rmtree(proj_dir / sub)
    start_step = "spatial_ldsc" if (proj_dir / "latent2gene").exists() else "find_latent"

    print(f"Running native gsmap quick-mode (start={start_step}, stop=cauchy, 12 traits, GPU 1)...", flush=True)
    t_quick = run_gsmap_cmd(
        [
            "quick-mode",
            "--workdir", str(GS_WORK_DIR),
            "--project-name", proj_name,
            "--dataset-type", "spatial2D",
            "--h5ad-path", str(chip1_h5ad),
            "--data-layer", "X",
            "--annotation", "domain",
            "--snp-gene-weight-adata-path", str(ld_h5ad),
            "--w-ld-dir", str(W_LD_DIR),
            "--sumstats-config-file", str(cfg_yaml),
            "--use-gpu",
            "--memmap-tmp-dir", str(TMP),
            "--rank-read-workers", "16",
            "--ldsc-compute-workers", "16",
            "--ldsc-read-workers", "4",
            "--ldsc-gwas-workers", "4",
            "--start-step", start_step,
            "--stop-step", "cauchy",
        ],
        OUT / "gsmap_quickmode.log",
    )
    print(f"gsmap quick-mode completed in {t_quick:.1f}s", flush=True)

    # 2d. Parse Cauchy combination outputs (strictly *.domain.cauchy.csv, NOT sample_cauchy.csv!)
    c_dir = proj_dir / "cauchy_combination"
    cauchy_files = sorted(f for f in c_dir.glob("*.domain.cauchy.csv") if not f.name.endswith("sample_cauchy.csv"))
    if not cauchy_files:
        cauchy_files = sorted(f for f in c_dir.glob("*.csv*") if "sample_cauchy" not in f.name)
    assert len(cauchy_files) > 0, f"No cauchy CSV files found in {c_dir}!"

    df_cauchy = pd.concat([pd.read_csv(f) for f in cauchy_files], ignore_index=True)
    df_cauchy.to_csv(OUT / "gsmap_wheat_chip1_cauchy.csv", index=False)
    print(f"Parsed {len(cauchy_files)} Cauchy CSVs -> {len(df_cauchy)} total rows (saved to gsmap_wheat_chip1_cauchy.csv)", flush=True)

    # Build clean per-trait summary & compare against PSG v2.0
    psg_ref = json.loads(PSG_SUMMARY_JSON.read_text()) if PSG_SUMMARY_JSON.exists() else None
    n_domains = len(dom_meta)
    bonf_alpha = 0.05 / n_domains  # 0.00625
    nom_alpha = 0.05

    per_trait = {}
    neg_bonf_traits = 0
    neg_nom_traits = 0
    neg_bonf_pairs = 0
    neg_nom_pairs = 0
    grain_bonf_traits = 0
    grain_nom_traits = 0
    grain_bonf_pairs = 0
    grain_nom_pairs = 0

    for tk in CORE_12_TRAITS:
        sub = df_cauchy[df_cauchy["trait"] == tk].copy()
        dom_rows = []
        for dm in dom_meta:
            dname = dm["name"]
            m = sub[sub["annotation"].astype(str) == dname]
            if len(m) == 0:
                dom_rows.append({
                    "domain": dname, "area_pct": dm["area_pct"],
                    "p_cauchy": None, "p_median": None, "top_95_quantile": None,
                    "sig_spots": 0, "total_spots": dm["n_spots"],
                    "sig_bonf": False, "sig_nom": False,
                })
            else:
                r = m.iloc[0]
                pc = float(r["p_cauchy"])
                dom_rows.append({
                    "domain": dname,
                    "area_pct": dm["area_pct"],
                    "p_cauchy": pc,
                    "p_median": float(r["p_median"]) if "p_median" in r and pd.notna(r["p_median"]) else None,
                    "top_95_quantile": float(r["top_95_quantile"]) if "top_95_quantile" in r and pd.notna(r["top_95_quantile"]) else None,
                    "sig_spots": int(r["sig_spots"]) if "sig_spots" in r and pd.notna(r["sig_spots"]) else 0,
                    "total_spots": int(r["total_spots"]) if "total_spots" in r and pd.notna(r["total_spots"]) else dm["n_spots"],
                    "sig_bonf": bool(pc < bonf_alpha),
                    "sig_nom": bool(pc < nom_alpha),
                })

        bonf_hits = [x["domain"] for x in dom_rows if x["sig_bonf"]]
        nom_hits = [x["domain"] for x in dom_rows if x["sig_nom"]]
        min_p = min((x["p_cauchy"] for x in dom_rows if x["p_cauchy"] is not None), default=1.0)
        best_dom = min((x for x in dom_rows if x["p_cauchy"] is not None), key=lambda x: x["p_cauchy"])["domain"]

        # Optional PSG v2.0 reference for exact side-by-side table
        psg_hits = None
        if psg_ref is not None and tk in psg_ref.get("traits", {}) and "chip1" in psg_ref["traits"][tk]:
            p_doms = psg_ref["traits"][tk]["chip1"]["domains"]
            psg_hits = [
                {"domain": d["name"], "z_omni": d["z_omni"], "p_fwer": d["p_fwer"]}
                for d in p_doms if d["sig"]
            ]

        per_trait[tk] = {
            "category": phase1_info["trait_meta"][tk]["category"],
            "n_eff": phase1_info["trait_meta"][tk]["n_eff"],
            "cov_key": phase1_info["trait_meta"][tk]["cov_key"],
            "gwas_lambda_gc": phase1_info["gwas_diagnostics"][tk]["lambda_gc"],
            "gwas_max_chi2": phase1_info["gwas_diagnostics"][tk]["max_chi2"],
            "gwas_top_locus": f"{phase1_info['gwas_diagnostics'][tk]['top_chr_name']}:{phase1_info['gwas_diagnostics'][tk]['top_pos']}",
            "min_p_cauchy": min_p,
            "best_domain": best_dom,
            "n_bonf_sig": len(bonf_hits),
            "bonf_sig_domains": bonf_hits,
            "n_nom_sig": len(nom_hits),
            "nom_sig_domains": nom_hits,
            "psg_v20_chip1_fwer_sig": psg_hits,
            "domains": dom_rows,
        }

        if tk in NEG_CTRL_TRAITS:
            neg_bonf_traits += int(len(bonf_hits) > 0)
            neg_nom_traits += int(len(nom_hits) > 0)
            neg_bonf_pairs += len(bonf_hits)
            neg_nom_pairs += len(nom_hits)
        else:
            grain_bonf_traits += int(len(bonf_hits) > 0)
            grain_nom_traits += int(len(nom_hits) > 0)
            grain_bonf_pairs += len(bonf_hits)
            grain_nom_pairs += len(nom_hits)

    # Print crisp head-to-head summary table
    print("\n" + "=" * 120)
    print(f"NATIVE gsMap 2.0 ON WHEAT chip1 (25,533 spots, 8 domains, Bonf alpha={bonf_alpha:.5f}, Nom alpha=0.05)")
    print("=" * 120)
    print(f"{'Trait':15s} | {'Cat':9s} | {'N':4s} | {'lamGC':5s} | {'maxChi2':7s} | {'min_p_cauchy':12s} | {'Bonf(8)':7s} | {'Nom':3s} | {'Best Domain'}")
    print("-" * 120)
    for tk in CORE_12_TRAITS:
        t = per_trait[tk]
        print(
            f"{tk:15s} | {t['category']:9s} | {t['n_eff']:4d} | {t['gwas_lambda_gc']:5.3f} | "
            f"{t['gwas_max_chi2']:7.1f} | {t['min_p_cauchy']:12.3e} | {t['n_bonf_sig']:2d}/8    | "
            f"{t['n_nom_sig']:2d}  | {t['best_domain']}"
        )
    print("=" * 120)
    print(
        f"Negative Controls (4 traits, 32 pairs): "
        f"Bonf FPs = {neg_bonf_traits}/4 traits ({neg_bonf_pairs}/32 pairs) | "
        f"Nominal FPs = {neg_nom_traits}/4 traits ({neg_nom_pairs}/32 pairs)"
    )
    print(
        f"Grain Traits      (8 traits, 64 pairs): "
        f"Bonf Hits = {grain_bonf_traits}/8 traits ({grain_bonf_pairs}/64 pairs) | "
        f"Nominal Hits = {grain_nom_traits}/8 traits ({grain_nom_pairs}/64 pairs)"
    )

    return {
        "chip1_h5ad": str(chip1_h5ad),
        "ldweights_h5ad": str(ld_h5ad),
        "cauchy_csv": str(OUT / "gsmap_wheat_chip1_cauchy.csv"),
        "n_domains": n_domains,
        "bonf_alpha": bonf_alpha,
        "nom_alpha": nom_alpha,
        "domains_meta": dom_meta,
        "aggregate_metrics": {
            "neg_ctrl_n_traits": len(NEG_CTRL_TRAITS),
            "neg_ctrl_bonf_fp_traits": neg_bonf_traits,
            "neg_ctrl_bonf_fp_pairs": neg_bonf_pairs,
            "neg_ctrl_nom_fp_traits": neg_nom_traits,
            "neg_ctrl_nom_fp_pairs": neg_nom_pairs,
            "grain_n_traits": len(GRAIN_TRAITS),
            "grain_bonf_hit_traits": grain_bonf_traits,
            "grain_bonf_hit_pairs": grain_bonf_pairs,
            "grain_nom_hit_traits": grain_nom_traits,
            "grain_nom_hit_pairs": grain_nom_pairs,
        },
        "per_trait": per_trait,
        "timing": {
            "prep_chip1_v11_h5ad_s": round(t_prep_h5ad, 1),
            "gsmap_ldscore_weight_matrix_s": round(t_ld, 1),
            "gsmap_quickmode_cauchy_12traits_s": round(t_quick, 1),
            "phase2_total_s": round(time.time() - t_p2, 1),
        },
    }


def main() -> None:
    t_start = time.time()
    p1 = phase1_plink_and_gcta()
    p2 = phase2_gsmap(p1)
    total_s = round(time.time() - t_start, 1)

    summary = {
        "script": "/mnt/tank/caoxiaohan/Project1/algorithm/scripts/06_gate2_wheat_gsmap_baseline.py",
        "phase1_gwas": p1,
        "phase2_gsmap": p2,
        "total_elapsed_seconds": total_s,
    }
    out_json = OUT / "wheat_gsmap_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n=== STEP 2 COMPLETE in {total_s:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
