"""
Gate 2: Real Wheat WatSeq (N = 1,051) + 3 Independent GSE298021 Stereo-seq Chips
================================================================================
Executes:
  Stage A: Build & cache 21-chromosome WatSeq PSG v2.5 GeneBasisBank (once -> /mnt/tank).
  Stage B: Per-chip blind homotypic specificity + unsupervised micro-domains on chip1, chip2, chip4.
  Stage C: Negative-control stop-gate (Awns [B1 p=1.9e-126], PH, Hd, seedling YR) across 3 chips.
  Stage D: Dual-cohort grain mapping (UK JIC 2010 pure landraces + China Quzhou 2022 + DFW14
           protein/starch/hardness), cross-chip consistency, bivariate r_g, and GFBLUP delta_partial_r.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tarfile
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "64")
os.environ.setdefault("OMP_NUM_THREADS", "64")

sys.path.insert(0, "/mnt/tank/caoxiaohan/Project1/algorithm")
import psg
from psg.genetics import _normalize_grm_t

DATA = Path("/mnt/tank/caoxiaohan/Project1/data/wheat")
GENO_ROOT = Path("/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/genotype/watseq")
CACHE_DIR = Path("/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/cache")
OUT = Path("/mnt/tank/caoxiaohan/Project1/results/gate2_wheat")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

CHIPS = [
    ("chip1", "GSM9004714_D02266A4_chip1_bin50.h5ad"),
    ("chip2", "GSM9004715_D02263D4_chip2_bin50.h5ad"),
    ("chip4", "GSM9004713_D02266B1_chip4_bin50.h5ad"),
]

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
# Pure-stdlib XLSX reader (zero openpyxl dependency)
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


def parse_watseq_metadata_and_phenotypes(vcf_iids: list[str]) -> tuple[pd.DataFrame, dict[str, dict]]:
    """
    Align WatSeq S1 metadata (827 Landraces AG1..AG7 + 223 Modern + 1 CS = 1,051)
    and extract dual-cohort grain traits + 4 negative controls aligned strictly to `vcf_iids`.
    """
    N = len(vcf_iids)
    iid_to_idx = {iid: i for i, iid in enumerate(vcf_iids)}

    # 1. MOESM4_ESM Sheet S1 (row 1 is header, row 2.. are 1,051 accessions)
    s1_rows = read_xlsx_rows(DATA / "watseq/springer_esm/41586_2024_7682_MOESM4_ESM.xlsx", sheet_name="S1")
    hdr = s1_rows[1]
    s1_df = pd.DataFrame([r[: len(hdr)] + [""] * max(0, len(hdr) - len(r)) for r in s1_rows[2:]], columns=hdr)
    s1_df = s1_df[s1_df["Accession name"].str.strip() != ""].reset_index(drop=True)

    # Exact case-sensitive alignment first (prevents 'Claire' vs 'claire' collision!)
    # Match GRU StorCode (WATDE*, WGED*, PANG*) and Accession name to VCF IIDs
    stor_to_vcf = {}
    name_to_vcf = {}
    group_arr = np.array(["Unknown"] * N, dtype=object)
    is_landrace = np.zeros(N, dtype=bool)
    is_modern = np.zeros(N, dtype=bool)

    for row in s1_df.itertuples(index=False):
        acc = str(row[0]).strip()
        stor = str(row[2]).strip()
        grp = str(row[11]).strip()
        idx = None
        if stor in iid_to_idx:
            idx = iid_to_idx[stor]
        elif acc in iid_to_idx:
            idx = iid_to_idx[acc]
        else:
            # Handle WATDE0001 -> WATDE0001 or stripped spaces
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
            group_arr[idx] = grp
            if grp.startswith("AG"):
                is_landrace[idx] = True
            elif grp.lower().startswith("modern"):
                is_modern[idx] = True

    meta = pd.DataFrame({"iid": vcf_iids, "group": group_arr, "is_landrace": is_landrace, "is_modern": is_modern})
    print(f"Aligned WatSeq S1 metadata: Landraces(AG1-7)={int(is_landrace.sum())}, Modern={int(is_modern.sum())}, Total={N}", flush=True)

    traits: dict[str, dict] = {}

    # 2. China Quzhou 2022 cohort (uses exact VCF IIDs!)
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

    # 3. UK JIC pure historical Watkins landraces (WISP_10, DFW_14, WGIN_06 via StoreCode)
    jic_path = DATA / "watseq/phenotype/Watkins_Collection_WGIN_WISP_DFW_watseq_phenotype_data_JIC.xlsx"

    def extract_jic_sheet(sname: str, col_map: dict[str, tuple[str, str, str | None]]):
        rws = read_xlsx_rows(jic_path, sheet_name=sname)
        # Find header row containing StoreCode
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

    # 4. Seedling Yellow Rust negative control (Watkins + Modern)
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

    for k, d in traits.items():
        n_ok = int(np.isfinite(d["y"]).sum())
        n_lr = int((np.isfinite(d["y"]) & is_landrace).sum())
        print(f"  Trait {k:15s} [{d['category']:10s}]: N_eff={n_ok:4d} (Landrace={n_lr:3d}, Modern={n_ok-n_lr:3d})", flush=True)
    return meta, traits


def subset_bank_to_samples(bank: psg.GeneBasisBank, idx: np.ndarray) -> psg.GeneBasisBank:
    """Fast O(1) cohort-subsetting of a pre-built GeneBasisBank without recomputing SVD."""
    dev = bank.U_cat.device
    idx_t = torch.as_tensor(idx, dtype=torch.long, device=dev)
    U_sub = bank.U_cat[idx_t]
    U_sub = U_sub - U_sub.mean(dim=0, keepdim=True)
    K_sub = _normalize_grm_t(bank.K_bg[idx_t][:, idx_t])
    chr_K_sub = {ch: _normalize_grm_t(Kc[idx_t][:, idx_t]) for ch, Kc in bank.chr_K_bg.items()}
    ev, ec = torch.linalg.eigh(K_sub)
    k_pc = min(bank.top_pcs.shape[1], len(idx) - 2)
    pcs_sub = ec[:, -k_pc:].detach().cpu().numpy().astype(np.float64)
    return psg.GeneBasisBank(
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
        K_bg=K_sub,
        chr_K_bg=chr_K_sub,
        chr_bg_weights=bank.chr_bg_weights,
        top_pcs=pcs_sub,
        n_samples=len(idx),
    )


def main() -> None:
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Gate 2: Real Wheat WatSeq + 3 Independent Chips (PSG v{psg.__version__}, {dev}) ===", flush=True)

    loc2v11 = psg.load_loc_to_v11(DATA / "processed/annot/loc_v21_v11_unique.tsv")
    desc_df = pd.read_csv("/mnt/tank/caoxiaohan/Project1/results/gate0/wheat_gene_info_4565.tsv", sep="\t", header=None, names=["gid", "sym", "desc"], dtype=str)
    desc_map = dict(zip(desc_df["sym"], desc_df["desc"].fillna("")))
    triads_df = pd.read_csv(DATA / "processed/annot/triads_Evans2022_Ensembl_v11.tsv", sep="\t")

    # Collect union of v1.1 genes present on any chip OR in 1:1:1 triads
    raw_slices = {}
    slice_v11_union = set(triads_df["A"]).union(triads_df["B"]).union(triads_df["D"])
    for cname, fname in CHIPS:
        sl = psg.load_raw_bin50(DATA / "processed/h5ad" / fname)
        raw_slices[cname] = sl
        for loc in sl.loc_genes:
            v11 = loc2v11.get(str(loc))
            if v11 is not None:
                slice_v11_union.add(v11)

    cis_beds = psg.open_chromosome_beds(GENO_ROOT, subdir="cis")
    bg_beds = psg.open_chromosome_beds(GENO_ROOT, subdir="bg")
    vcf_iids = cis_beds["1A"].fam["iid"].tolist()

    meta, traits = parse_watseq_metadata_and_phenotypes(vcf_iids)
    windows = psg.build_gene_windows(
        DATA / "processed/annot/wheat_gene_coords.tsv",
        keep_genes=list(slice_v11_union),
        window_bp=25_000,
    )
    print(f"Target Wheat v1.1 gene panel: G={len(windows.gene)} genes across 21 chromosomes", flush=True)

    # ------------------------------------------------------------------
    # Stage A: Build or Load Cached 21-Chr WatSeq GeneBasisBank
    # ------------------------------------------------------------------
    bank_cache = CACHE_DIR / "watseq_v25_bank.pt"
    if bank_cache.exists():
        print(f"Loading cached WatSeq v2.5 GeneBasisBank from {bank_cache}...", flush=True)
        bank = torch.load(bank_cache, weights_only=False, map_location=dev)
    else:
        t_b = time.time()
        K_global, chr_K_bg, chr_m = psg.per_chrom_background_grms_from_beds(bg_beds, min_maf=0.05, device=dev)
        lazy_g = psg.LazyGeneWindows(cis_beds, windows, max_snps=1500)
        mids = 0.5 * (windows.start + windows.end)
        bank = psg.build_gene_basis_bank(
            gene_genotypes=lazy_g,
            gene_names=windows.gene.tolist(),
            chroms=windows.chrom.tolist(),
            gene_mids=mids,
            gene_lengths=windows.gene_length,
            K_bg=K_global,
            chr_K_bg=chr_K_bg,
            chr_bg_weights=chr_m,
            min_maf=0.02,
            max_missing=0.10,
            max_het=0.02,
            alpha_damping=0.40,
            max_ld_bp=5_000_000.0,
            device=dev,
        )
        torch.save(bank, bank_cache)
        print(f"Built & cached WatSeq GeneBasisBank ({int((bank.effective_ranks>0).sum())}/{len(bank.gene_names)} active) in {time.time()-t_b:.1f}s", flush=True)

    G_bank = len(bank.gene_names)

    # ------------------------------------------------------------------
    # Stage B: Independent Spatial Micro-Domains on chip1, chip2, chip4 (ZERO shared-H!)
    # ------------------------------------------------------------------
    chip_data = {}
    v11_to_loc = {v: k for k, v in loc2v11.items()}
    bank_descs = [desc_map.get(v11_to_loc.get(g, ""), "") for g in bank.gene_names]

    print("\n=== Stage B: Per-Chip Blind Homotypic Micro-Domains (v2.5) ===", flush=True)
    for cname, _ in CHIPS:
        t_c = time.time()
        sl = raw_slices[cname]
        mask_loc, bank_dst = psg.build_genotyped_gene_alignment(
            sl.loc_genes, bank.gene_names, bank.effective_ranks, slice_to_bank_map=loc2v11
        )
        sp_res = psg.compute_homotypic_specificity(
            counts=sl.counts, coords=sl.coords, genotyped_gene_mask=mask_loc,
            min_section_spots=300, top_k=60, device=dev,
        )
        dom_res = psg.aggregate_domain_programs(sp_res, domain_labels=None, n_domains=8, top_k=60)

        W_dom_b = psg.scatter_aligned_matrix_to_bank(dom_res.domain_gene_weights, bank_dst, G_bank)
        W_spot_b = psg.scatter_aligned_matrix_to_bank(sp_res.spot_weights, bank_dst, G_bank)
        umi_b = psg.scatter_aligned_matrix_to_bank(sp_res.global_gene_umi, bank_dst, G_bank).astype(np.float64)
        ef_b = psg.scatter_aligned_matrix_to_bank(sp_res.global_expr_frac, bank_dst, G_bank).astype(np.float64)

        # Auto-label each cluster biologically via top-60 marker family composition (purely descriptive!)
        dom_annots = []
        for m in range(len(dom_res.domain_names)):
            top_g = np.argsort(-W_dom_b[m])[:60]
            fam_hits = {}
            for fname, pat in MARKER_FAMILIES.items():
                fam_hits[fname] = int(sum(1 for g in top_g if re.search(pat, bank_descs[g], re.I)))
            best_fam = max(fam_hits, key=fam_hits.get)
            tag = f"{dom_res.domain_names[m]}:{best_fam}({fam_hits[best_fam]})" if fam_hits[best_fam] >= 2 else f"{dom_res.domain_names[m]}:Mixed"
            dom_annots.append(tag)
        r_umi = float(np.corrcoef(np.linalg.norm(sp_res.spot_weights, axis=1), np.log10(sp_res.raw_library_size))[0, 1])
        print(f"  {cname} ({len(sp_res.coords)} spots, {time.time()-t_c:.1f}s, r_UMI={r_umi:+.4f}):", flush=True)
        for m, tag in enumerate(dom_annots):
            pct = 100.0 * dom_res.domain_sizes[m] / len(sp_res.coords)
            print(f"    {tag:24s} area={pct:5.1f}% (n={dom_res.domain_sizes[m]:5d})", flush=True)

        chip_data[cname] = {
            "sp": sp_res, "dom": dom_res, "annots": dom_annots,
            "W_dom": W_dom_b, "W_spot": W_spot_b, "umi": umi_b, "ef": ef_b,
            "bank_dst": bank_dst,
        }

    # ------------------------------------------------------------------
    # Stage C & D: Negative Controls (Stop-Gate) + Dual-Cohort Grain Traits across 3 Chips!
    # ------------------------------------------------------------------
    print("\n=== Stage C & D: Real WatSeq Phenotype Mapping Across 3 Independent Chips ===", flush=True)
    all_results = {}
    trait_order = [
        # Negative controls first (Gate 2.1)
        "UK_Awns", "UK_PH", "CN_PH", "UK_Hd", "CN_Hd", "UK_YR_Seedling",
        # Dual-cohort grain morphology & weight (Gate 2.2)
        "UK_GLng", "UK_GWid", "UK_GW",
        "CN_GLng", "CN_GWid", "CN_GW",
        # Grain composition positive biological controls
        "UK_Gprot", "UK_GStarch", "UK_GHrd",
    ]

    # Keep at most 1 cohort subset engine in VRAM at a time (avoids holding 7 x 3.2 GiB copies of U_cat!)
    curr_mask_key = None
    sub_b = None
    eng = None
    for tkey in trait_order:
        td = traits[tkey]
        y_full = td["y"]
        cov_key = td["cov_key"]
        valid = np.isfinite(y_full)
        X_cov_full = None
        if cov_key is not None and cov_key in traits:
            c_arr = traits[cov_key]["y"]
            valid = valid & np.isfinite(c_arr)
            X_cov_full = c_arr[valid][:, None]
        idx = np.flatnonzero(valid)
        if len(idx) < 200:
            continue
        mask_key = idx.tobytes()
        if mask_key != curr_mask_key:
            del sub_b, eng
            torch.cuda.empty_cache()
            sub_b = subset_bank_to_samples(bank, idx)
            eng = psg.DualREMLScoreEngine(sub_b)
            curr_mask_key = mask_key
        y_sub = y_full[idx]

        t_res_chips = {}
        print(f"\n--- {tkey} [{td['category']}] (N={len(idx)}, cohort={td['cohort']}) ---", flush=True)
        for cname, _ in CHIPS:
            cd = chip_data[cname]
            res = eng.map_trait(
                y_sub, cd["W_dom"], spot_weights=cd["W_spot"], X_cov=X_cov_full,
                global_gene_umi=cd["umi"], global_expr_frac=cd["ef"],
                decouple_major=True, major_z_thresh=8.5, n_perm=1000, seed=42,
            )
            mp = res.major_peaks
            mp_str = (
                ", ".join(f"{g}(Z={z:.1f},PVE={100*pv:.1f}%)" for g, z, pv in zip(mp.peak_gene_names, mp.peak_z_scores, mp.peak_pve))
                if (mp is not None and len(mp.peak_gene_names) > 0)
                else "none"
            )
            top_order = np.argsort(-res.domain_z)[:3]
            top_str = " | ".join(
                f"{cd['annots'][m]} Z={res.domain_z[m]:+.2f} (pFWER={res.domain_p_fwer[m]:.3f}{'*' if res.domain_significant[m] else ''})"
                for m in top_order
            )
            n_sp_sig = int(res.spot_significant.sum()) if res.spot_significant is not None else 0
            print(f"  {cname}: h2_bg={res.null_h2_bg:.2f} | MajorPeaks=[{mp_str}] | SigSpots={n_sp_sig} | {top_str}", flush=True)

            t_res_chips[cname] = {
                "n_samples": int(len(idx)),
                "null_h2_bg": round(float(res.null_h2_bg), 4),
                "major_peaks": [
                    {"gene": g, "z": round(float(z), 2), "pve": round(float(pv), 4)}
                    for g, z, pv in zip(mp.peak_gene_names, mp.peak_z_scores, mp.peak_pve)
                ] if mp is not None else [],
                "domains": [
                    {
                        "name": cd["annots"][m],
                        "area_pct": round(100.0 * float(cd["dom"].domain_sizes[m]) / len(cd["sp"].coords), 2),
                        "z_omni": round(float(res.domain_z[m]), 3),
                        "z_lin": round(float(res.domain_z_linear[m]), 3),
                        "z_quad": round(float(res.domain_z_quad[m]), 3),
                        "p_nom": round(float(res.domain_p_nominal[m]), 4),
                        "p_fwer": round(float(res.domain_p_fwer[m]), 4),
                        "sig": bool(res.domain_significant[m]),
                    }
                    for m in range(len(cd["annots"]))
                ],
                "sig_spots": n_sp_sig,
            }
            if cname == "chip1":
                # Save gene competitive Z scores for silenced target rescue & cross-trait analysis
                t_res_chips["_gene_z"] = res.gene_z_competitive
        all_results[tkey] = t_res_chips

    del sub_b, eng
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage D2: Within-Landrace GFBLUP CV & Bivariate Spatial Covariance (chip1)
    # ------------------------------------------------------------------
    print("\n=== Stage D2: Orthogonal GFBLUP CV & Bivariate Spatial r_g (chip1) ===", flush=True)
    gfblup_summary = {}
    cd1 = chip_data["chip1"]
    for tkey in ["UK_GW", "UK_GWid", "UK_GLng", "UK_Gprot", "UK_GStarch", "CN_GW", "CN_GWid", "CN_GLng"]:
        td = traits[tkey]
        valid = np.isfinite(td["y"])
        if td["cov_key"] and td["cov_key"] in traits:
            valid &= np.isfinite(traits[td["cov_key"]]["y"])
        idx = np.flatnonzero(valid)
        sub_b = subset_bank_to_samples(bank, idx)
        Xc = np.hstack([sub_b.top_pcs, traits[td["cov_key"]]["y"][idx][:, None]]) if td["cov_key"] else sub_b.top_pcs
        cl = meta["group"].to_numpy()[idx] if tkey.startswith("UK_") else None
        gf = psg.evaluate_gfblup_cv(sub_b, td["y"][idx], cd1["W_dom"], X_cov=Xc, cluster_labels=cl, n_folds=5)
        del sub_b
        torch.cuda.empty_cache()
        gfblup_summary[tkey] = {
            "n": int(len(idx)),
            "r_gblup": round(gf.r_gblup, 4),
            "r_gfblup": round(gf.r_gfblup, 4),
            "delta_r": round(gf.delta_r, 4),
            "partial_r_gblup": round(gf.partial_r_gblup, 4),
            "partial_r_gfblup": round(gf.partial_r_gfblup, 4),
            "delta_partial_r": round(gf.delta_partial_r, 4),
            "p_paired": round(gf.paired_pvalue, 4),
        }
        print(f"  GFBLUP {tkey:10s}: partial_r {gf.partial_r_gblup:.4f} -> {gf.partial_r_gfblup:.4f} (delta={gf.delta_partial_r:+.4f}, p={gf.paired_pvalue:.4f})", flush=True)

    biv_summary = {}
    for ta, tb in [("UK_GLng", "UK_GWid"), ("UK_GW", "UK_GWid"), ("UK_GW", "UK_GLng"), ("UK_Gprot", "UK_GStarch"), ("CN_GLng", "CN_GWid")]:
        biv = psg.estimate_bivariate_domain_covariance(
            bank, traits[ta]["y"], traits[tb]["y"], cd1["W_dom"], X_cov=bank.top_pcs, n_perm=500, n_param_null=500
        )
        biv_summary[f"{ta}_vs_{tb}"] = {
            "n_overlap": int(biv.n_overlap),
            "null_rg_bg": round(float(biv.null_rg_bg), 3),
            "domains": [
                {
                    "name": cd1["annots"][m],
                    "rg": None if np.isnan(biv.domain_rg[m]) else round(float(biv.domain_rg[m]), 3),
                    "co_param_z": round(float(biv.co_param_z[m]), 2) if biv.co_param_z is not None else None,
                    "co_param_p": round(float(biv.co_param_p[m]), 4) if biv.co_param_p is not None else None,
                }
                for m in range(len(cd1["annots"]))
            ],
        }
        top_b = np.argmax(np.abs(biv.co_param_z)) if biv.co_param_z is not None else 0
        print(f"  Biv {ta} vs {tb} (N={biv.n_overlap}, bg_rg={biv.null_rg_bg:+.2f}): top={cd1['annots'][top_b]} Z={biv.co_param_z[top_b]:+.2f} (p={biv.co_param_p[top_b]:.4f}, rg={biv.domain_rg[top_b]})", flush=True)

    # Strip internal numpy arrays before JSON dump
    clean_trait_res = {
        tk: {k: v for k, v in d.items() if not k.startswith("_")}
        for tk, d in all_results.items()
    }
    report_obj = {
        "n_bank_genes": G_bank,
        "n_active_bank_genes": int((bank.effective_ranks > 0).sum()),
        "traits": clean_trait_res,
        "gfblup": gfblup_summary,
        "bivariate": biv_summary,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (OUT / "gate2_wheat_summary.json").write_text(json.dumps(report_obj, indent=2))
    print(f"\n=== GATE 2 WHEAT COMPLETE in {time.time() - t0:.1f}s -> {OUT / 'gate2_wheat_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
