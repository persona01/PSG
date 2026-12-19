"""
Gate 2 Extension: PSG v2.0 Multi-Scale Top-K (60/200/300/500) x (n_domains=5 vs 8)
+ Standard 2-Kernel REML GFBLUP (5-fold CV & Leave-AG-Cluster-Out CV, Zero Leakage)
on Real Wheat WatSeq (N = 1,051) x 3 Independent GSE298021 Stereo-seq Chips
==================================================================================
Zero-VRAM-leak discipline:
  - Master watseq_v25_bank.pt is loaded with map_location="cpu" (never placed on GPU).
  - Cohort subsets are sliced & centered on CPU first, moving ONLY 1 active cohort
    to CUDA at a time (~2.2-3.1 GB VRAM), then immediately freed via
    `del sub_b, eng; gc.collect(); torch.cuda.empty_cache()`.
  - Candidate feature kernels for 2-Kernel GFBLUP slice ONLY non-zero active gene
    columns on CPU (< 80 MB VRAM).
  - Peak GPU 1 VRAM stays strictly < 5 GB.
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import tarfile
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import optimize, stats
import torch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")

OUT = Path("/mnt/tank/caoxiaohan/Project1/results/gate2_wheat_multiscale")
TMP_DIR = OUT / "tmp"
OUT.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP_DIR)

sys.path.insert(0, "/mnt/tank/caoxiaohan/Project1/algorithm")
import psg
from psg.genetics import (
    _generate_within_chrom_circular_shifts,
    _normalize_grm_t,
    _prepare_orthonormal_nullspace,
    _quantile_spline_basis,
    deduplicate_target_weights_ld,
)
from psg.spatial import (
    _build_dual_priority_peer_graph,
    _compute_logcp10k_svd_embedding,
    _compute_stabilized_library_depth,
    split_connected_sections,
)

DATA = Path("/mnt/tank/caoxiaohan/Project1/data/wheat")
GENO_ROOT = Path("/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/genotype/watseq")
CACHE_DIR = Path("/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/cache")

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

NEG_CONTROLS = ["UK_Awns", "UK_PH", "CN_PH", "UK_Hd", "CN_Hd", "UK_YR_Seedling"]
GRAIN_MORPH = ["UK_GLng", "UK_GWid", "UK_GW", "CN_GLng", "CN_GWid", "CN_GW"]
GRAIN_COMP = ["UK_Gprot", "UK_GStarch", "UK_GHrd"]
ALL_15_TRAITS = NEG_CONTROLS + GRAIN_MORPH + GRAIN_COMP
GFBLUP_TRAITS = ["UK_GW", "UK_GWid", "UK_GLng", "UK_Gprot", "UK_GStarch", "UK_GHrd", "CN_GW", "CN_GWid", "CN_GLng"]

MAP_SCALES = [60, 200, 300, 500]
GFBLUP_SCALES = [300, 500, 1500]
ALL_SCALES = sorted(set(MAP_SCALES + GFBLUP_SCALES))
N_DOMAINS_LIST = [5, 8]


# ---------------------------------------------------------------------------
# Pure-stdlib XLSX reader & WatSeq phenotype alignment (reused from 04_gate2)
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
    N = len(vcf_iids)
    iid_to_idx = {iid: i for i, iid in enumerate(vcf_iids)}

    s1_rows = read_xlsx_rows(DATA / "watseq/springer_esm/41586_2024_7682_MOESM4_ESM.xlsx", sheet_name="S1")
    hdr = s1_rows[1]
    s1_df = pd.DataFrame([r[: len(hdr)] + [""] * max(0, len(hdr) - len(r)) for r in s1_rows[2:]], columns=hdr)
    s1_df = s1_df[s1_df["Accession name"].str.strip() != ""].reset_index(drop=True)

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

    for k in ALL_15_TRAITS:
        d = traits[k]
        n_ok = int(np.isfinite(d["y"]).sum())
        n_lr = int((np.isfinite(d["y"]) & is_landrace).sum())
        print(f"  Trait {k:15s} [{d['category']:10s}]: N_eff={n_ok:4d} (Landrace={n_lr:3d}, Modern={n_ok-n_lr:3d})", flush=True)
    return meta, traits


# ---------------------------------------------------------------------------
# Zero-VRAM-leak CPU->GPU cohort subsetter
# ---------------------------------------------------------------------------
def subset_bank_cpu_to_device(
    bank_cpu: psg.GeneBasisBank,
    idx: np.ndarray,
    target_device: str | torch.device = "cuda",
) -> psg.GeneBasisBank:
    """
    Slice and center U_cat on CPU first, then move ONLY the single active cohort
    to `target_device` (~1.8-3.1 GB VRAM). Master `bank_cpu` stays 100% on CPU.
    """
    idx_cpu = torch.as_tensor(idx, dtype=torch.long, device="cpu")
    U_sub_cpu = bank_cpu.U_cat[idx_cpu].clone()
    U_sub_cpu -= U_sub_cpu.mean(dim=0, keepdim=True)

    K_sub_cpu = _normalize_grm_t(bank_cpu.K_bg[idx_cpu][:, idx_cpu])
    chr_K_sub_cpu = {ch: _normalize_grm_t(Kc[idx_cpu][:, idx_cpu]) for ch, Kc in bank_cpu.chr_K_bg.items()}
    _, ec = torch.linalg.eigh(K_sub_cpu)
    k_pc = min(bank_cpu.top_pcs.shape[1], len(idx) - 2)
    pcs_sub = ec[:, -k_pc:].numpy().astype(np.float64)

    dev = torch.device(target_device)
    U_sub = U_sub_cpu.to(dev, non_blocking=False)
    del U_sub_cpu
    K_sub = K_sub_cpu.to(dev)
    chr_K_sub = {ch: Kc.to(dev) for ch, Kc in chr_K_sub_cpu.items()}
    w_blk = bank_cpu.ld_block_weights.to(dev)

    return psg.GeneBasisBank(
        U_cat=U_sub,
        col_offsets=bank_cpu.col_offsets,
        gene_names=bank_cpu.gene_names,
        chroms=bank_cpu.chroms,
        subgenomes=bank_cpu.subgenomes,
        effective_ranks=bank_cpu.effective_ranks,
        gene_mids=bank_cpu.gene_mids,
        gene_lengths=bank_cpu.gene_lengths,
        n_snps_per_gene=bank_cpu.n_snps_per_gene,
        gene_ld_scores=bank_cpu.gene_ld_scores,
        local_ld_csr=bank_cpu.local_ld_csr,
        ld_block_weights=w_blk,
        ld_block_ids=bank_cpu.ld_block_ids,
        K_bg=K_sub,
        chr_K_bg=chr_K_sub,
        chr_bg_weights=bank_cpu.chr_bg_weights,
        top_pcs=pcs_sub,
        n_samples=len(idx),
    )


# ---------------------------------------------------------------------------
# Stage 1: Single-Pass Multi-Scale Homotypic Specificity + Multi-Resolution Ward
# ---------------------------------------------------------------------------
def build_multiscale_chip_programs(
    sl: psg.RawSpatialSlice,
    mask_loc: np.ndarray,
    bank_dst: np.ndarray,
    G_bank: int,
    bank_descs: list[str],
    scales: list[int],
    n_domains_list: list[int],
    device: str = "cuda",
    min_section_spots: int = 300,
    eb_alpha: float = 1.5,
    spot_chunk_size: int = 2048,
) -> dict:
    """
    Compute A_peer, embedding, and Ward domain labels (n_domains in [5, 8]) ONCE
    per chip, then in ONE chunked pass over full EB specificity scores extract
    apples-to-apples domain programs W_dom for every `top_k` in `scales`.
    Mathematically identical to calling `compute_homotypic_specificity(top_k=K)`
    + `aggregate_domain_programs(n_domains=M, top_k=K)` for each (M, K).
    """
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.neighbors import kneighbors_graph

    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    pts_all = np.asarray(sl.coords, dtype=np.float64)
    C_all = sl.counts.tocsr()
    raw_lib_all = np.asarray(C_all.sum(axis=1)).ravel().astype(np.float64)

    sec_all, valid_spot_mask = split_connected_sections(pts_all, max_radius=None, min_spots=min_section_spots)
    valid_spot_mask = valid_spot_mask & (raw_lib_all > 0)
    pts = pts_all[valid_spot_mask]
    sec_ids = sec_all[valid_spot_mask]
    raw_lib = raw_lib_all[valid_spot_mask]
    sub_counts = C_all[valid_spot_mask].tocsr()
    gene_totals_valid = np.asarray(sub_counts.sum(axis=0)).ravel().astype(np.float64)

    stab_lib = _compute_stabilized_library_depth(sub_counts, raw_lib, gene_totals_valid, storage_cap_quantile=0.995)
    emb = _compute_logcp10k_svd_embedding(sub_counts, stab_lib, n_pcs=20, device=dev)
    A_peer = _build_dual_priority_peer_graph(
        coords=pts, section_ids=sec_ids, embedding=emb,
        k_anchor=120, k_homo=20, local_bonus=0.12, global_rescue_cos=0.45, device=dev,
    )
    torch.cuda.empty_cache()

    A_sq = A_peer.copy()
    A_sq.data = A_sq.data ** 2
    n_eff_peer = 1.0 / np.maximum(np.asarray(A_sq.sum(axis=1)).ravel().astype(np.float64), 1e-8)
    A_scaled = A_peer.multiply(n_eff_peer[:, None]).tocsr().astype(np.float32)

    kept_gene_indices = np.flatnonzero(mask_loc)
    n_valid = pts.shape[0]
    n_out_genes = len(kept_gene_indices)

    C_geno = sub_counts[:, kept_gene_indices].tocsr().astype(np.float32)
    C_geno_bin = (C_geno > 0).astype(np.float32)
    global_gene_umi = np.asarray(C_geno.sum(axis=0)).ravel().astype(np.float64)
    total_stab_umi = max(float(stab_lib.sum()), 1.0)
    p_global = (global_gene_umi / total_stab_umi).astype(np.float32)
    global_expr_frac = np.asarray(C_geno_bin.mean(axis=0)).ravel().astype(np.float64)
    ef_global_32 = global_expr_frac.astype(np.float32)
    pooled_lib = (A_scaled @ stab_lib.astype(np.float32)).astype(np.float32)

    # Fit Ward clustering on homotypic-denoised unit embeddings (identical to spatial.py)
    emb_norm = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    emb_den = (A_peer @ emb_norm).astype(np.float32)
    emb_den /= np.maximum(np.linalg.norm(emb_den, axis=1, keepdims=True), 1e-8)
    k_eff = min(15, max(2, n_valid - 1))
    conn = kneighbors_graph(emb_den, n_neighbors=k_eff, include_self=False)
    conn = 0.5 * (conn + conn.T)

    dom_meta = {}
    dom_sums = {}
    for nd in n_domains_list:
        clust = AgglomerativeClustering(n_clusters=int(nd), connectivity=conn, linkage="ward")
        codes = clust.fit_predict(emb_den)
        cnts = np.bincount(codes, minlength=int(nd))
        order = np.argsort(-cnts)
        remap = np.empty(int(nd), dtype=np.int32)
        remap[order] = np.arange(int(nd), dtype=np.int32)
        remapped = remap[codes]
        labels = np.array([f"D{c}" for c in remapped], dtype=str)
        names = [f"D{c}" for c in range(int(nd))]
        sizes = np.array([int((remapped == c).sum()) for c in range(int(nd))], dtype=np.int64)
        onehot = np.zeros((n_valid, int(nd)), dtype=np.float32)
        onehot[np.arange(n_valid), remapped] = 1.0
        dom_meta[nd] = {"names": names, "labels": labels, "codes": remapped, "sizes": sizes, "onehot": onehot}
        dom_sums[nd] = {K: np.zeros((int(nd), n_out_genes), dtype=np.float64) for K in scales}

    max_K = min(max(scales), n_out_genes)
    alpha0 = np.float32(eb_alpha)

    for s0 in range(0, n_valid, int(spot_chunk_size)):
        s1 = min(n_valid, s0 + int(spot_chunk_size))
        bsz = s1 - s0
        C_blk = (A_scaled[s0:s1] @ C_geno).toarray().astype(np.float32)
        ef_blk = (A_peer[s0:s1] @ C_geno_bin).toarray().astype(np.float32)
        mu_blk = pooled_lib[s0:s1, None] * p_global[None, :]
        score_blk = np.log2((C_blk + alpha0) / (mu_blk + alpha0))
        score_blk = np.where((score_blk > 0.0) & (ef_blk > ef_global_32[None, :]), score_blk, 0.0)

        # One argpartition + sort on top max_K gives exact Top-K for every K <= max_K!
        part_idx = np.argpartition(-score_blk, kth=max_K - 1, axis=1)[:, :max_K]
        rr = np.arange(bsz)[:, None]
        part_vals = np.maximum(score_blk[rr, part_idx], 0.0)
        ord_sub = np.argsort(-part_vals, axis=1)
        sorted_idx = part_idx[rr, ord_sub]
        sorted_vals = part_vals[rr, ord_sub]

        for K in scales:
            ke = min(int(K), n_out_genes)
            idx_k = sorted_idx[:, :ke]
            val_k = sorted_vals[:, :ke]
            norms = np.linalg.norm(val_k, axis=1, keepdims=True)
            w_k = val_k / np.maximum(norms, 1e-8)

            rows_sp = np.repeat(np.arange(bsz, dtype=np.int32), ke)
            W_sp_blk = sp.csr_matrix(
                (w_k.ravel(), (rows_sp, idx_k.ravel())),
                shape=(bsz, n_out_genes),
                dtype=np.float32,
            )
            for nd in n_domains_list:
                oh_blk = sp.csr_matrix(dom_meta[nd]["onehot"][s0:s1].T)  # (nd, bsz)
                dom_sums[nd][K] += (oh_blk @ W_sp_blk).toarray().astype(np.float64)

    umi_b = psg.scatter_aligned_matrix_to_bank(global_gene_umi, bank_dst, G_bank).astype(np.float64)
    ef_b = psg.scatter_aligned_matrix_to_bank(global_expr_frac, bank_dst, G_bank).astype(np.float64)

    programs = {}
    annots = {}
    for nd in n_domains_list:
        programs[nd] = {}
        sizes = dom_meta[nd]["sizes"]
        for K in scales:
            ke = min(int(K), n_out_genes)
            W_dom_local = np.zeros((int(nd), n_out_genes), dtype=np.float32)
            for di in range(int(nd)):
                w_mean = (dom_sums[nd][K][di] / max(sizes[di], 1)).astype(np.float32)
                part = np.argpartition(-w_mean, kth=ke - 1)[:ke]
                vals = np.maximum(w_mean[part], 0.0)
                norm = float(np.linalg.norm(vals))
                if norm > 1e-8:
                    W_dom_local[di, part] = vals / norm
            programs[nd][K] = psg.scatter_aligned_matrix_to_bank(W_dom_local, bank_dst, G_bank)

        # Annotate clusters cleanly via Top-60 marker family composition (purely descriptive!)
        W60 = programs[nd][60]
        tags = []
        for di in range(int(nd)):
            top_g = np.argsort(-W60[di])[:60]
            fam_hits = {fn: int(sum(1 for g in top_g if re.search(pat, bank_descs[g], re.I))) for fn, pat in MARKER_FAMILIES.items()}
            best_fam = max(fam_hits, key=fam_hits.get)
            tag = f"D{di}:{best_fam}({fam_hits[best_fam]})" if fam_hits[best_fam] >= 2 else f"D{di}:Mixed"
            tags.append(tag)
        annots[nd] = tags

    return {
        "n_valid_spots": int(n_valid),
        "valid_spot_mask": valid_spot_mask,
        "umi": umi_b,
        "ef": ef_b,
        "dom_meta": dom_meta,
        "programs": programs,
        "annots": annots,
    }


# ---------------------------------------------------------------------------
# Exact Chip-Specific Baseline-LD + Expression Spline Residualization & Omnibus
# ---------------------------------------------------------------------------
def residualize_chip_gene_scores(
    z_wh: np.ndarray,
    nu_arr: np.ndarray,
    bank_cpu: psg.GeneBasisBank,
    global_gene_umi: np.ndarray,
    global_expr_frac: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Bit-for-bit identical to lines 916-963 of psg/genetics.py, decoupled so
    21-chromosome LOCO REML only runs ONCE per trait across all 3 chips.
    """
    n_genes = len(bank_cpu.gene_names)
    active = bank_cpu.effective_ranks > 0
    cov_blocks = [
        np.ones((n_genes, 1), dtype=np.float32),
        _quantile_spline_basis(np.log1p(bank_cpu.gene_ld_scores), n_bins=8),
        _quantile_spline_basis(np.log1p(bank_cpu.gene_lengths), n_bins=4),
        _quantile_spline_basis(np.log1p(bank_cpu.n_snps_per_gene.astype(np.float32)), n_bins=4),
        _quantile_spline_basis(np.log(np.maximum(nu_arr, 0.5)), n_bins=4),
        _quantile_spline_basis(np.log1p(np.asarray(global_gene_umi, dtype=np.float64)), n_bins=10),
        _quantile_spline_basis(np.asarray(global_expr_frac, dtype=np.float64), n_bins=6),
    ]
    X_gene_cov = np.hstack([b for b in cov_blocks if b.shape[1] > 0]).astype(np.float32)
    X_act_t = torch.as_tensor(X_gene_cov[active], dtype=torch.float32, device=device)
    Q_act, _ = torch.linalg.qr(X_act_t, mode="reduced")
    Q_full_t = torch.zeros((n_genes, Q_act.shape[1]), dtype=torch.float32, device=device)
    act_t = torch.as_tensor(np.flatnonzero(active), dtype=torch.long, device=device)
    Q_full_t[act_t] = Q_act

    z_wh_t = torch.as_tensor(z_wh, dtype=torch.float32, device=device)
    z_res_t = torch.zeros_like(z_wh_t)
    z_res_t[act_t] = z_wh_t[act_t] - Q_act @ (Q_act.T @ z_wh_t[act_t])
    z_res = z_res_t.detach().cpu().numpy()

    z_comp = np.zeros(n_genes, dtype=np.float32)
    act_idx = np.flatnonzero(active)
    if len(act_idx) >= 50:
        ld_act = bank_cpu.gene_ld_scores[act_idx]
        edges = np.unique(np.quantile(ld_act, np.linspace(0.0, 1.0, 6)))
        bins = np.clip(np.digitize(ld_act, edges[1:-1], right=True), 0, len(edges) - 2) if len(edges) >= 3 else np.zeros(len(act_idx), dtype=np.int64)
        for b_id in np.unique(bins):
            g_sub = act_idx[bins == b_id]
            sub = z_res[g_sub]
            med = float(np.median(sub))
            mad = float(np.median(np.abs(sub - med))) * 1.4826
            z_comp[g_sub] = (sub - med) / max(mad, 1e-6)
    elif len(act_idx) > 0:
        sub = z_res[act_idx]
        med = float(np.median(sub))
        mad = float(np.median(np.abs(sub - med))) * 1.4826
        z_comp[act_idx] = (sub - med) / max(mad, 1e-6)

    return z_comp, Q_full_t


def eval_omnibus_from_perms(
    z_win_t: torch.Tensor,
    q_win_t: torch.Tensor,
    Z_perm: torch.Tensor,
    Q_perm: torch.Tensor,
    W_dedup: np.ndarray,
    fwer_alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate domain Winsorized Linear + PosQuad Omnibus & Westfall-Young max-Z FWER.
    Also returns `zo_nul` (M, P) on CPU for exact correlation-aware 3-chip meta-Z calibration.
    """
    dev = z_win_t.device
    n_perm = Z_perm.shape[1]
    Wt = torch.as_tensor(W_dedup, dtype=torch.float32, device=dev)

    tl_obs = Wt @ z_win_t
    tq_obs = Wt @ q_win_t
    tl_nul = Wt @ Z_perm
    tq_nul = Wt @ Q_perm

    ml = tl_nul.mean(dim=1, keepdim=True)
    sl = tl_nul.std(dim=1, unbiased=True, keepdim=True).clamp_min(1e-8)
    mq = tq_nul.mean(dim=1, keepdim=True)
    sq = tq_nul.std(dim=1, unbiased=True, keepdim=True).clamp_min(1e-8)

    zl_nul = (tl_nul - ml) / sl
    zq_nul = (tq_nul - mq) / sq
    tc_nul = zl_nul + zq_nul
    sc = tc_nul.std(dim=1, unbiased=True, keepdim=True).clamp_min(1e-8)
    zo_nul = tc_nul / sc

    zl_o = ((tl_obs.unsqueeze(1) - ml) / sl).squeeze(1)
    zq_o = ((tq_obs.unsqueeze(1) - mq) / sq).squeeze(1)
    zo_o = (zl_o + zq_o) / sc.squeeze(1)

    p_nom = ((zo_nul >= zo_o.unsqueeze(1)).float().sum(dim=1) + 1.0) / float(n_perm + 1)
    max_null = zo_nul.max(dim=0).values.detach().cpu().numpy().astype(np.float64)

    zo_np = zo_o.detach().cpu().numpy().astype(np.float64)
    zl_np = zl_o.detach().cpu().numpy().astype(np.float64)
    zq_np = zq_o.detach().cpu().numpy().astype(np.float64)
    p_nom_np = p_nom.detach().cpu().numpy().astype(np.float64)
    p_fwer = (1.0 + np.sum(max_null[None, :] >= zo_np[:, None], axis=1)) / float(n_perm + 1)
    sig = p_fwer <= float(fwer_alpha)
    zo_nul_np = zo_nul.detach().cpu().numpy().astype(np.float32)
    return zo_np, zl_np, zq_np, p_nom_np, p_fwer, sig, zo_nul_np


# ---------------------------------------------------------------------------
# Stage 3: Memory-Efficient Kernel Builder & Exact 2-Kernel REML GFBLUP
# ---------------------------------------------------------------------------
def build_sparse_feature_kernel_cpu(
    bank_cpu: psg.GeneBasisBank,
    gene_weights: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """
    Materialize N x N float64 feature GRM using ONLY non-zero active gene columns
    (< 80 MB VRAM for Top-1500 genes instead of copying the entire 3.3 GB U_cat!).
    """
    W_dedup = deduplicate_target_weights_ld(gene_weights[None, :], bank_cpu.local_ld_csr)[0]
    active = (bank_cpu.effective_ranks > 0) & (W_dedup > 0)
    nz_genes = np.flatnonzero(active)
    if len(nz_genes) == 0:
        return np.eye(bank_cpu.n_samples, dtype=np.float64)

    eff_w = W_dedup[nz_genes].astype(np.float64)
    eff_w /= max(float(eff_w.sum()), 1e-12)

    col_chunks = []
    sqrt_w_chunks = []
    for g, w in zip(nz_genes, eff_w):
        c0, c1 = int(bank_cpu.col_offsets[g]), int(bank_cpu.col_offsets[g + 1])
        col_chunks.append(np.arange(c0, c1, dtype=np.int64))
        sqrt_w_chunks.append(np.full(c1 - c0, np.sqrt(w), dtype=np.float32))

    cols = np.concatenate(col_chunks)
    sw = np.concatenate(sqrt_w_chunks)

    U_sub = bank_cpu.U_cat[:, torch.as_tensor(cols, dtype=torch.long, device="cpu")].to(device)
    sw_t = torch.as_tensor(sw, dtype=torch.float32, device=device)
    Um = U_sub * sw_t.unsqueeze(0)
    K_t = (Um @ Um.T).to(torch.float64)
    K_np = K_t.detach().cpu().numpy()
    del U_sub, sw_t, Um, K_t
    return K_np


def center_and_scale_kernel(K_full: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Double-center and trace-normalize a cohort kernel slice (purely genotype-side)."""
    K = K_full[np.ix_(idx, idx)].astype(np.float64, copy=True)
    K -= K.mean(axis=0, keepdims=True)
    K -= K.mean(axis=1, keepdims=True)
    K += K.mean()
    K = 0.5 * (K + K.T)
    tr = float(np.trace(K)) / max(K.shape[0] - 1, 1)
    return K / tr if tr > 1e-12 else K


def fit_single_kernel_reml_gpu(
    y_star_np: np.ndarray,
    K_star_t: torch.Tensor,
) -> Tuple[float, float, float]:
    """
    Exact 2-component REML (sigma2_g * K + sigma2_e * I) using fast GPU eigh on
    tiny (n_tr x n_tr) matrix (< 4 MB VRAM). Returns (nll, sigma2_g, sigma2_e).
    """
    n_star = len(y_star_np)
    evals_t, V_t = torch.linalg.eigh(K_star_t)
    eigvals = np.maximum(evals_t.detach().cpu().numpy().astype(np.float64), 0.0)
    V_np = V_t.detach().cpu().numpy().astype(np.float64)
    u_sq = (V_np.T @ y_star_np) ** 2
    total_ss = float(np.sum(u_sq))
    if total_ss <= 1e-15:
        return 1e30, 0.0, 1e-12

    def neg_reml_ll(log_delta: float) -> float:
        delta = np.exp(log_delta)
        denom = eigvals + delta
        s2_g = np.sum(u_sq / denom) / n_star
        if s2_g <= 1e-30:
            return 1e30
        return 0.5 * (n_star * np.log(s2_g) + np.sum(np.log(denom)))

    grid = np.linspace(-11.5, 11.5, 81)
    vals = np.array([neg_reml_ll(ld) for ld in grid])
    bi = int(np.argmin(vals))
    lo = grid[max(0, bi - 2)]
    hi = grid[min(len(grid) - 1, bi + 2)]
    opt = optimize.minimize_scalar(neg_reml_ll, bounds=(lo, hi), method="bounded")
    best_nll = float(opt.fun)
    best_ld = float(opt.x)

    s2_e_null = total_ss / n_star
    nll_white = 0.5 * n_star * np.log(max(s2_e_null, 1e-30))
    if nll_white <= best_nll:
        return nll_white, 0.0, max(s2_e_null, 1e-12)
    delta_hat = np.exp(best_ld)
    denom = eigvals + delta_hat
    s2_g = float(np.sum(u_sq / denom) / n_star)
    s2_e = float(s2_g * delta_hat)
    return best_nll, s2_g, s2_e


def predict_2kernel_reml_fold(
    y_tr: np.ndarray,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    Q0_tr: np.ndarray,
    K_bg_tr: np.ndarray,
    K_bg_te_tr: np.ndarray,
    K_feat_tr: np.ndarray,
    K_feat_te_tr: np.ndarray,
    device: torch.device,
    w_grid: Sequence[float] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.0),
) -> Tuple[np.ndarray, float, float, float]:
    """
    Standard 2-Kernel REML GFBLUP (Edwards et al. 2016):
      V = sigma2_g * [w * K_feat + (1 - w) * K_bg] + sigma2_e * I,  w in [0, 1].
    w = 0 nests exact 1-kernel GBLUP. Optimizes w via 1D profile REML + local
    refinement strictly on the training fold.
    """
    # Scale both kernels identically by training-fold trace so w is interpretable
    tr_bg = max(float(np.trace(K_bg_tr)) / len(y_tr), 1e-12)
    tr_ft = max(float(np.trace(K_feat_tr)) / len(y_tr), 1e-12)
    Kb_tr = K_bg_tr / tr_bg
    Kb_te = K_bg_te_tr / tr_bg
    Kf_tr = K_feat_tr / tr_ft
    Kf_te = K_feat_te_tr / tr_ft

    Q0_t = torch.as_tensor(Q0_tr, dtype=torch.float64, device=device)
    Kb_star = Q0_t.T @ torch.as_tensor(Kb_tr, dtype=torch.float64, device=device) @ Q0_t
    Kf_star = Q0_t.T @ torch.as_tensor(Kf_tr, dtype=torch.float64, device=device) @ Q0_t
    Kb_star = 0.5 * (Kb_star + Kb_star.T)
    Kf_star = 0.5 * (Kf_star + Kf_star.T)
    y_star = Q0_tr.T @ y_tr

    cache_w: Dict[float, Tuple[float, float, float]] = {}

    def eval_w(w: float) -> Tuple[float, float, float]:
        wr = round(float(w), 6)
        if wr not in cache_w:
            Km = wr * Kf_star + (1.0 - wr) * Kb_star
            cache_w[wr] = fit_single_kernel_reml_gpu(y_star, Km)
        return cache_w[wr]

    best_w = 0.0
    best_res = eval_w(0.0)
    for w in w_grid:
        res = eval_w(w)
        if res[0] < best_res[0]:
            best_res = res
            best_w = float(w)

    # Local 5-point refinement around best_w
    idx_b = list(w_grid).index(best_w)
    w_lo = w_grid[max(0, idx_b - 1)]
    w_hi = w_grid[min(len(w_grid) - 1, idx_b + 1)]
    if w_hi > w_lo:
        for w_ref in np.linspace(w_lo, w_hi, 7):
            res = eval_w(float(w_ref))
            if res[0] < best_res[0]:
                best_res = res
                best_w = float(w_ref)

    _, s2_g, s2_e = best_res
    s2_feat = s2_g * best_w
    s2_bg = s2_g * (1.0 - best_w)
    V_tr = s2_feat * Kf_tr + s2_bg * Kb_tr + max(s2_e, 1e-8) * np.eye(len(y_tr))
    K_te_tr = s2_feat * Kf_te + s2_bg * Kb_te

    V_inv_X = np.linalg.solve(V_tr, X_tr)
    V_inv_y = np.linalg.solve(V_tr, y_tr)
    beta = np.linalg.lstsq(X_tr.T @ V_inv_X, X_tr.T @ V_inv_y, rcond=None)[0]
    alpha = np.linalg.solve(V_tr, y_tr - X_tr @ beta)
    yhat = X_te @ beta + K_te_tr @ alpha
    return yhat, best_w, s2_g, s2_e


def predict_1kernel_gblup_fold(
    y_tr: np.ndarray,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    Q0_tr: np.ndarray,
    K_bg_tr: np.ndarray,
    K_bg_te_tr: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    tr_bg = max(float(np.trace(K_bg_tr)) / len(y_tr), 1e-12)
    Kb_tr = K_bg_tr / tr_bg
    Kb_te = K_bg_te_tr / tr_bg
    Q0_t = torch.as_tensor(Q0_tr, dtype=torch.float64, device=device)
    Kb_star = Q0_t.T @ torch.as_tensor(Kb_tr, dtype=torch.float64, device=device) @ Q0_t
    Kb_star = 0.5 * (Kb_star + Kb_star.T)
    _, s2_g, s2_e = fit_single_kernel_reml_gpu(Q0_tr.T @ y_tr, Kb_star)
    V_tr = max(s2_g, 1e-8) * Kb_tr + max(s2_e, 1e-8) * np.eye(len(y_tr))
    V_inv_X = np.linalg.solve(V_tr, X_tr)
    V_inv_y = np.linalg.solve(V_tr, y_tr)
    beta = np.linalg.lstsq(X_tr.T @ V_inv_X, X_tr.T @ V_inv_y, rcond=None)[0]
    alpha = np.linalg.solve(V_tr, y_tr - X_tr @ beta)
    yhat = X_te @ beta + max(s2_g, 1e-8) * (Kb_te @ alpha)
    return yhat, s2_g, s2_e


def summarize_cv_preds(
    yv: np.ndarray,
    Xv: np.ndarray,
    pred_gb: np.ndarray,
    pred_gf: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> dict:
    covered = np.zeros(len(yv), dtype=bool)
    fold_deltas = []
    for _, te in folds:
        covered[te] = True
        X_te = Xv[te]
        y_te_res = yv[te] - X_te @ np.linalg.lstsq(X_te, yv[te], rcond=None)[0]
        gb_res = pred_gb[te] - X_te @ np.linalg.lstsq(X_te, pred_gb[te], rcond=None)[0]
        gf_res = pred_gf[te] - X_te @ np.linalg.lstsq(X_te, pred_gf[te], rcond=None)[0]
        r1 = float(stats.pearsonr(y_te_res, gb_res)[0]) if np.std(gb_res) > 1e-12 else 0.0
        r2 = float(stats.pearsonr(y_te_res, gf_res)[0]) if np.std(gf_res) > 1e-12 else 0.0
        fold_deltas.append(r2 - r1)

    yc, Xc, pgb, pgf = yv[covered], Xv[covered], pred_gb[covered], pred_gf[covered]
    r_gb = float(stats.pearsonr(yc, pgb)[0])
    r_gf = float(stats.pearsonr(yc, pgf)[0])
    y_res = yc - Xc @ np.linalg.lstsq(Xc, yc, rcond=None)[0]
    gb_res = pgb - Xc @ np.linalg.lstsq(Xc, pgb, rcond=None)[0]
    gf_res = pgf - Xc @ np.linalg.lstsq(Xc, pgf, rcond=None)[0]
    pr_gb = float(stats.pearsonr(y_res, gb_res)[0])
    pr_gf = float(stats.pearsonr(y_res, gf_res)[0])

    fd = np.asarray(fold_deltas, dtype=np.float64)
    if len(fd) >= 2 and np.std(fd, ddof=1) > 1e-15:
        t_stat = float(np.mean(fd) / (np.std(fd, ddof=1) / np.sqrt(len(fd))))
        pval_one = float(stats.t.sf(t_stat, df=len(fd) - 1))
    else:
        pval_one = 1.0

    return {
        "n_eval": int(covered.sum()),
        "n_folds": len(folds),
        "r_gblup": round(r_gb, 4),
        "r_gfblup": round(r_gf, 4),
        "delta_r": round(r_gf - r_gb, 4),
        "partial_r_gblup": round(pr_gb, 4),
        "partial_r_gfblup": round(pr_gf, 4),
        "delta_partial_r": round(pr_gf - pr_gb, 4),
        "mean_fold_delta_pr": round(float(np.mean(fd)), 4),
        "p_paired_one_sided": round(pval_one, 4),
    }


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required on GPU 1!"
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)
    print(f"=== PSG v{psg.__version__} Multi-Scale (60/200/300/500) + 2-Kernel REML GFBLUP ===", flush=True)
    print(f"CUDA device: {torch.cuda.get_device_name(0)} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)

    # 1. Load metadata, gene descriptions, and CPU-resident master bank
    loc2v11 = psg.load_loc_to_v11(DATA / "processed/annot/loc_v21_v11_unique.tsv")
    desc_df = pd.read_csv(
        "/mnt/tank/caoxiaohan/Project1/results/gate0/wheat_gene_info_4565.tsv",
        sep="\t", header=None, names=["gid", "sym", "desc"], dtype=str,
    )
    desc_map = dict(zip(desc_df["sym"], desc_df["desc"].fillna("")))

    cis_beds = psg.open_chromosome_beds(GENO_ROOT, subdir="cis")
    vcf_iids = cis_beds["1A"].fam["iid"].tolist()
    meta, traits = parse_watseq_metadata_and_phenotypes(vcf_iids)

    bank_cache = CACHE_DIR / "watseq_v25_bank.pt"
    print(f"\nLoading master WatSeq v2.0 GeneBasisBank strictly onto CPU from {bank_cache}...", flush=True)
    bank_cpu: psg.GeneBasisBank = torch.load(bank_cache, weights_only=False, map_location="cpu")
    G_bank = len(bank_cpu.gene_names)
    v11_to_loc = {v: k for k, v in loc2v11.items()}
    bank_descs = [desc_map.get(v11_to_loc.get(g, ""), "") for g in bank_cpu.gene_names]
    print(f"Master bank on CPU: G={G_bank}, active={int((bank_cpu.effective_ranks > 0).sum())}, VRAM={torch.cuda.memory_allocated()/1e9:.3f} GB", flush=True)

    # ------------------------------------------------------------------
    # Stage 1: Multi-Scale Homotypic Specificity & Multi-Resolution Domains
    # ------------------------------------------------------------------
    print("\n=== Stage 1: Multi-Scale Homotypic Programs (top_k=60/200/300/500/1500, n_domains=5 & 8) ===", flush=True)
    chip_data = {}
    for cname, fname in CHIPS:
        t_c = time.time()
        sl = psg.load_raw_bin50(DATA / "processed/h5ad" / fname)
        mask_loc, bank_dst = psg.build_genotyped_gene_alignment(
            sl.loc_genes, bank_cpu.gene_names, bank_cpu.effective_ranks, slice_to_bank_map=loc2v11
        )
        cd = build_multiscale_chip_programs(
            sl=sl, mask_loc=mask_loc, bank_dst=bank_dst, G_bank=G_bank,
            bank_descs=bank_descs, scales=ALL_SCALES, n_domains_list=N_DOMAINS_LIST, device="cuda",
        )
        chip_data[cname] = cd
        print(f"  {cname} ({cd['n_valid_spots']} valid spots, {time.time()-t_c:.1f}s):", flush=True)
        for nd in N_DOMAINS_LIST:
            sz = cd["dom_meta"][nd]["sizes"]
            parts = [f"{cd['annots'][nd][i]}({100.0*sz[i]/cd['n_valid_spots']:.1f}%)" for i in range(nd)]
            print(f"    n_domains={nd}: " + ", ".join(parts), flush=True)
        del sl
        gc.collect()
        torch.cuda.empty_cache()

    # Save chip1 spot domain labels for reference (exact columns: spot_idx, domain)
    c1 = chip_data["chip1"]
    valid_raw_idx = np.flatnonzero(c1["valid_spot_mask"])
    dom8_codes = c1["dom_meta"][8]["codes"]
    dom8_tags = [c1["annots"][8][c] for c in dom8_codes]
    pd.DataFrame({"spot_idx": valid_raw_idx, "domain": dom8_tags}).to_csv(
        OUT / "chip1_domains_v20.tsv", sep="\t", index=False
    )
    dom5_codes = c1["dom_meta"][5]["codes"]
    dom5_tags = [c1["annots"][5][c] for c in dom5_codes]
    pd.DataFrame({"spot_idx": valid_raw_idx, "domain": dom5_tags}).to_csv(
        OUT / "chip1_domains_v20_n5.tsv", sep="\t", index=False
    )
    print(f"Saved chip1 domain labels -> {OUT / 'chip1_domains_v20.tsv'} (N={len(valid_raw_idx)})", flush=True)

    # Precompute genetics-blind cross-chip domain alignment (anchored on chip1 via expression cosine!)
    cross_chip_alignment = {}
    for nd in N_DOMAINS_LIST:
        cross_chip_alignment[nd] = {}
        # Use Top-300 expression profile (richer & stabler than 60) strictly blind to genetics
        W1 = chip_data["chip1"]["programs"][nd][300]
        W2 = chip_data["chip2"]["programs"][nd][300]
        W4 = chip_data["chip4"]["programs"][nd][300]
        sim12 = W1 @ W2.T
        sim14 = W1 @ W4.T
        align_list = []
        for m in range(nd):
            j2 = int(np.argmax(sim12[m]))
            j4 = int(np.argmax(sim14[m]))
            align_list.append({
                "chip1_idx": m,
                "chip1_name": chip_data["chip1"]["annots"][nd][m],
                "chip2_idx": j2,
                "chip2_name": chip_data["chip2"]["annots"][nd][j2],
                "cos_12": round(float(sim12[m, j2]), 3),
                "chip4_idx": j4,
                "chip4_name": chip_data["chip4"]["annots"][nd][j4],
                "cos_14": round(float(sim14[m, j4]), 3),
            })
        cross_chip_alignment[nd] = align_list
        print(f"  Genetics-blind cross-chip cosine alignment (n_domains={nd}):", flush=True)
        for a in align_list:
            print(f"    {a['chip1_name']:22s} <-> c2:{a['chip2_name']:22s} (cos={a['cos_12']:.2f}) <-> c4:{a['chip4_name']:22s} (cos={a['cos_14']:.2f})", flush=True)

    # Precompute LD-deduplicated W_dom for all chips x n_domains x scales on CPU
    W_dedup_cache = {}
    for cname, _ in CHIPS:
        W_dedup_cache[cname] = {}
        for nd in N_DOMAINS_LIST:
            W_dedup_cache[cname][nd] = {}
            for K in ALL_SCALES:
                W_dedup_cache[cname][nd][K] = deduplicate_target_weights_ld(
                    chip_data[cname]["programs"][nd][K], bank_cpu.local_ld_csr
                )

    # ------------------------------------------------------------------
    # Stage 2A: Compute LOCO Gene Scores ONCE per Trait (Zero VRAM Leak!)
    # ------------------------------------------------------------------
    print("\n=== Stage 2A: Computing LOCO Gene Scores ONCE per Trait (All 15 Traits) ===", flush=True)
    t_s2 = time.time()

    # Group traits by exact sample mask so we only transfer sub_b once per unique cohort
    trait_masks = {}
    cohort_groups: Dict[bytes, List[str]] = {}
    for tkey in ALL_15_TRAITS:
        td = traits[tkey]
        valid = np.isfinite(td["y"])
        cov_key = td["cov_key"]
        if cov_key is not None and cov_key in traits:
            valid = valid & np.isfinite(traits[cov_key]["y"])
        idx = np.flatnonzero(valid)
        mk = idx.tobytes()
        trait_masks[tkey] = idx
        cohort_groups.setdefault(mk, []).append(tkey)

    loco_cache = {}
    for mk, tlist in cohort_groups.items():
        idx = trait_masks[tlist[0]]
        sub_b = subset_bank_cpu_to_device(bank_cpu, idx, target_device=dev)
        eng = psg.DualREMLScoreEngine(sub_b)
        for tkey in tlist:
            td = traits[tkey]
            y_sub = td["y"][idx]
            cov_key = td["cov_key"]
            X_cov_sub = traits[cov_key]["y"][idx][:, None] if (cov_key is not None and cov_key in traits) else None
            t_tr = time.time()
            _, z_wh, nu_arr, _, chr_h2, major_res = eng.compute_loco_gene_scores(
                y_sub, X_cov=X_cov_sub, global_gene_umi=None, global_expr_frac=None,
                decouple_major=True, major_z_thresh=8.5,
            )
            mean_h2 = float(np.mean(list(chr_h2.values()))) if chr_h2 else 0.0
            loco_cache[tkey] = {
                "n_samples": int(len(idx)),
                "null_h2_bg": mean_h2,
                "z_wh": z_wh,
                "nu_arr": nu_arr,
                "major_peaks": [
                    {"gene": g, "z": round(float(z), 2), "pve": round(float(pv), 4)}
                    for g, z, pv in zip(major_res.peak_gene_names, major_res.peak_z_scores, major_res.peak_pve)
                ] if major_res is not None else [],
            }
            print(f"  LOCO {tkey:15s} (N={len(idx):4d}, h2_bg={mean_h2:.2f}, peaks={len(loco_cache[tkey]['major_peaks'])}) in {time.time()-t_tr:.2f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
        del sub_b, eng
        gc.collect()
        torch.cuda.empty_cache()

    print(f"Stage 2A done in {time.time()-t_s2:.1f}s | Peak VRAM so far: {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    # ------------------------------------------------------------------
    # Stage 2B: Multi-Scale Domain Circular-Shift Westfall-Young FWER & 3-Chip Meta-Z
    # ------------------------------------------------------------------
    print("\n=== Stage 2B: Multi-Scale Domain FWER & 3-Chip Stouffer/Calibrated Meta-Z ===", flush=True)
    t_s2b = time.time()
    n_perm = 1000
    perm_idx = _generate_within_chrom_circular_shifts(bank_cpu.chroms, n_perm=n_perm, min_shift_genes=15, seed=42)
    perm_idx_t = torch.as_tensor(perm_idx.T, dtype=torch.long, device=dev)  # (G, P)

    multiscale_results = {}
    for tkey in ALL_15_TRAITS:
        lc = loco_cache[tkey]
        multiscale_results[tkey] = {
            "category": traits[tkey]["category"],
            "n_samples": lc["n_samples"],
            "null_h2_bg": round(lc["null_h2_bg"], 4),
            "major_peaks": lc["major_peaks"],
            "by_nd": {},
        }
        # Compute per-chip z_win, q_win, Z_perm, Q_perm once per (trait, chip)
        chip_eval_cache = {nd: {K: {} for K in MAP_SCALES} for nd in N_DOMAINS_LIST}
        for cname, _ in CHIPS:
            cd = chip_data[cname]
            z_comp, Q_gene_cov = residualize_chip_gene_scores(
                lc["z_wh"], lc["nu_arr"], bank_cpu, cd["umi"], cd["ef"], device=dev
            )
            z_win_t = torch.clamp(torch.as_tensor(z_comp, dtype=torch.float32, device=dev), -3.5, 3.5)
            q_raw_t = torch.clamp(z_win_t, min=0.0) ** 2
            q_win_t = q_raw_t - Q_gene_cov @ (Q_gene_cov.T @ q_raw_t)
            Z_perm = z_win_t[perm_idx_t]
            Q_perm = q_win_t[perm_idx_t]

            for nd in N_DOMAINS_LIST:
                for K in MAP_SCALES:
                    zo, zl, zq, p_nom, p_fwer, sig, zo_nul = eval_omnibus_from_perms(
                        z_win_t, q_win_t, Z_perm, Q_perm, W_dedup_cache[cname][nd][K], fwer_alpha=0.05
                    )
                    chip_eval_cache[nd][K][cname] = {
                        "zo": zo, "zl": zl, "zq": zq, "p_nom": p_nom, "p_fwer": p_fwer, "sig": sig, "zo_nul": zo_nul
                    }
            del Q_gene_cov, z_win_t, q_raw_t, q_win_t, Z_perm, Q_perm

        # Package per-(nd, K) single-chip + 3-chip Stouffer & correlation-calibrated meta-Z
        for nd in N_DOMAINS_LIST:
            multiscale_results[tkey]["by_nd"][str(nd)] = {}
            align_list = cross_chip_alignment[nd]
            for K in MAP_SCALES:
                chips_out = {}
                for cname, _ in CHIPS:
                    ev = chip_eval_cache[nd][K][cname]
                    chips_out[cname] = [
                        {
                            "name": chip_data[cname]["annots"][nd][m],
                            "z_omni": round(float(ev["zo"][m]), 3),
                            "z_lin": round(float(ev["zl"][m]), 3),
                            "z_quad": round(float(ev["zq"][m]), 3),
                            "p_nom": round(float(ev["p_nom"][m]), 4),
                            "p_fwer": round(float(ev["p_fwer"][m]), 4),
                            "sig": bool(ev["sig"][m]),
                        }
                        for m in range(nd)
                    ]

                # 3-Chip Stouffer Meta-Z + Exact Correlation-Adjusted Circular-Shift Meta-FWER
                stouffer_obs = np.zeros(nd, dtype=np.float64)
                stouffer_nul = np.zeros((nd, n_perm), dtype=np.float64)
                for m, a in enumerate(align_list):
                    c1_i, c2_i, c4_i = a["chip1_idx"], a["chip2_idx"], a["chip4_idx"]
                    z1 = chip_eval_cache[nd][K]["chip1"]["zo"][c1_i]
                    z2 = chip_eval_cache[nd][K]["chip2"]["zo"][c2_i]
                    z4 = chip_eval_cache[nd][K]["chip4"]["zo"][c4_i]
                    stouffer_obs[m] = (z1 + z2 + z4) / np.sqrt(3.0)
                    stouffer_nul[m] = (
                        chip_eval_cache[nd][K]["chip1"]["zo_nul"][c1_i]
                        + chip_eval_cache[nd][K]["chip2"]["zo_nul"][c2_i]
                        + chip_eval_cache[nd][K]["chip4"]["zo_nul"][c4_i]
                    ) / np.sqrt(3.0)

                # Calibrated meta-Z using exact joint circular-shift null std (accounts for gene-overlap correlation!)
                m_mean = stouffer_nul.mean(axis=1)
                m_sd = np.maximum(stouffer_nul.std(axis=1, ddof=1), 1e-8)
                cal_meta_obs = (stouffer_obs - m_mean) / m_sd
                cal_meta_nul = (stouffer_nul - m_mean[:, None]) / m_sd[:, None]
                max_cal_nul = cal_meta_nul.max(axis=0)
                p_meta_nom = (1.0 + np.sum(cal_meta_nul >= cal_meta_obs[:, None], axis=1)) / float(n_perm + 1)
                p_meta_fwer = (1.0 + np.sum(max_cal_nul[None, :] >= cal_meta_obs[:, None], axis=1)) / float(n_perm + 1)

                meta_layers = []
                for m, a in enumerate(align_list):
                    c1_i, c2_i, c4_i = a["chip1_idx"], a["chip2_idx"], a["chip4_idx"]
                    meta_layers.append({
                        "layer": a["chip1_name"],
                        "matched": f"c2:{a['chip2_name']}|c4:{a['chip4_name']}",
                        "cos_12": a["cos_12"],
                        "cos_14": a["cos_14"],
                        "z_chips": [
                            round(float(chip_eval_cache[nd][K]["chip1"]["zo"][c1_i]), 2),
                            round(float(chip_eval_cache[nd][K]["chip2"]["zo"][c2_i]), 2),
                            round(float(chip_eval_cache[nd][K]["chip4"]["zo"][c4_i]), 2),
                        ],
                        "z_stouffer_raw": round(float(stouffer_obs[m]), 3),
                        "p_stouffer_raw": round(float(stats.norm.sf(stouffer_obs[m])), 5),
                        "z_meta_cal": round(float(cal_meta_obs[m]), 3),
                        "p_meta_nom": round(float(p_meta_nom[m]), 4),
                        "p_meta_fwer": round(float(p_meta_fwer[m]), 4),
                        "meta_sig_fwer05": bool(p_meta_fwer[m] <= 0.05),
                    })

                multiscale_results[tkey]["by_nd"][str(nd)][str(K)] = {
                    "chips": chips_out,
                    "meta_3chip": meta_layers,
                }

    del perm_idx_t
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Stage 2B done in {time.time()-t_s2b:.1f}s | Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    # Compute Negative Control FPR summary across all scales x n_domains
    neg_ctrl_fpr = {}
    print("\n--- Negative Control Calibration Across Scales (6 Neg Controls x 3 Chips = 18 Trait-Chip Tests) ---", flush=True)
    for nd in N_DOMAINS_LIST:
        neg_ctrl_fpr[str(nd)] = {}
        for K in MAP_SCALES:
            n_tc_sig = 0
            n_dom_sig = 0
            n_dom_tot = 0
            n_meta_sig = 0
            max_z_single = -99.0
            max_z_stouffer = -99.0
            max_z_cal = -99.0
            per_trait_max = {}
            for tk in NEG_CONTROLS:
                blk = multiscale_results[tk]["by_nd"][str(nd)][str(K)]
                t_max_z = -99.0
                t_min_pfwer = 1.0
                for cname, _ in CHIPS:
                    doms = blk["chips"][cname]
                    any_sig = any(d["sig"] for d in doms)
                    if any_sig:
                        n_tc_sig += 1
                    n_dom_sig += sum(1 for d in doms if d["sig"])
                    n_dom_tot += len(doms)
                    for d in doms:
                        t_max_z = max(t_max_z, d["z_omni"])
                        t_min_pfwer = min(t_min_pfwer, d["p_fwer"])
                max_z_single = max(max_z_single, t_max_z)
                ml = blk["meta_3chip"]
                if any(x["meta_sig_fwer05"] for x in ml):
                    n_meta_sig += 1
                max_z_stouffer = max(max_z_stouffer, max(x["z_stouffer_raw"] for x in ml))
                max_z_cal = max(max_z_cal, max(x["z_meta_cal"] for x in ml))
                per_trait_max[tk] = {"max_z": round(t_max_z, 2), "min_pfwer": round(t_min_pfwer, 4)}

            fpr_tc = n_tc_sig / (len(NEG_CONTROLS) * len(CHIPS))
            fpr_meta = n_meta_sig / len(NEG_CONTROLS)
            neg_ctrl_fpr[str(nd)][str(K)] = {
                "trait_chip_fp": n_tc_sig,
                "trait_chip_total": len(NEG_CONTROLS) * len(CHIPS),
                "trait_chip_fpr": round(fpr_tc, 4),
                "domain_fp": n_dom_sig,
                "domain_total": n_dom_tot,
                "meta_3chip_fp": n_meta_sig,
                "meta_3chip_total": len(NEG_CONTROLS),
                "meta_3chip_fpr": round(fpr_meta, 4),
                "max_single_z": round(max_z_single, 3),
                "max_stouffer_z": round(max_z_stouffer, 3),
                "max_cal_meta_z": round(max_z_cal, 3),
                "per_trait": per_trait_max,
            }
            print(
                f"  nd={nd} Top-{K:3d}: Trait-Chip FPR={n_tc_sig:2d}/18 ({100*fpr_tc:4.1f}%) | "
                f"3-Chip Meta-FWER FP={n_meta_sig}/6 ({100*fpr_meta:4.1f}%) | "
                f"max_Z={max_z_single:+.2f}, max_StoufferZ={max_z_stouffer:+.2f}, max_CalMetaZ={max_z_cal:+.2f}",
                flush=True,
            )

    # Print Grain Traits Summary Across Scales
    print("\n--- Grain Traits Single-Chip & 3-Chip Meta-Z Across Top-60/200/300/500 ---", flush=True)
    for nd in N_DOMAINS_LIST:
        print(f"\n[n_domains={nd}]", flush=True)
        for tk in GRAIN_MORPH + GRAIN_COMP:
            row_s = []
            for K in MAP_SCALES:
                blk = multiscale_results[tk]["by_nd"][str(nd)][str(K)]
                # Best single-chip
                best_sc = max(
                    ((c, d) for c, _ in CHIPS for d in blk["chips"][c]),
                    key=lambda x: x[1]["z_omni"],
                )
                n_sc_sig = sum(1 for c, _ in CHIPS if any(d["sig"] for d in blk["chips"][c]))
                best_m = max(blk["meta_3chip"], key=lambda x: x["z_meta_cal"])
                row_s.append(
                    f"K={K}:best={best_sc[0]}:{best_sc[1]['name'].split(':')[1]}(Z={best_sc[1]['z_omni']:+.2f},p={best_sc[1]['p_fwer']:.3f},sigC={n_sc_sig}/3)"
                    f"|M={best_m['layer'].split(':')[1]}(StZ={best_m['z_stouffer_raw']:+.2f},CalZ={best_m['z_meta_cal']:+.2f},pF={best_m['p_meta_fwer']:.3f})"
                )
            print(f"  {tk:11s}: " + " || ".join(row_s), flush=True)

    # ------------------------------------------------------------------
    # Stage 3: Standard 2-Kernel REML GFBLUP (Zero Test-Fold Leakage!)
    # ------------------------------------------------------------------
    print("\n=== Stage 3: Standard 2-Kernel REML GFBLUP (5-fold CV & Leave-AG-Cluster-Out CV) ===", flush=True)
    t_s3 = time.time()

    # Pre-materialize candidate chip1 feature kernels ONCE (< 80 MB VRAM each!)
    print("Pre-materializing chip1 spatial & pseudo-bulk Top-500 feature kernels...", flush=True)
    K_dom_full: Dict[Tuple[int, int, int], np.ndarray] = {}
    for nd in N_DOMAINS_LIST:
        for K in GFBLUP_SCALES:
            W_mat = chip_data["chip1"]["programs"][nd][K]
            for m in range(nd):
                K_dom_full[(nd, K, m)] = build_sparse_feature_kernel_cpu(bank_cpu, W_mat[m], device=dev)

    # Pseudo-bulk Top-500 Global UMI control kernel (log1p UMI weights on Top-500 active expressed genes)
    umi_c1 = chip_data["chip1"]["umi"].copy()
    umi_active = np.where(bank_cpu.effective_ranks > 0, umi_c1, -1.0)
    top500_umi_idx = np.argsort(-umi_active)[:500]
    w_pbulk = np.zeros(G_bank, dtype=np.float32)
    w_pbulk[top500_umi_idx] = np.log1p(np.maximum(umi_c1[top500_umi_idx], 0.0)).astype(np.float32)
    w_pbulk /= max(float(np.linalg.norm(w_pbulk)), 1e-8)
    K_pbulk_full = build_sparse_feature_kernel_cpu(bank_cpu, w_pbulk, device=dev)
    K_bg_full = bank_cpu.K_bg.numpy().astype(np.float64)
    torch.cuda.empty_cache()

    # Define CV folds for each GFBLUP trait cohort
    def make_cv_folds(idx: np.ndarray, cv_mode: str, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
        nv = len(idx)
        if cv_mode == "leave_ag":
            cl = meta["group"].to_numpy()[idx]
            folds = []
            for u in sorted(np.unique(cl)):
                if str(u) == "Unknown":
                    continue
                te = np.flatnonzero(cl == u)
                tr = np.flatnonzero(cl != u)
                if len(te) >= 10 and len(tr) >= 30:
                    folds.append((tr, te))
            return folds
        rng = np.random.default_rng(seed)
        chunks = np.array_split(rng.permutation(nv), 5)
        return [(np.concatenate([chunks[j] for j in range(5) if j != k]), chunks[k]) for k in range(5)]

    # Group GFBLUP traits by exact cohort idx so each training fold's sub_b is transferred to GPU ONCE!
    gf_cohort_groups: Dict[bytes, List[str]] = {}
    for tk in GFBLUP_TRAITS:
        gf_cohort_groups.setdefault(trait_masks[tk].tobytes(), []).append(tk)

    # Step 3A: Compute strictly training-fold LOCO gene scores (ZERO test-fold leakage!)
    # Store compact (z_comp_tr, Q_cov_tr_cpu) or directly select m* inside each fold?
    # Selecting m* right after freeing sub_b (or storing z_wh_tr on CPU: only 0.3 MB per trait-fold!)
    # keeps peak VRAM <= 2.6 GB!
    train_fold_loco: Dict[Tuple[str, str, int], Tuple[np.ndarray, np.ndarray]] = {}
    trait_folds_map: Dict[Tuple[str, str], List[Tuple[np.ndarray, np.ndarray]]] = {}

    for mk, tlist in gf_cohort_groups.items():
        idx = trait_masks[tlist[0]]
        for cv_mode in ("5fold", "leave_ag"):
            folds = make_cv_folds(idx, cv_mode, seed=42)
            for tk in tlist:
                trait_folds_map[(tk, cv_mode)] = folds
            for fi, (tr, te) in enumerate(folds):
                tr_global = idx[tr]
                sub_b_tr = subset_bank_cpu_to_device(bank_cpu, tr_global, target_device=dev)
                eng_tr = psg.DualREMLScoreEngine(sub_b_tr)
                for tk in tlist:
                    td = traits[tk]
                    y_tr = td["y"][tr_global]
                    cov_key = td["cov_key"]
                    Xc_tr = traits[cov_key]["y"][tr_global][:, None] if cov_key else None
                    _, z_wh_tr, nu_tr, _, _, _ = eng_tr.compute_loco_gene_scores(
                        y_tr, X_cov=Xc_tr, global_gene_umi=None, global_expr_frac=None,
                        decouple_major=True, major_z_thresh=8.5,
                    )
                    train_fold_loco[(tk, cv_mode, fi)] = (z_wh_tr, nu_tr)
                del sub_b_tr, eng_tr
                gc.collect()
                torch.cuda.empty_cache()
        print(f"  Training-fold LOCO computed for cohort {tlist} (N={len(idx)}) | Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    # Step 3B: Select top-enriched spatial domain strictly from training-fold LOCO scores
    # (GPU is currently 0.0 GB!)
    n_perm_tr = 250
    perm_tr_t = torch.as_tensor(
        _generate_within_chrom_circular_shifts(bank_cpu.chroms, n_perm=n_perm_tr, min_shift_genes=15, seed=101).T,
        dtype=torch.long, device=dev,
    )
    selected_dom: Dict[Tuple[str, str, int, int, int], Tuple[int, float]] = {}
    for (tk, cv_mode, fi), (z_wh_tr, nu_tr) in train_fold_loco.items():
        z_comp_tr, Q_cov_tr = residualize_chip_gene_scores(
            z_wh_tr, nu_tr, bank_cpu, chip_data["chip1"]["umi"], chip_data["chip1"]["ef"], device=dev
        )
        z_win_t = torch.clamp(torch.as_tensor(z_comp_tr, dtype=torch.float32, device=dev), -3.5, 3.5)
        q_raw_t = torch.clamp(z_win_t, min=0.0) ** 2
        q_win_t = q_raw_t - Q_cov_tr @ (Q_cov_tr.T @ q_raw_t)
        Zp = z_win_t[perm_tr_t]
        Qp = q_win_t[perm_tr_t]
        for nd in N_DOMAINS_LIST:
            for K in GFBLUP_SCALES:
                zo, _, _, _, _, _, _ = eval_omnibus_from_perms(
                    z_win_t, q_win_t, Zp, Qp, W_dedup_cache["chip1"][nd][K], fwer_alpha=0.05
                )
                best_m = int(np.argmax(zo))
                selected_dom[(tk, cv_mode, fi, nd, K)] = (best_m, float(zo[best_m]))
        del Q_cov_tr, z_win_t, q_raw_t, q_win_t, Zp, Qp

    del perm_tr_t, train_fold_loco
    gc.collect()
    torch.cuda.empty_cache()

    # Step 3C: Evaluate Exact 2-Kernel REML GFBLUP vs 1-Kernel GBLUP & Pseudo-Bulk Top-500 Control
    gfblup_results = {"5fold": {}, "leave_ag": {}}
    cohort_pcs_cache = {}
    cohort_Kbg_cache = {}
    cohort_Kpbulk_cache = {}
    for mk, tlist in gf_cohort_groups.items():
        idx = trait_masks[tlist[0]]
        Kbg_c = center_and_scale_kernel(K_bg_full, idx)
        _, ec = np.linalg.eigh(Kbg_c)
        k_pc = min(bank_cpu.top_pcs.shape[1], len(idx) - 2)
        cohort_pcs_cache[mk] = ec[:, -k_pc:].astype(np.float64)
        cohort_Kbg_cache[mk] = Kbg_c
        cohort_Kpbulk_cache[mk] = center_and_scale_kernel(K_pbulk_full, idx)

    for cv_mode in ("5fold", "leave_ag"):
        print(f"\n--- 2-Kernel REML GFBLUP [{cv_mode}] (Zero Leakage) ---", flush=True)
        for tk in GFBLUP_TRAITS:
            idx = trait_masks[tk]
            mk = idx.tobytes()
            folds = trait_folds_map[(tk, cv_mode)]
            td = traits[tk]
            yv = td["y"][idx].astype(np.float64)
            cov_key = td["cov_key"]
            pcs = cohort_pcs_cache[mk]
            Xc = np.hstack([pcs, traits[cov_key]["y"][idx][:, None]]) if cov_key else pcs
            Xv = np.hstack([np.ones((len(idx), 1), dtype=np.float64), Xc])
            Kbg_c = cohort_Kbg_cache[mk]
            Kpbulk_c = cohort_Kpbulk_cache[mk]

            # 1-Kernel Uniform GBLUP baseline
            pred_gb = np.zeros(len(idx), dtype=np.float64)
            Q0_folds = []
            for fi, (tr, te) in enumerate(folds):
                Q0_tr, _ = _prepare_orthonormal_nullspace(Xv[tr, 1:], len(tr))
                Q0_folds.append(Q0_tr)
                yh, _, _ = predict_1kernel_gblup_fold(
                    yv[tr], Xv[tr], Xv[te], Q0_tr,
                    Kbg_c[np.ix_(tr, tr)], Kbg_c[np.ix_(te, tr)], device=dev,
                )
                pred_gb[te] = yh

            # Pseudo-Bulk Top-500 Global UMI Control (2-Kernel REML)
            pred_pb = np.zeros(len(idx), dtype=np.float64)
            w_pb_list = []
            for fi, (tr, te) in enumerate(folds):
                yh, w_hat, _, _ = predict_2kernel_reml_fold(
                    yv[tr], Xv[tr], Xv[te], Q0_folds[fi],
                    Kbg_c[np.ix_(tr, tr)], Kbg_c[np.ix_(te, tr)],
                    Kpbulk_c[np.ix_(tr, tr)], Kpbulk_c[np.ix_(te, tr)], device=dev,
                )
                pred_pb[te] = yh
                w_pb_list.append(w_hat)
            pb_sum = summarize_cv_preds(yv, Xv, pred_gb, pred_pb, folds)
            pb_sum["mean_w_feat"] = round(float(np.mean(w_pb_list)), 4)

            # Spatial 2-Kernel REML GFBLUP across n_domains in [5, 8] x top_k in [300, 500, 1500]
            spatial_models = {}
            for nd in N_DOMAINS_LIST:
                for K in GFBLUP_SCALES:
                    # Cache centered domain kernels for this cohort on the fly
                    pred_sp = np.zeros(len(idx), dtype=np.float64)
                    w_list = []
                    chosen_doms = []
                    for fi, (tr, te) in enumerate(folds):
                        best_m, best_z = selected_dom[(tk, cv_mode, fi, nd, K)]
                        chosen_doms.append(f"{chip_data['chip1']['annots'][nd][best_m]}({best_z:+.2f})")
                        Kft_c = center_and_scale_kernel(K_dom_full[(nd, K, best_m)], idx)
                        yh, w_hat, _, _ = predict_2kernel_reml_fold(
                            yv[tr], Xv[tr], Xv[te], Q0_folds[fi],
                            Kbg_c[np.ix_(tr, tr)], Kbg_c[np.ix_(te, tr)],
                            Kft_c[np.ix_(tr, tr)], Kft_c[np.ix_(te, tr)], device=dev,
                        )
                        pred_sp[te] = yh
                        w_list.append(w_hat)
                    sp_sum = summarize_cv_preds(yv, Xv, pred_gb, pred_sp, folds)
                    sp_sum["mean_w_feat"] = round(float(np.mean(w_list)), 4)
                    sp_sum["delta_pr_vs_pbulk"] = round(sp_sum["partial_r_gfblup"] - pb_sum["partial_r_gfblup"], 4)
                    sp_sum["selected_domains"] = chosen_doms
                    spatial_models[f"nd{nd}_K{K}"] = sp_sum

            gfblup_results[cv_mode][tk] = {
                "n": int(len(idx)),
                "gblup_r": pb_sum["r_gblup"],
                "gblup_partial_r": pb_sum["partial_r_gblup"],
                "pseudobulk_top500": pb_sum,
                "spatial_2kernel": spatial_models,
            }
            print(
                f"  {tk:10s} (GBLUP pr={pb_sum['partial_r_gblup']:.4f}): "
                f"PBulk500 dpr={pb_sum['delta_partial_r']:+.4f}(w={pb_sum['mean_w_feat']:.2f}) | "
                f"nd5[K300={spatial_models['nd5_K300']['delta_partial_r']:+.4f}(w={spatial_models['nd5_K300']['mean_w_feat']:.2f}), "
                f"K500={spatial_models['nd5_K500']['delta_partial_r']:+.4f}(w={spatial_models['nd5_K500']['mean_w_feat']:.2f}), "
                f"K1500={spatial_models['nd5_K1500']['delta_partial_r']:+.4f}(w={spatial_models['nd5_K1500']['mean_w_feat']:.2f})] | "
                f"nd8[K300={spatial_models['nd8_K300']['delta_partial_r']:+.4f}, "
                f"K500={spatial_models['nd8_K500']['delta_partial_r']:+.4f}, "
                f"K1500={spatial_models['nd8_K1500']['delta_partial_r']:+.4f}]",
                flush=True,
            )

    peak_vram_gb = torch.cuda.max_memory_allocated(dev) / 1e9
    elapsed = time.time() - t0
    print(f"\n=== COMPLETE in {elapsed:.1f}s | Peak GPU 1 VRAM = {peak_vram_gb:.3f} GB ===", flush=True)

    summary = {
        "psg_version": psg.__version__,
        "n_bank_genes": G_bank,
        "n_active_bank_genes": int((bank_cpu.effective_ranks > 0).sum()),
        "chips": {
            cname: {
                "n_valid_spots": chip_data[cname]["n_valid_spots"],
                "domains_n5": [
                    {"name": chip_data[cname]["annots"][5][i], "area_pct": round(100.0 * int(chip_data[cname]["dom_meta"][5]["sizes"][i]) / chip_data[cname]["n_valid_spots"], 2)}
                    for i in range(5)
                ],
                "domains_n8": [
                    {"name": chip_data[cname]["annots"][8][i], "area_pct": round(100.0 * int(chip_data[cname]["dom_meta"][8]["sizes"][i]) / chip_data[cname]["n_valid_spots"], 2)}
                    for i in range(8)
                ],
            }
            for cname, _ in CHIPS
        },
        "cross_chip_alignment": {str(nd): cross_chip_alignment[nd] for nd in N_DOMAINS_LIST},
        "neg_control_fpr": neg_ctrl_fpr,
        "multiscale_mapping": multiscale_results,
        "gfblup_2kernel": gfblup_results,
        "peak_gpu1_vram_gb": round(peak_vram_gb, 4),
        "elapsed_seconds": round(elapsed, 1),
    }
    out_json = OUT / "multiscale_gfblup_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
