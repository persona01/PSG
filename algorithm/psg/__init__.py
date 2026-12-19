"""
Plant Spatial Genetics (PSG v2.5.1)
=================================
GPU-accelerated individual-level spatial quantitative genetics framework
for diploid and polyploid plants.
"""

import os

# Prevent OpenBLAS thread-pool segfaults (exit code 139) on >128-core servers
os.environ.setdefault("OPENBLAS_NUM_THREADS", "64")
os.environ.setdefault("OMP_NUM_THREADS", "64")
os.environ.setdefault("MKL_NUM_THREADS", "64")

from .spatial import (
    HomotypicSpatialResult,
    DomainProgramResult,
    JointDomainProgramResult,
    resolve_top_k,
    split_connected_sections,
    compute_homotypic_specificity,
    aggregate_domain_programs,
    fuse_replicate_domain_programs,
    build_multiscale_domain_weights,
)
from .genetics import (
    GeneBasisBank,
    MajorPeakResult,
    DualScoreResult,
    MultiscaleDualScoreResult,
    MajorPeakDomainProjection,
    MultiKernelVarianceResult,
    BivariateDomainResult,
    GFBLUPResult,
    build_gene_basis_bank,
    compute_projected_ld_structure,
    deduplicate_target_weights_ld,
    DualREMLScoreEngine,
    project_major_peaks_to_domains,
    solve_regularized_multikernel_he,
    estimate_bivariate_domain_covariance,
    evaluate_gfblup_cv,
)
from .polyploid import (
    TriadDecompositionResult,
    SelectionEnrichmentResult,
    shrunk_triad_decomposition,
    stratified_selection_enrichment,
    detect_silenced_breeding_targets,
)
from .io_align import (
    normalize_wheat_chrom,
    classify_wheat_recomb_zone,
    align_watseq_sample_ids,
)
from .io_spatial import (
    RawSpatialSlice,
    load_raw_bin50,
    load_loc_to_v11,
    build_genotyped_gene_alignment,
    scatter_aligned_matrix_to_bank,
    project_loc_weights_to_bank,
)
from .io_genotype import (
    PlinkBed,
    GeneWindowTable,
    LazyGeneWindows,
    open_chromosome_beds,
    build_gene_windows,
    per_chrom_background_grms_from_beds,
    background_grm_from_beds,
)

__version__ = "2.5.1"

__all__ = [
    "HomotypicSpatialResult",
    "DomainProgramResult",
    "JointDomainProgramResult",
    "resolve_top_k",
    "split_connected_sections",
    "compute_homotypic_specificity",
    "aggregate_domain_programs",
    "fuse_replicate_domain_programs",
    "build_multiscale_domain_weights",
    "GeneBasisBank",
    "MajorPeakResult",
    "DualScoreResult",
    "MultiscaleDualScoreResult",
    "MajorPeakDomainProjection",
    "MultiKernelVarianceResult",
    "BivariateDomainResult",
    "GFBLUPResult",
    "build_gene_basis_bank",
    "compute_projected_ld_structure",
    "deduplicate_target_weights_ld",
    "DualREMLScoreEngine",
    "project_major_peaks_to_domains",
    "solve_regularized_multikernel_he",
    "estimate_bivariate_domain_covariance",
    "evaluate_gfblup_cv",
    "TriadDecompositionResult",
    "SelectionEnrichmentResult",
    "shrunk_triad_decomposition",
    "stratified_selection_enrichment",
    "detect_silenced_breeding_targets",
    "normalize_wheat_chrom",
    "classify_wheat_recomb_zone",
    "align_watseq_sample_ids",
    "RawSpatialSlice",
    "load_raw_bin50",
    "load_loc_to_v11",
    "build_genotyped_gene_alignment",
    "scatter_aligned_matrix_to_bank",
    "project_loc_weights_to_bank",
    "PlinkBed",
    "GeneWindowTable",
    "LazyGeneWindows",
    "open_chromosome_beds",
    "build_gene_windows",
    "per_chrom_background_grms_from_beds",
    "background_grm_from_beds",
]
