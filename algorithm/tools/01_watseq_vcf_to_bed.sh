#!/usr/bin/env bash
# =============================================================================
# 01_watseq_vcf_to_bed.sh
# Convert WatSeq 21-chromosome VCFs into two PLINK1 .bed sets per chromosome:
#   cis/<chr>.{bed,bim,fam} : biallelic ACGT SNPs inside +-50 kb gene windows,
#                             geno<=0.10, maf>=0.01 (cohort-specific QC is redone
#                             later inside psg.build_gene_basis_bank)
#   bg/<chr>.{bed,bim,fam}  : genome-wide background SNPs for K_bg,
#                             geno<=0.05, maf>=0.05, >=50 kb spacing
# Resource policy: <= 4 chromosomes in parallel x 8 threads (32 threads), 16 GB each.
# =============================================================================
set -euo pipefail

PLINK2=/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/envs/bio_cli/bin/plink2
VCF_DIR=/mnt/tank/caoxiaohan/Project1/data/wheat/watseq/vcf
CIS_BED_INT=/mnt/tank/caoxiaohan/Project1/data/wheat/processed/annot/wheat_genes_cis_50kb.bed
OUT=/mnt/tank/caoxiaohan/Project1/plant_spatial_gwas/genotype/watseq
PARALLEL=${PARALLEL:-4}
THREADS=${THREADS:-8}

mkdir -p "$OUT/cis" "$OUT/bg" "$OUT/ranges" "$OUT/logs"
export TMPDIR="$OUT/.tmp"; mkdir -p "$TMPDIR"

exec 9>"$OUT/logs/convert.lock"
flock -n 9 || { echo "Another conversion is running"; exit 1; }

# Integer 1..21 -> chr1A,chr1B,chr1D,...,chr7D (verified against wheat_genes.bed gene IDs)
CHRS=()
for i in 1 2 3 4 5 6 7; do for s in A B D; do CHRS+=("chr${i}${s}"); done; done

for idx in "${!CHRS[@]}"; do
  c="${CHRS[$idx]}"; n=$((idx + 1))
  awk -v n="$n" -v c="$c" 'BEGIN{OFS="\t"} $1==n {print c, $2, $3, $4}' "$CIS_BED_INT" > "$OUT/ranges/${c}.cis50kb.bed"
done

convert_one() {
  local c="$1"
  local vcf="$VCF_DIR/${c}.SNP.Missing-unphasing.ID.ann.finalSID.allele2_retain.hard_retain.InbreedingCoeff_retain.clean.vcf.gz"
  if [[ -s "$OUT/cis/${c}.bed" && -s "$OUT/bg/${c}.bed" ]]; then
    echo "[$(date '+%F %T')] skip $c (done)"; return 0
  fi
  echo "[$(date '+%F %T')] start $c"
  # Step 1: import once to pgen (fast re-use for both outputs)
  "$PLINK2" --vcf "$vcf" --allow-extra-chr --snps-only just-acgt --max-alleles 2 \
    --set-all-var-ids '@:#' --new-id-max-allele-len 1 missing \
    --geno 0.10 --maf 0.01 --threads "$THREADS" --memory 16000 \
    --make-pgen --out "$TMPDIR/${c}" > "$OUT/logs/${c}.import.log" 2>&1
  # Step 2a: cis-window SNPs
  "$PLINK2" --pfile "$TMPDIR/${c}" --allow-extra-chr --extract bed0 "$OUT/ranges/${c}.cis50kb.bed" \
    --threads "$THREADS" --memory 16000 --make-bed --out "$OUT/cis/${c}" > "$OUT/logs/${c}.cis.log" 2>&1
  # Step 2b: background SNPs
  "$PLINK2" --pfile "$TMPDIR/${c}" --allow-extra-chr --geno 0.05 --maf 0.05 --bp-space 50000 \
    --threads "$THREADS" --memory 16000 --make-bed --out "$OUT/bg/${c}" > "$OUT/logs/${c}.bg.log" 2>&1
  rm -f "$TMPDIR/${c}".pgen "$TMPDIR/${c}".pvar "$TMPDIR/${c}".psam
  echo "[$(date '+%F %T')] done $c  cis=$(wc -l < "$OUT/cis/${c}.bim")  bg=$(wc -l < "$OUT/bg/${c}.bim")"
}
export -f convert_one
export PLINK2 VCF_DIR OUT THREADS TMPDIR

printf '%s\n' "${CHRS[@]}" | xargs -P "$PARALLEL" -I{} bash -c 'convert_one "$@"' _ {} 2>&1 | tee -a "$OUT/logs/convert.log"
echo "[$(date '+%F %T')] ALL DONE" | tee -a "$OUT/logs/convert.log"
