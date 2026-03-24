#!/usr/bin/env python3
"""
03_process_hpa_data.py
Parse the HPA single-cell nTPM matrix.

Steps:
  1. Read the TSV file (Gene, Tissue, Cell type, nTPM columns)
  2. Pivot to cell_type x gene matrix per tissue
  3. Filter to genes present in our gene sets
  4. Save processed matrices as CSV and a combined pickle
"""

import os
import sys
import json
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import matplotlib
matplotlib.use('Agg')
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HPA_DIR = os.path.join(BASE, "data", "hpa")
GENE_SETS_DIR = os.path.join(BASE, "data", "gene_sets")
OUTPUT_DIR = os.path.join(BASE, "data", "hpa", "processed")


def find_hpa_tsv():
    """Locate the HPA TSV file."""
    for fname in os.listdir(HPA_DIR):
        if fname.endswith(".tsv") and "single_cell" in fname:
            return os.path.join(HPA_DIR, fname)
    # Fallback: any TSV in the directory
    for fname in os.listdir(HPA_DIR):
        if fname.endswith(".tsv"):
            return os.path.join(HPA_DIR, fname)
    return None


def load_gene_sets():
    """Load all gene sets and return the union of all genes."""
    master_path = os.path.join(GENE_SETS_DIR, "all_gene_sets.json")
    if not os.path.exists(master_path):
        print("ERROR: Gene sets not found. Run 02_define_gene_sets.py first.")
        sys.exit(1)

    with open(master_path, "r") as f:
        gene_sets = json.load(f)

    all_genes = set()
    for gs_name, genes in gene_sets.items():
        all_genes.update(genes)

    print(f"  Loaded {len(gene_sets)} gene sets, {len(all_genes)} unique genes total.")
    return gene_sets, all_genes


def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- HPA DATA PROCESSING")
    print("=" * 70)
    print()

    # Find TSV
    tsv_path = find_hpa_tsv()
    if tsv_path is None:
        print("ERROR: HPA TSV file not found. Run 01_download_data.py first.")
        sys.exit(1)
    print(f"[HPA] Reading: {tsv_path}")

    # Load gene sets
    gene_sets, target_genes = load_gene_sets()

    # Read TSV
    print("[HPA] Loading TSV (this may take a moment) ...")
    start = time.time()
    df = pd.read_csv(tsv_path, sep="\t")
    elapsed = time.time() - start
    print(f"[HPA] Loaded {len(df):,} rows x {len(df.columns)} columns in {elapsed:.1f}s")
    print(f"[HPA] Columns: {list(df.columns)}")

    # Identify column names (HPA may use 'Gene name', 'Tissue', 'Cell type', 'nTPM')
    col_gene = None
    col_tissue = None
    col_celltype = None
    col_ntpm = None

    for c in df.columns:
        cl = c.lower().strip()
        if cl in ("gene name", "gene", "gene_name"):
            col_gene = c
        elif cl in ("tissue", "tissue_name"):
            col_tissue = c
        elif cl in ("cell type", "cell_type", "celltype"):
            col_celltype = c
        elif cl in ("ntpm", "ntpm_value", "read count", "tpm"):
            col_ntpm = c

    if col_gene is None or col_tissue is None or col_celltype is None or col_ntpm is None:
        print(f"ERROR: Could not identify required columns.")
        print(f"  gene={col_gene}, tissue={col_tissue}, celltype={col_celltype}, ntpm={col_ntpm}")
        print(f"  Available: {list(df.columns)}")
        sys.exit(1)

    print(f"[HPA] Using columns: gene={col_gene}, tissue={col_tissue}, "
          f"celltype={col_celltype}, value={col_ntpm}")

    # Filter to target genes
    df_filtered = df[df[col_gene].isin(target_genes)].copy()
    found_genes = set(df_filtered[col_gene].unique())
    missing = target_genes - found_genes
    print(f"[HPA] {len(found_genes)} / {len(target_genes)} target genes found in HPA data.")
    if missing:
        print(f"[HPA] Missing genes ({len(missing)}): {sorted(missing)[:20]}{'...' if len(missing)>20 else ''}")

    # Get unique tissues
    tissues = sorted(df_filtered[col_tissue].unique())
    print(f"[HPA] Tissues: {len(tissues)}")

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Pivot per tissue: cell_type x gene
    tissue_matrices = {}
    for tissue in tissues:
        tissue_df = df_filtered[df_filtered[col_tissue] == tissue]

        # Pivot
        try:
            pivoted = tissue_df.pivot_table(
                index=col_celltype,
                columns=col_gene,
                values=col_ntpm,
                aggfunc="mean",
            )
        except Exception as e:
            print(f"  WARNING: pivot failed for {tissue}: {e}")
            continue

        pivoted = pivoted.fillna(0)
        tissue_matrices[tissue] = pivoted

        # Save per-tissue CSV
        safe_name = tissue.replace(" ", "_").replace("/", "_").lower()
        csv_path = os.path.join(OUTPUT_DIR, f"hpa_{safe_name}.csv")
        pivoted.to_csv(csv_path)
        print(f"  {tissue}: {pivoted.shape[0]} cell types x {pivoted.shape[1]} genes -> {csv_path}")

    # Save combined: long-format table for easy cross-tissue analysis
    print()
    print("[HPA] Creating combined cross-tissue table ...")
    combined_rows = []
    for tissue, mat in tissue_matrices.items():
        for cell_type in mat.index:
            for gene in mat.columns:
                combined_rows.append({
                    "tissue": tissue,
                    "cell_type": cell_type,
                    "gene": gene,
                    "nTPM": mat.loc[cell_type, gene],
                })

    combined_df = pd.DataFrame(combined_rows)
    combined_path = os.path.join(OUTPUT_DIR, "hpa_combined_long.csv")
    combined_df.to_csv(combined_path, index=False)
    print(f"[HPA] Combined table: {len(combined_df):,} rows -> {combined_path}")

    # Save gene-set-specific summaries
    print()
    print("[HPA] Generating gene-set summaries per tissue ...")
    summary_rows = []
    for tissue, mat in tissue_matrices.items():
        available_genes_in_mat = set(mat.columns)
        for gs_name, gs_genes in gene_sets.items():
            overlap = list(available_genes_in_mat & set(gs_genes))
            if len(overlap) == 0:
                continue
            gene_subset = mat[overlap]
            for cell_type in gene_subset.index:
                mean_expr = gene_subset.loc[cell_type].mean()
                summary_rows.append({
                    "tissue": tissue,
                    "cell_type": cell_type,
                    "gene_set": gs_name,
                    "mean_nTPM": mean_expr,
                    "n_genes_scored": len(overlap),
                    "n_genes_in_set": len(gs_genes),
                })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OUTPUT_DIR, "hpa_gene_set_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"[HPA] Gene set summary: {len(summary_df):,} rows -> {summary_path}")

    # Final summary
    print()
    print("=" * 70)
    print("HPA PROCESSING COMPLETE")
    print(f"  Tissues processed:   {len(tissue_matrices)}")
    total_ct = sum(m.shape[0] for m in tissue_matrices.values())
    print(f"  Total cell types:    {total_ct}")
    print(f"  Target genes found:  {len(found_genes)}")
    print(f"  Output directory:    {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
