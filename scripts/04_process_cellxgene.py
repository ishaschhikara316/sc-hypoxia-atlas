#!/usr/bin/env python3
"""
04_process_cellxgene.py
Process CellxGene Census AnnData objects with scanpy.

Steps:
  1. Load each tissue's h5ad file
  2. Basic QC: filter cells/genes, normalize, log1p
  3. Subsample to max 100K cells per tissue (memory guard)
  4. Save processed AnnData objects

If CellxGene data is not available, exits gracefully (HPA-only mode).
"""

import os
import sys
import json
import time
import gc

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import matplotlib
matplotlib.use('Agg')
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

try:
    import scanpy as sc
    import anndata as ad
except ImportError:
    print("ERROR: scanpy/anndata not installed. Install with:")
    print("  pip install scanpy anndata")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CELLXGENE_DIR = os.path.join(BASE, "data", "cellxgene")
OUTPUT_DIR = os.path.join(BASE, "data", "cellxgene", "processed")
GENE_SETS_DIR = os.path.join(BASE, "data", "gene_sets")

MAX_CELLS_PER_TISSUE = 100_000
MIN_GENES_PER_CELL = 200
MIN_CELLS_PER_GENE = 10

TARGET_TISSUES = [
    "liver", "kidney", "lung", "heart", "brain", "pancreas",
    "colon", "stomach", "skin", "blood", "bone_marrow",
    "breast", "prostate", "bladder",
]


def load_target_genes():
    """Load all target genes from gene sets."""
    master_path = os.path.join(GENE_SETS_DIR, "all_gene_sets.json")
    if not os.path.exists(master_path):
        print("WARNING: Gene sets not found. Will process all genes.")
        return None

    with open(master_path, "r") as f:
        gene_sets = json.load(f)

    all_genes = set()
    for gs_genes in gene_sets.values():
        all_genes.update(gs_genes)

    return all_genes


def process_tissue(tissue_name, h5ad_path, target_genes=None):
    """
    Process a single tissue AnnData.

    Parameters
    ----------
    tissue_name : str
        Tissue identifier.
    h5ad_path : str
        Path to the raw .h5ad file.
    target_genes : set or None
        If provided, report overlap statistics.

    Returns
    -------
    bool
        True if processing succeeded.
    """
    print(f"\n  [{tissue_name}] Loading {h5ad_path} ...")
    start = time.time()

    try:
        adata = sc.read_h5ad(h5ad_path)
    except Exception as e:
        print(f"  [{tissue_name}] ERROR loading: {e}")
        return False

    print(f"  [{tissue_name}] Raw: {adata.n_obs:,} cells x {adata.n_vars:,} genes")

    # Ensure gene names are used (not Ensembl IDs)
    # Try columns in order of preference for gene symbols
    gene_col = None
    for col in ["gene_symbols", "gene_name", "gene_symbol", "feature_name"]:
        if col in adata.var.columns:
            # Check first non-null value isn't an Ensembl ID
            sample = str(adata.var[col].iloc[0])
            if not sample.startswith("ENSG"):
                gene_col = col
                break
    # Fallback: if var_names are Ensembl IDs and feature_name exists, use it even if mixed
    if gene_col is None and "feature_name" in adata.var.columns:
        if str(adata.var_names[0]).startswith("ENSG"):
            gene_col = "feature_name"
    if gene_col:
        adata.var_names = adata.var[gene_col].astype(str).values
        adata.var_names_make_unique()
    # Clear raw layer so downstream scoring uses updated var_names
    adata.raw = None

    # Report target gene overlap
    if target_genes is not None:
        found = set(adata.var_names) & target_genes
        print(f"  [{tissue_name}] Target genes found: {len(found)} / {len(target_genes)}")

    # Basic QC filtering
    print(f"  [{tissue_name}] QC filtering ...")
    sc.pp.filter_cells(adata, min_genes=MIN_GENES_PER_CELL)
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS_PER_GENE)
    print(f"  [{tissue_name}] After QC: {adata.n_obs:,} cells x {adata.n_vars:,} genes")

    # Subsample if too large
    if adata.n_obs > MAX_CELLS_PER_TISSUE:
        print(f"  [{tissue_name}] Subsampling to {MAX_CELLS_PER_TISSUE:,} cells ...")
        np.random.seed(42)
        idx = np.random.choice(adata.n_obs, MAX_CELLS_PER_TISSUE, replace=False)
        idx.sort()
        adata = adata[idx].copy()

    # Store raw counts before normalization
    adata.layers["counts"] = adata.X.copy()

    # Normalize and log-transform
    print(f"  [{tissue_name}] Normalizing ...")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Save
    out_path = os.path.join(OUTPUT_DIR, f"{tissue_name}_processed.h5ad")
    adata.write_h5ad(out_path)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    elapsed = time.time() - start

    print(f"  [{tissue_name}] Saved: {out_path} ({size_mb:.1f} MB, {elapsed:.0f}s)")

    # Report cell types
    if "cell_type" in adata.obs.columns:
        ct_counts = adata.obs["cell_type"].value_counts()
        print(f"  [{tissue_name}] Cell types: {len(ct_counts)}")
        for ct, count in ct_counts.head(10).items():
            print(f"    {ct}: {count:,}")
        if len(ct_counts) > 10:
            print(f"    ... and {len(ct_counts) - 10} more")

    # Free memory
    del adata
    gc.collect()

    return True


def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- CELLXGENE DATA PROCESSING")
    print("=" * 70)

    # Check if CellxGene data exists
    if not os.path.exists(CELLXGENE_DIR):
        print("\n[CellxGene] No data directory found. Running in HPA-only mode.")
        print("[CellxGene] To include CellxGene data, run 01_download_data.py first.")
        return

    # Find available tissue files
    available = []
    for tissue in TARGET_TISSUES:
        path = os.path.join(CELLXGENE_DIR, f"{tissue}.h5ad")
        if os.path.exists(path):
            available.append((tissue, path))

    if not available:
        print("\n[CellxGene] No h5ad files found. Running in HPA-only mode.")
        return

    print(f"\n[CellxGene] Found {len(available)} / {len(TARGET_TISSUES)} tissues")

    # Load target genes
    target_genes = load_target_genes()

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Process each tissue
    success = 0
    failed = 0
    for tissue_name, h5ad_path in available:
        # Skip if already processed
        out_path = os.path.join(OUTPUT_DIR, f"{tissue_name}_processed.h5ad")
        if os.path.exists(out_path):
            print(f"\n  [{tissue_name}] Already processed, skipping.")
            success += 1
            continue

        ok = process_tissue(tissue_name, h5ad_path, target_genes)
        if ok:
            success += 1
        else:
            failed += 1

    # Summary
    print()
    print("=" * 70)
    print("CELLXGENE PROCESSING COMPLETE")
    print(f"  Processed:   {success}")
    print(f"  Failed:      {failed}")
    print(f"  Output dir:  {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
