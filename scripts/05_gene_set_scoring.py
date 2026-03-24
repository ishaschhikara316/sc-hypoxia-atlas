#!/usr/bin/env python3
"""
05_gene_set_scoring.py
Score each cell for hypoxia gene set activity.

Methods:
  - scanpy.tl.score_genes() for gene set scoring
  - decoupler.run_aucell() if available (fallback to scanpy-only)

Scores gene sets:
  - Hallmark Hypoxia
  - Altitude genes (114)
  - ROS signature (11)
  - Altitude signature (9)
  - HIF targets

Saves per-cell scores for downstream analysis.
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
except ImportError:
    print("ERROR: scanpy not installed.")
    sys.exit(1)

# Try decoupler
try:
    import decoupler as dc
    HAS_DECOUPLER = True
    print("[Scoring] decoupler available -- will use AUCell scoring.")
except ImportError:
    HAS_DECOUPLER = False
    print("[Scoring] decoupler not available -- using scanpy score_genes only.")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GENE_SETS_DIR = os.path.join(BASE, "data", "gene_sets")
CELLXGENE_DIR = os.path.join(BASE, "data", "cellxgene", "processed")
HPA_DIR = os.path.join(BASE, "data", "hpa", "processed")
SCORES_DIR = os.path.join(BASE, "results", "scores")

TARGET_TISSUES = [
    "liver", "kidney", "lung", "heart", "brain", "pancreas",
    "colon", "stomach", "skin", "blood", "bone_marrow",
    "breast", "prostate", "bladder",
]


def load_gene_sets():
    """Load gene sets from JSON."""
    master_path = os.path.join(GENE_SETS_DIR, "all_gene_sets.json")
    with open(master_path, "r") as f:
        return json.load(f)


def score_cellxgene_data(gene_sets):
    """Score CellxGene single-cell data with gene sets."""
    print("\n" + "-" * 40)
    print("Scoring CellxGene data")
    print("-" * 40)

    if not os.path.exists(CELLXGENE_DIR):
        print("[CellxGene] No processed data found. Skipping.")
        return

    all_scores = []

    for tissue in TARGET_TISSUES:
        h5ad_path = os.path.join(CELLXGENE_DIR, f"{tissue}_processed.h5ad")
        if not os.path.exists(h5ad_path):
            continue

        print(f"\n  [{tissue}] Loading ...")
        adata = sc.read_h5ad(h5ad_path)
        print(f"  [{tissue}] {adata.n_obs:,} cells x {adata.n_vars:,} genes")

        # Use gene symbols as var_names if available (CellxGene stores Ensembl IDs)
        if "gene_symbols" in adata.var.columns:
            adata.var_names = adata.var["gene_symbols"].astype(str).values
            adata.var_names_make_unique()
            # Clear raw layer as it still has old var_names, which breaks score_genes
            adata.raw = None

        available_genes = set(adata.var_names)

        # Score with scanpy
        for gs_name, gs_genes in gene_sets.items():
            overlap = [g for g in gs_genes if g in available_genes]
            if len(overlap) < 3:
                print(f"  [{tissue}] {gs_name}: only {len(overlap)} genes found, skipping.")
                continue

            score_key = f"score_{gs_name}"
            try:
                sc.tl.score_genes(adata, gene_list=overlap, score_name=score_key,
                                  ctrl_size=min(50, adata.n_vars))
                mean_score = adata.obs[score_key].mean()
                print(f"  [{tissue}] {gs_name}: {len(overlap)} genes, "
                      f"mean score = {mean_score:.4f}")
            except Exception as e:
                print(f"  [{tissue}] {gs_name}: scoring failed - {e}")
                continue

        # AUCell scoring with decoupler
        if HAS_DECOUPLER:
            try:
                # Build gene set DataFrame for decoupler
                gs_rows = []
                for gs_name, gs_genes in gene_sets.items():
                    overlap = [g for g in gs_genes if g in available_genes]
                    if len(overlap) >= 3:
                        for g in overlap:
                            gs_rows.append({"source": gs_name, "target": g, "weight": 1.0})

                if gs_rows:
                    gs_df = pd.DataFrame(gs_rows)
                    dc.run_aucell(adata, net=gs_df, source="source", target="target",
                                 use_raw=False)
                    # decoupler stores results in adata.obsm
                    if "aucell_estimate" in adata.obsm:
                        aucell_df = adata.obsm["aucell_estimate"]
                        for col in aucell_df.columns:
                            adata.obs[f"aucell_{col}"] = aucell_df[col].values
                        print(f"  [{tissue}] AUCell: scored {len(aucell_df.columns)} gene sets")
            except Exception as e:
                print(f"  [{tissue}] AUCell failed: {e}")

        # Collect scores per cell
        score_cols = [c for c in adata.obs.columns if c.startswith("score_") or c.startswith("aucell_")]
        if score_cols:
            scores_df = adata.obs[score_cols].copy()
            scores_df["tissue"] = tissue
            if "cell_type" in adata.obs.columns:
                scores_df["cell_type"] = adata.obs["cell_type"].values
            else:
                scores_df["cell_type"] = "unknown"
            all_scores.append(scores_df)

        # Save scored AnnData
        scored_path = os.path.join(CELLXGENE_DIR, f"{tissue}_scored.h5ad")
        adata.write_h5ad(scored_path)

        del adata
        gc.collect()

    # Combine and save
    if all_scores:
        combined = pd.concat(all_scores, axis=0, ignore_index=True)
        combined_path = os.path.join(SCORES_DIR, "cellxgene_scores.csv")
        combined.to_csv(combined_path, index=False)
        print(f"\n[CellxGene] Combined scores: {len(combined):,} cells -> {combined_path}")


def score_hpa_data(gene_sets):
    """
    Score HPA data using mean expression of gene set members.
    HPA provides nTPM per cell type (already aggregated), so we use mean nTPM.
    """
    print("\n" + "-" * 40)
    print("Scoring HPA data")
    print("-" * 40)

    summary_path = os.path.join(HPA_DIR, "hpa_gene_set_summary.csv")
    if os.path.exists(summary_path):
        print(f"[HPA] Gene set summary already exists: {summary_path}")
        summary_df = pd.read_csv(summary_path)
        # Copy to scores directory
        scores_path = os.path.join(SCORES_DIR, "hpa_scores.csv")
        summary_df.to_csv(scores_path, index=False)
        print(f"[HPA] Copied to: {scores_path}")
        return

    # Process from individual tissue CSVs
    combined_path = os.path.join(HPA_DIR, "hpa_combined_long.csv")
    if not os.path.exists(combined_path):
        print("[HPA] No processed data found. Run 03_process_hpa_data.py first.")
        return

    print("[HPA] Loading combined long-format data ...")
    df = pd.read_csv(combined_path)
    print(f"[HPA] {len(df):,} rows")

    all_scores = []
    for gs_name, gs_genes in gene_sets.items():
        gs_set = set(gs_genes)
        gs_df = df[df["gene"].isin(gs_set)]
        if gs_df.empty:
            continue

        # Mean nTPM per cell_type per tissue
        agg = gs_df.groupby(["tissue", "cell_type"])["nTPM"].mean().reset_index()
        agg.rename(columns={"nTPM": "mean_nTPM"}, inplace=True)
        agg["gene_set"] = gs_name
        agg["n_genes_scored"] = gs_df.groupby(["tissue", "cell_type"])["gene"].nunique().values
        agg["n_genes_in_set"] = len(gs_genes)
        all_scores.append(agg)

    if all_scores:
        result = pd.concat(all_scores, ignore_index=True)
        scores_path = os.path.join(SCORES_DIR, "hpa_scores.csv")
        result.to_csv(scores_path, index=False)
        print(f"[HPA] Scores: {len(result):,} rows -> {scores_path}")


def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- GENE SET SCORING")
    print("=" * 70)

    os.makedirs(SCORES_DIR, exist_ok=True)

    gene_sets = load_gene_sets()
    print(f"Loaded {len(gene_sets)} gene sets")

    # Score HPA data
    score_hpa_data(gene_sets)

    # Score CellxGene data
    score_cellxgene_data(gene_sets)

    print()
    print("=" * 70)
    print("GENE SET SCORING COMPLETE")
    print(f"  Scores directory: {SCORES_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
