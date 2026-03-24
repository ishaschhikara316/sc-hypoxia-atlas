#!/usr/bin/env python3
"""
06_cross_tissue_analysis.py
Hero figure: mean hypoxia score by cell type x tissue.

Creates a clustermap (seaborn) with hierarchical clustering of
hypoxia gene set scores across all tissues and cell types.

Uses both HPA and CellxGene data where available.
"""

import os
import sys
import json

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import matplotlib
matplotlib.use('Agg')
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCORES_DIR = os.path.join(BASE, "results", "scores")
FIGURES_DIR = os.path.join(BASE, "results", "figures")
TABLES_DIR = os.path.join(BASE, "results", "tables")

# Gene sets to plot (in priority order)
GENE_SETS_TO_PLOT = [
    "hallmark_hypoxia",
    "ros_signature",
    "altitude_signature",
    "hif_targets",
    "altitude_genes_114",
]


def load_hpa_scores():
    """Load HPA-based scores."""
    path = os.path.join(SCORES_DIR, "hpa_scores.csv")
    if not os.path.exists(path):
        print("[HPA] No scores found.")
        return None

    df = pd.read_csv(path)
    print(f"[HPA] Loaded {len(df):,} score rows")
    return df


def load_cellxgene_scores():
    """Load CellxGene-based scores."""
    path = os.path.join(SCORES_DIR, "cellxgene_scores.csv")
    if not os.path.exists(path):
        print("[CellxGene] No scores found.")
        return None

    df = pd.read_csv(path)
    print(f"[CellxGene] Loaded {len(df):,} score rows")
    return df


def build_hpa_heatmap_matrix(df, gene_set_name):
    """Build cell_type x tissue matrix from HPA scores."""
    gs_df = df[df["gene_set"] == gene_set_name].copy()
    if gs_df.empty:
        return None

    pivot = gs_df.pivot_table(
        index="cell_type",
        columns="tissue",
        values="mean_nTPM",
        aggfunc="mean",
    )

    # Filter: keep cell types present in >= 2 tissues
    valid_rows = pivot.notna().sum(axis=1) >= 2
    pivot = pivot.loc[valid_rows]

    # Fill NaN with 0 for clustering
    pivot = pivot.fillna(0)

    return pivot


def build_cellxgene_heatmap_matrix(df, gene_set_name):
    """Build cell_type x tissue matrix from CellxGene scores."""
    score_col = f"score_{gene_set_name}"
    if score_col not in df.columns:
        return None

    # Aggregate to mean per cell_type per tissue
    agg = df.groupby(["tissue", "cell_type"])[score_col].mean().reset_index()

    pivot = agg.pivot_table(
        index="cell_type",
        columns="tissue",
        values=score_col,
        aggfunc="mean",
    )

    # Filter: keep cell types present in >= 2 tissues
    valid_rows = pivot.notna().sum(axis=1) >= 2
    pivot = pivot.loc[valid_rows]
    pivot = pivot.fillna(0)

    return pivot


def create_clustermap(matrix, title, output_path, figsize=None):
    """Create and save a seaborn clustermap."""
    if matrix is None or matrix.empty:
        print(f"  Skipping {title}: no data")
        return

    n_rows, n_cols = matrix.shape
    if n_rows < 2 or n_cols < 2:
        print(f"  Skipping {title}: too few rows/cols ({n_rows}x{n_cols})")
        return

    # Auto-size figure
    if figsize is None:
        figsize = (max(8, n_cols * 0.8 + 4), max(8, n_rows * 0.35 + 3))

    print(f"  Creating clustermap: {n_rows} cell types x {n_cols} tissues ...")

    # Z-score normalize across rows for better visualization
    matrix_z = matrix.subtract(matrix.mean(axis=1), axis=0)
    row_std = matrix.std(axis=1)
    row_std[row_std == 0] = 1  # avoid division by zero
    matrix_z = matrix_z.divide(row_std, axis=0)

    try:
        g = sns.clustermap(
            matrix_z,
            cmap="RdYlBu_r",
            figsize=figsize,
            dendrogram_ratio=(0.15, 0.08),
            cbar_pos=(0.02, 0.8, 0.03, 0.15),
            linewidths=0.5,
            linecolor="white",
            xticklabels=True,
            yticklabels=True,
            method="ward",
            metric="euclidean",
        )
        g.ax_heatmap.set_xlabel("Tissue", fontsize=12, fontweight="bold")
        g.ax_heatmap.set_ylabel("Cell Type", fontsize=12, fontweight="bold")
        g.ax_heatmap.tick_params(axis="x", labelsize=9, rotation=45)
        g.ax_heatmap.tick_params(axis="y", labelsize=8)
        g.fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

        g.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"  Saved: {output_path}")
    except Exception as e:
        print(f"  ERROR creating clustermap: {e}")


def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- CROSS-TISSUE ANALYSIS")
    print("=" * 70)
    print()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    # Load scores
    hpa_df = load_hpa_scores()
    cxg_df = load_cellxgene_scores()

    if hpa_df is None and cxg_df is None:
        print("ERROR: No scores found. Run 05_gene_set_scoring.py first.")
        sys.exit(1)

    # Generate hero figure for each gene set
    for gs_name in GENE_SETS_TO_PLOT:
        print(f"\n--- {gs_name} ---")

        # HPA heatmap
        if hpa_df is not None:
            matrix = build_hpa_heatmap_matrix(hpa_df, gs_name)
            if matrix is not None:
                title = f"HPA: {gs_name.replace('_', ' ').title()} Score\n(cell type x tissue)"
                out_path = os.path.join(FIGURES_DIR, f"cross_tissue_{gs_name}_hpa.png")
                create_clustermap(matrix, title, out_path)

                # Save table
                table_path = os.path.join(TABLES_DIR, f"cross_tissue_{gs_name}_hpa.csv")
                matrix.to_csv(table_path)
                print(f"  Table: {table_path}")

        # CellxGene heatmap
        if cxg_df is not None:
            matrix = build_cellxgene_heatmap_matrix(cxg_df, gs_name)
            if matrix is not None:
                title = f"CellxGene: {gs_name.replace('_', ' ').title()} Score\n(cell type x tissue)"
                out_path = os.path.join(FIGURES_DIR, f"cross_tissue_{gs_name}_cellxgene.png")
                create_clustermap(matrix, title, out_path)

                table_path = os.path.join(TABLES_DIR, f"cross_tissue_{gs_name}_cellxgene.csv")
                matrix.to_csv(table_path)
                print(f"  Table: {table_path}")

    # Create the main hero figure using Hallmark Hypoxia from HPA (most complete data)
    print("\n--- HERO FIGURE ---")
    if hpa_df is not None:
        hero_matrix = build_hpa_heatmap_matrix(hpa_df, "hallmark_hypoxia")
        if hero_matrix is not None:
            hero_path = os.path.join(FIGURES_DIR, "cross_tissue_heatmap.png")
            create_clustermap(
                hero_matrix,
                "Cross-Tissue Hypoxia Atlas\nHallmark Hypoxia Gene Set Score (Z-score)",
                hero_path,
            )

            # Save the underlying data
            hero_table = os.path.join(TABLES_DIR, "cross_tissue_scores.csv")
            hero_matrix.to_csv(hero_table)
            print(f"  Hero table: {hero_table}")

    print()
    print("=" * 70)
    print("CROSS-TISSUE ANALYSIS COMPLETE")
    print(f"  Figures: {FIGURES_DIR}")
    print(f"  Tables:  {TABLES_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
