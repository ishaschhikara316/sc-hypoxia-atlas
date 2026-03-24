#!/usr/bin/env python3
"""
08_liver_deep_dive.py
Focused analysis of liver cell types connecting to HCC work.

Overlays the 20 HCC signature gene expression on liver single-cell data.
Compares hepatocytes, Kupffer cells, stellate cells, and endothelial cells
in the context of hypoxia and oxidative stress programs.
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
HPA_DIR = os.path.join(BASE, "data", "hpa", "processed")
CELLXGENE_DIR = os.path.join(BASE, "data", "cellxgene", "processed")
GENE_SETS_DIR = os.path.join(BASE, "data", "gene_sets")
FIGURES_DIR = os.path.join(BASE, "results", "figures")
TABLES_DIR = os.path.join(BASE, "results", "tables")

# Key liver cell types for HCC context
LIVER_CELL_TYPES_OF_INTEREST = [
    "hepatocyte", "hepatocytes",
    "kupffer cell", "kupffer cells", "macrophage", "macrophages",
    "stellate cell", "stellate cells", "hepatic stellate cell",
    "endothelial cell", "endothelial cells",
    "cholangiocyte", "cholangiocytes",
    "t cell", "t cells", "nk cell", "nk cells",
    "b cell", "b cells",
    "dendritic cell", "dendritic cells",
]


def load_gene_sets():
    """Load gene sets."""
    master_path = os.path.join(GENE_SETS_DIR, "all_gene_sets.json")
    with open(master_path, "r") as f:
        return json.load(f)


def load_liver_hpa():
    """Load HPA liver data."""
    # Look for liver CSV in processed HPA data
    for fname in os.listdir(HPA_DIR):
        if "liver" in fname.lower() and fname.endswith(".csv"):
            path = os.path.join(HPA_DIR, fname)
            df = pd.read_csv(path, index_col=0)
            print(f"[HPA Liver] Loaded: {df.shape[0]} cell types x {df.shape[1]} genes")
            return df

    # Try combined long format
    combined_path = os.path.join(HPA_DIR, "hpa_combined_long.csv")
    if os.path.exists(combined_path):
        df = pd.read_csv(combined_path)
        liver = df[df["tissue"].str.lower().str.contains("liver", na=False)]
        if not liver.empty:
            pivot = liver.pivot_table(index="cell_type", columns="gene",
                                      values="nTPM", aggfunc="mean").fillna(0)
            print(f"[HPA Liver] From combined: {pivot.shape[0]} cell types x {pivot.shape[1]} genes")
            return pivot

    return None


def load_liver_cellxgene():
    """Load CellxGene liver data if available."""
    try:
        import scanpy as sc
    except ImportError:
        return None

    scored_path = os.path.join(CELLXGENE_DIR, "liver_scored.h5ad")
    processed_path = os.path.join(CELLXGENE_DIR, "liver_processed.h5ad")

    path = scored_path if os.path.exists(scored_path) else processed_path
    if not os.path.exists(path):
        return None

    adata = sc.read_h5ad(path)
    print(f"[CellxGene Liver] Loaded: {adata.n_obs:,} cells x {adata.n_vars:,} genes")
    return adata


def plot_liver_signature_heatmap(hpa_df, gene_sets, output_path):
    """
    Heatmap of signature gene expression across liver cell types (HPA data).
    """
    ros_genes = gene_sets["ros_signature"]
    alt_genes = gene_sets["altitude_signature"]
    all_sig_genes = sorted(set(ros_genes + alt_genes))

    # Filter to available genes
    available = [g for g in all_sig_genes if g in hpa_df.columns]
    if not available:
        print("  No signature genes found in HPA liver data.")
        return

    sig_matrix = hpa_df[available].copy()

    # Remove cell types with all zeros
    sig_matrix = sig_matrix.loc[sig_matrix.sum(axis=1) > 0]

    if sig_matrix.empty:
        print("  No non-zero expression found.")
        return

    # Create annotation for gene source
    gene_colors = {}
    for g in available:
        if g in ros_genes and g in alt_genes:
            gene_colors[g] = "#9b59b6"  # purple = both
        elif g in ros_genes:
            gene_colors[g] = "#e74c3c"  # red = ROS
        else:
            gene_colors[g] = "#3498db"  # blue = altitude

    # Log-transform for better visualization
    sig_matrix_log = np.log1p(sig_matrix)

    fig_height = max(6, sig_matrix.shape[0] * 0.5)
    fig_width = max(8, sig_matrix.shape[1] * 0.6 + 3)

    try:
        g = sns.clustermap(
            sig_matrix_log,
            cmap="YlOrRd",
            figsize=(fig_width, fig_height),
            linewidths=0.5,
            linecolor="white",
            xticklabels=True,
            yticklabels=True,
            col_cluster=True,
            row_cluster=True if sig_matrix.shape[0] > 2 else False,
            dendrogram_ratio=(0.12, 0.08),
            cbar_kws={"label": "log(nTPM + 1)"},
        )

        # Color x-axis labels by signature
        for tick_label in g.ax_heatmap.get_xticklabels():
            gene = tick_label.get_text()
            if gene in gene_colors:
                tick_label.set_color(gene_colors[gene])
                tick_label.set_fontweight("bold")

        g.fig.suptitle(
            "HCC Signature Gene Expression in Liver Cell Types\n"
            "Red=ROS signature | Blue=Altitude signature | Purple=Both",
            fontsize=13, fontweight="bold", y=1.05,
        )

        g.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"  Saved: {output_path}")
    except Exception as e:
        print(f"  ERROR: {e}")


def plot_liver_cell_type_comparison(hpa_df, gene_sets, output_path):
    """
    Bar chart comparing gene set scores across key liver cell types.
    """
    gene_set_names = ["hallmark_hypoxia", "ros_signature", "altitude_signature", "hif_targets"]
    results = []

    for gs_name in gene_set_names:
        genes = gene_sets.get(gs_name, [])
        available = [g for g in genes if g in hpa_df.columns]
        if not available:
            continue

        for cell_type in hpa_df.index:
            mean_expr = hpa_df.loc[cell_type, available].mean()
            results.append({
                "cell_type": cell_type,
                "gene_set": gs_name.replace("_", " ").title(),
                "mean_expression": mean_expr,
            })

    if not results:
        print("  No data for bar chart.")
        return

    results_df = pd.DataFrame(results)

    # Filter to key cell types (fuzzy match)
    key_types = []
    for ct in results_df["cell_type"].unique():
        ct_lower = ct.lower()
        if any(k in ct_lower for k in ["hepato", "kupffer", "stellat", "endothel",
                                         "cholangio", "macrophage", "t cell", "nk"]):
            key_types.append(ct)

    if not key_types:
        # Use all cell types
        key_types = results_df["cell_type"].unique()[:10]

    plot_df = results_df[results_df["cell_type"].isin(key_types)]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=plot_df, x="cell_type", y="mean_expression",
                hue="gene_set", ax=ax, palette="Set2")

    ax.set_xlabel("Cell Type", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean Expression (nTPM)", fontsize=12, fontweight="bold")
    ax.set_title("Hypoxia Gene Set Expression in Liver Cell Types\nRelevance to HCC Microenvironment",
                 fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.legend(title="Gene Set", fontsize=8, title_fontsize=9, bbox_to_anchor=(1.05, 1))

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- LIVER DEEP DIVE")
    print("=" * 70)
    print()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    # Load gene sets
    gene_sets = load_gene_sets()

    # Load liver data
    hpa_liver = load_liver_hpa()
    cxg_liver = load_liver_cellxgene()

    if hpa_liver is None and cxg_liver is None:
        print("ERROR: No liver data found. Run previous steps first.")
        sys.exit(1)

    # Analysis using HPA data
    if hpa_liver is not None:
        print("\n--- HPA Liver Analysis ---")

        # Signature gene heatmap
        print("\n  Creating signature gene heatmap ...")
        plot_liver_signature_heatmap(
            hpa_liver, gene_sets,
            os.path.join(FIGURES_DIR, "liver_signature_heatmap.png"),
        )

        # Cell type comparison bar chart
        print("\n  Creating cell type comparison ...")
        plot_liver_cell_type_comparison(
            hpa_liver, gene_sets,
            os.path.join(FIGURES_DIR, "liver_cell_type_comparison.png"),
        )

        # Save liver expression table
        print("\n  Saving liver expression tables ...")
        sig_genes = sorted(set(gene_sets["ros_signature"] + gene_sets["altitude_signature"]))
        available = [g for g in sig_genes if g in hpa_liver.columns]
        if available:
            liver_table = hpa_liver[available].copy()
            liver_table.to_csv(os.path.join(TABLES_DIR, "liver_signature_expression.csv"))
            print(f"  Saved liver signature expression table")

    # Analysis using CellxGene data
    if cxg_liver is not None:
        print("\n--- CellxGene Liver Analysis ---")

        import scanpy as sc

        # Check for score columns
        score_cols = [c for c in cxg_liver.obs.columns
                      if c.startswith("score_") or c.startswith("aucell_")]

        if score_cols and "cell_type" in cxg_liver.obs.columns:
            # Aggregate scores per cell type
            agg = cxg_liver.obs.groupby("cell_type")[score_cols].mean()
            agg_path = os.path.join(TABLES_DIR, "liver_cellxgene_scores.csv")
            agg.to_csv(agg_path)
            print(f"  CellxGene liver scores: {agg_path}")

            # Violin plots for key scores
            for score_col in score_cols[:4]:  # first 4 scores
                try:
                    fig, ax = plt.subplots(figsize=(14, 6))
                    sc.pl.violin(cxg_liver, keys=score_col, groupby="cell_type",
                                 ax=ax, show=False, rotation=45)
                    ax.set_title(f"Liver: {score_col}", fontweight="bold")
                    plt.tight_layout()
                    safe_name = score_col.replace("score_", "").replace("aucell_", "")
                    fig_path = os.path.join(FIGURES_DIR, f"liver_violin_{safe_name}.png")
                    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
                    plt.close(fig)
                    print(f"  Saved: {fig_path}")
                except Exception as e:
                    print(f"  Violin plot failed for {score_col}: {e}")

        del cxg_liver

    # Create combined liver deep dive figure
    if hpa_liver is not None:
        print("\n--- Combined Liver Deep Dive Figure ---")
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))

        # Panel A: ROS signature per cell type
        ros_genes = [g for g in gene_sets["ros_signature"] if g in hpa_liver.columns]
        if ros_genes:
            ros_scores = hpa_liver[ros_genes].mean(axis=1).sort_values(ascending=True)
            axes[0, 0].barh(range(len(ros_scores)), ros_scores.values,
                            color=plt.cm.Reds(np.linspace(0.3, 0.9, len(ros_scores))))
            axes[0, 0].set_yticks(range(len(ros_scores)))
            axes[0, 0].set_yticklabels(ros_scores.index, fontsize=8)
            axes[0, 0].set_xlabel("Mean nTPM")
            axes[0, 0].set_title("A) ROS Signature Expression", fontweight="bold")

        # Panel B: Altitude signature per cell type
        alt_genes = [g for g in gene_sets["altitude_signature"] if g in hpa_liver.columns]
        if alt_genes:
            alt_scores = hpa_liver[alt_genes].mean(axis=1).sort_values(ascending=True)
            axes[0, 1].barh(range(len(alt_scores)), alt_scores.values,
                            color=plt.cm.Blues(np.linspace(0.3, 0.9, len(alt_scores))))
            axes[0, 1].set_yticks(range(len(alt_scores)))
            axes[0, 1].set_yticklabels(alt_scores.index, fontsize=8)
            axes[0, 1].set_xlabel("Mean nTPM")
            axes[0, 1].set_title("B) Altitude Signature Expression", fontweight="bold")

        # Panel C: Individual signature gene expression
        all_sig = sorted(set(ros_genes + alt_genes))
        if all_sig and len(hpa_liver) > 0:
            sig_data = hpa_liver[all_sig]
            top_ct = sig_data.mean(axis=1).nlargest(8).index
            plot_data = sig_data.loc[top_ct]
            sns.heatmap(np.log1p(plot_data), ax=axes[1, 0], cmap="YlOrRd",
                        xticklabels=True, yticklabels=True, linewidths=0.5,
                        cbar_kws={"label": "log(nTPM+1)"})
            axes[1, 0].set_title("C) Top Cell Types x Signature Genes", fontweight="bold")
            axes[1, 0].tick_params(axis="x", labelsize=8, rotation=45)
            axes[1, 0].tick_params(axis="y", labelsize=8)

        # Panel D: Hallmark Hypoxia score comparison
        hallmark_genes = [g for g in gene_sets["hallmark_hypoxia"] if g in hpa_liver.columns]
        if hallmark_genes:
            hallmark_scores = hpa_liver[hallmark_genes].mean(axis=1).sort_values(ascending=True)
            axes[1, 1].barh(range(len(hallmark_scores)), hallmark_scores.values,
                            color=plt.cm.Purples(np.linspace(0.3, 0.9, len(hallmark_scores))))
            axes[1, 1].set_yticks(range(len(hallmark_scores)))
            axes[1, 1].set_yticklabels(hallmark_scores.index, fontsize=8)
            axes[1, 1].set_xlabel("Mean nTPM")
            axes[1, 1].set_title("D) Hallmark Hypoxia Score", fontweight="bold")

        fig.suptitle("Liver Deep Dive: Hypoxia Programs in the HCC Microenvironment",
                     fontsize=15, fontweight="bold", y=1.01)
        plt.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, "liver_deep_dive.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: liver_deep_dive.png")

    print()
    print("=" * 70)
    print("LIVER DEEP DIVE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
