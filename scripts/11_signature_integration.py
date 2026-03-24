#!/usr/bin/env python3
"""
11_signature_integration.py
Integrate the 20 HCC signature genes across tissues using HPA data.

For each of the 20 signature genes (11 ROS + 9 altitude, HMOX1 shared),
compute mean expression per cell type across all available tissues.
Produce a summary heatmap (20 genes x top cell types) and a CSV table.

Signature genes (20 unique):
  ROS (11):      TXNRD1, MAFG, G6PD, SQSTM1, SLC7A11, GSR, NCF2,
                 MSRA, HMOX1, GLRX2, BACH1
  Altitude (9):  LDHA, GRB2, HK2, SENP1, CDC42, GC, EPO, AEBP2, HMOX1

Saves to results/figures/ and results/tables/.
"""

import os
import sys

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

HPA_DIR = os.path.join(BASE, "data", "hpa", "processed")
FIGURES_DIR = os.path.join(BASE, "results", "figures")
TABLES_DIR = os.path.join(BASE, "results", "tables")

ROS_GENES = [
    "TXNRD1", "MAFG", "G6PD", "SQSTM1", "SLC7A11",
    "GSR", "NCF2", "MSRA", "HMOX1", "GLRX2", "BACH1",
]
ALTITUDE_GENES = [
    "LDHA", "GRB2", "HK2", "SENP1", "CDC42",
    "GC", "EPO", "AEBP2", "HMOX1",
]

ALL_SIGNATURE_GENES = sorted(set(ROS_GENES + ALTITUDE_GENES))  # 19 unique


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_hpa_data():
    """
    Load HPA processed data. Tries combined long-format first, then
    individual tissue CSVs.

    Returns a long-format DataFrame with columns:
        tissue, cell_type, gene, nTPM
    """
    # Try combined long format
    combined_path = os.path.join(HPA_DIR, "hpa_combined_long.csv")
    if os.path.exists(combined_path):
        df = pd.read_csv(combined_path)
        print(f"  Loaded combined HPA: {len(df):,} rows")
        # Standardise column names
        col_map = {}
        for c in df.columns:
            if c.lower() in ("ntpm", "value", "expression"):
                col_map[c] = "nTPM"
        if col_map:
            df = df.rename(columns=col_map)
        return df

    # Fallback: load individual tissue CSVs (wide format, cell type x gene)
    if not os.path.isdir(HPA_DIR):
        return None

    dfs = []
    for fname in sorted(os.listdir(HPA_DIR)):
        if not fname.endswith(".csv"):
            continue
        path = os.path.join(HPA_DIR, fname)
        tissue_df = pd.read_csv(path, index_col=0)
        tissue_name = fname.replace(".csv", "").replace("_", " ").title()

        # Melt to long format
        idx_name = tissue_df.index.name or "index"
        tissue_long = tissue_df.reset_index().melt(
            id_vars=[idx_name],
            var_name="gene",
            value_name="nTPM",
        )
        tissue_long = tissue_long.rename(columns={idx_name: "cell_type"})
        tissue_long["tissue"] = tissue_name
        dfs.append(tissue_long)
        print(f"  Loaded {fname}: {len(tissue_long):,} rows")

    if dfs:
        return pd.concat(dfs, ignore_index=True)

    return None


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def compute_mean_expression_per_celltype(hpa_df):
    """
    For each of the 20 signature genes, compute mean expression per
    cell type across all tissues.

    Returns a DataFrame: rows = genes, columns = cell types.
    """
    # Identify gene column
    gene_col = None
    for c in hpa_df.columns:
        if c.lower() == "gene":
            gene_col = c
            break
    if gene_col is None:
        print("  ERROR: No 'gene' column found in HPA data.")
        return None

    # Identify expression value column
    value_col = None
    for c in hpa_df.columns:
        if c.lower() in ("ntpm", "value", "expression", "mean_ntpm"):
            value_col = c
            break
    if value_col is None:
        print("  ERROR: No expression value column found.")
        return None

    # Filter to signature genes
    sig_df = hpa_df[hpa_df[gene_col].isin(ALL_SIGNATURE_GENES)].copy()
    if sig_df.empty:
        print("  WARNING: No signature genes found in HPA data.")
        return None

    # Mean expression per gene x cell type (averaged across tissues)
    pivot = sig_df.pivot_table(
        index=gene_col,
        columns="cell_type",
        values=value_col,
        aggfunc="mean",
    ).fillna(0)

    print(f"  Expression matrix: {pivot.shape[0]} genes x {pivot.shape[1]} cell types")
    return pivot


def select_top_cell_types(expression_matrix, n_top=25):
    """Select top N cell types by total signature gene expression."""
    col_sums = expression_matrix.sum(axis=0).sort_values(ascending=False)
    top_cols = col_sums.head(n_top).index.tolist()
    return expression_matrix[top_cols]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_summary_heatmap(expression_matrix, output_path):
    """
    Clustered heatmap of 20 signature genes x top cell types.

    Genes coloured by source: red = ROS, blue = altitude, purple = both.
    """
    # Log-transform for better visualisation
    mat_log = np.log1p(expression_matrix)

    # Gene source annotation colours
    gene_colors = {}
    for g in expression_matrix.index:
        in_ros = g in ROS_GENES
        in_alt = g in ALTITUDE_GENES
        if in_ros and in_alt:
            gene_colors[g] = "#9b59b6"  # purple = both
        elif in_ros:
            gene_colors[g] = "#e74c3c"  # red = ROS
        else:
            gene_colors[g] = "#3498db"  # blue = altitude

    fig_height = max(6, expression_matrix.shape[0] * 0.4 + 2)
    fig_width = max(10, expression_matrix.shape[1] * 0.55 + 4)

    try:
        g = sns.clustermap(
            mat_log,
            cmap="YlOrRd",
            figsize=(fig_width, fig_height),
            linewidths=0.5,
            linecolor="white",
            xticklabels=True,
            yticklabels=True,
            col_cluster=True if expression_matrix.shape[1] > 2 else False,
            row_cluster=True if expression_matrix.shape[0] > 2 else False,
            dendrogram_ratio=(0.1, 0.06),
            cbar_kws={"label": "log(nTPM + 1)"},
        )

        # Colour y-axis labels (genes) by signature source
        for tick_label in g.ax_heatmap.get_yticklabels():
            gene = tick_label.get_text()
            if gene in gene_colors:
                tick_label.set_color(gene_colors[gene])
                tick_label.set_fontweight("bold")

        g.fig.suptitle(
            "HCC Signature Gene Expression Across Cell Types\n"
            "Red = ROS | Blue = Altitude | Purple = Both",
            fontsize=14, fontweight="bold", y=1.04,
        )

        g.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"  Saved: {output_path}")

    except Exception as e:
        # Fallback to simple heatmap if clustermap fails
        print(f"  Clustermap failed ({e}), falling back to simple heatmap ...")

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        sns.heatmap(
            mat_log, cmap="YlOrRd", linewidths=0.5, linecolor="white",
            xticklabels=True, yticklabels=True, ax=ax,
            cbar_kws={"label": "log(nTPM + 1)"},
        )
        ax.set_title(
            "HCC Signature Gene Expression Across Cell Types\n"
            "Red = ROS | Blue = Altitude | Purple = Both",
            fontsize=13, fontweight="bold",
        )
        ax.tick_params(axis="x", rotation=45, labelsize=9)
        ax.tick_params(axis="y", labelsize=9)

        for tick_label in ax.get_yticklabels():
            gene = tick_label.get_text()
            if gene in gene_colors:
                tick_label.set_color(gene_colors[gene])
                tick_label.set_fontweight("bold")

        plt.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved (fallback): {output_path}")


# ---------------------------------------------------------------------------
# Tissue-level heatmap
# ---------------------------------------------------------------------------

def compute_tissue_expression(hpa_df):
    """
    Mean expression per gene x tissue (averaged across cell types).
    """
    gene_col = None
    value_col = None
    for c in hpa_df.columns:
        if c.lower() == "gene":
            gene_col = c
        if c.lower() in ("ntpm", "value", "expression", "mean_ntpm"):
            value_col = c
    if gene_col is None or value_col is None:
        return None

    sig_df = hpa_df[hpa_df[gene_col].isin(ALL_SIGNATURE_GENES)].copy()
    if sig_df.empty:
        return None

    pivot = sig_df.pivot_table(
        index=gene_col, columns="tissue", values=value_col, aggfunc="mean"
    ).fillna(0)
    return pivot


def plot_tissue_heatmap(tissue_matrix, output_path):
    """Heatmap of signature gene expression per tissue."""
    if tissue_matrix is None or tissue_matrix.empty:
        return

    mat_log = np.log1p(tissue_matrix)

    gene_colors = {}
    for g in tissue_matrix.index:
        in_ros = g in ROS_GENES
        in_alt = g in ALTITUDE_GENES
        if in_ros and in_alt:
            gene_colors[g] = "#9b59b6"
        elif in_ros:
            gene_colors[g] = "#e74c3c"
        else:
            gene_colors[g] = "#3498db"

    row_colors = pd.Series(
        [gene_colors.get(g, "#999999") for g in mat_log.index],
        index=mat_log.index, name="Signature",
    )

    fig_h = max(6, mat_log.shape[0] * 0.4 + 2)
    fig_w = max(8, mat_log.shape[1] * 0.7 + 3)

    try:
        g = sns.clustermap(
            mat_log, cmap="YlOrRd", figsize=(fig_w, fig_h),
            linewidths=0.5, linecolor="white",
            xticklabels=True, yticklabels=True,
            row_colors=row_colors,
            row_cluster=mat_log.shape[0] > 2,
            col_cluster=mat_log.shape[1] > 2,
            dendrogram_ratio=(0.1, 0.06),
            cbar_kws={"label": "log(nTPM + 1)"},
        )
        g.fig.suptitle(
            "Signature Gene Expression Across Tissues\n"
            "Red = ROS | Blue = Altitude | Purple = Both",
            fontsize=13, fontweight="bold", y=1.04,
        )
        g.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"  Saved: {output_path}")
    except Exception as e:
        print(f"  ERROR: {e}")


# ---------------------------------------------------------------------------
# ROS vs Altitude co-activation
# ---------------------------------------------------------------------------

def analyze_coactivation(hpa_df):
    """
    Correlate ROS and altitude mean expression per cell type.
    """
    gene_col = None
    value_col = None
    for c in hpa_df.columns:
        if c.lower() == "gene":
            gene_col = c
        if c.lower() in ("ntpm", "value", "expression", "mean_ntpm"):
            value_col = c
    if gene_col is None or value_col is None:
        return None

    sig_df = hpa_df[hpa_df[gene_col].isin(ALL_SIGNATURE_GENES)].copy()
    ros_avail = [g for g in ROS_GENES if g in sig_df[gene_col].values]
    alt_avail = [g for g in ALTITUDE_GENES if g in sig_df[gene_col].values]

    if not ros_avail or not alt_avail:
        return None

    ros_mean = (sig_df[sig_df[gene_col].isin(ros_avail)]
                .groupby("cell_type")[value_col].mean().rename("ros_mean"))
    alt_mean = (sig_df[sig_df[gene_col].isin(alt_avail)]
                .groupby("cell_type")[value_col].mean().rename("altitude_mean"))

    coact = pd.concat([ros_mean, alt_mean], axis=1).dropna()
    return coact if len(coact) >= 3 else None


def compute_liver_vs_other_tissues(hpa_df):
    """
    For shared cell types (macrophages, endothelial, fibroblasts, t-cells),
    compare liver expression vs mean-of-other-tissues for each signature gene.
    Returns a DataFrame with: cell_type, gene, liver_nTPM, other_mean_nTPM, fold_change.
    """
    gene_col = None
    value_col = None
    for c in hpa_df.columns:
        if c.lower() == "gene":
            gene_col = c
        if c.lower() in ("ntpm", "value", "expression", "mean_ntpm"):
            value_col = c
    if gene_col is None or value_col is None:
        return None

    sig_df = hpa_df[hpa_df[gene_col].isin(ALL_SIGNATURE_GENES)].copy()
    if sig_df.empty or "tissue" not in sig_df.columns:
        return None

    # Normalise tissue names for matching
    sig_df["tissue_lower"] = sig_df["tissue"].str.lower().str.strip()

    # Check if liver is present
    liver_tissues = sig_df[sig_df["tissue_lower"].str.contains("liver")]
    if liver_tissues.empty:
        print("  WARNING: No liver tissue found in HPA data")
        return None

    # Shared cell types to compare
    shared_patterns = {
        "macrophages": ["macrophage"],
        "endothelial": ["endothelial"],
        "fibroblasts": ["fibroblast"],
        "t-cells": ["t-cell", "t cell"],
    }

    results = []
    ct_col = "cell_type"
    all_cell_types = sig_df[ct_col].unique()

    for shared_name, patterns in shared_patterns.items():
        matching_cts = [
            ct for ct in all_cell_types
            if any(p in ct.lower() for p in patterns)
        ]
        if not matching_cts:
            continue

        for ct in matching_cts:
            ct_data = sig_df[sig_df[ct_col] == ct]

            for gene in ALL_SIGNATURE_GENES:
                gene_data = ct_data[ct_data[gene_col] == gene]
                if gene_data.empty:
                    continue

                liver_vals = gene_data[gene_data["tissue_lower"].str.contains("liver")][value_col]
                other_vals = gene_data[~gene_data["tissue_lower"].str.contains("liver")][value_col]

                if liver_vals.empty or other_vals.empty:
                    continue

                liver_mean = liver_vals.mean()
                other_mean = other_vals.mean()
                fc = liver_mean / (other_mean + 0.01)  # avoid div/0

                results.append({
                    "shared_type": shared_name,
                    "cell_type": ct,
                    "gene": gene,
                    "liver_nTPM": round(liver_mean, 2),
                    "other_mean_nTPM": round(other_mean, 2),
                    "fold_change": round(fc, 3),
                    "in_ros": gene in ROS_GENES,
                    "in_altitude": gene in ALTITUDE_GENES,
                })

    if results:
        return pd.DataFrame(results)
    return None


def compute_quadrant_enrichment(coact_df):
    """
    For cells in each ROS/altitude quadrant, compute enrichment by lineage
    (immune, stromal, epithelial).
    Returns a DataFrame with: quadrant, lineage, count, fraction.
    """
    if coact_df is None or coact_df.empty:
        return None

    ros_median = coact_df["ros_mean"].median()
    alt_median = coact_df["altitude_mean"].median()

    # Assign quadrants
    df = coact_df.copy()
    df["quadrant"] = "Low ROS / Low Alt"
    df.loc[(df["ros_mean"] >= ros_median) & (df["altitude_mean"] >= alt_median),
           "quadrant"] = "High ROS / High Alt"
    df.loc[(df["ros_mean"] >= ros_median) & (df["altitude_mean"] < alt_median),
           "quadrant"] = "High ROS / Low Alt"
    df.loc[(df["ros_mean"] < ros_median) & (df["altitude_mean"] >= alt_median),
           "quadrant"] = "Low ROS / High Alt"

    # Classify cell types by lineage based on name patterns
    immune_patterns = [
        "macrophage", "monocyte", "t-cell", "t cell", "b-cell", "b cell",
        "nk ", "natural killer", "dendritic", "neutrophil", "mast cell",
        "plasma", "lymphocyte", "granulocyte", "basophil", "eosinophil",
    ]
    stromal_patterns = [
        "fibroblast", "endothelial", "pericyte", "smooth muscle",
        "stellate", "mesenchymal", "adipocyte",
    ]
    epithelial_patterns = [
        "epithelial", "hepatocyte", "cholangiocyte", "pneumocyte",
        "keratinocyte", "enterocyte", "goblet", "paneth", "chief",
        "parietal", "tubular", "podocyte", "urothelial",
    ]

    def classify_lineage(cell_type):
        ct_lower = cell_type.lower()
        if any(p in ct_lower for p in immune_patterns):
            return "immune"
        if any(p in ct_lower for p in stromal_patterns):
            return "stromal"
        if any(p in ct_lower for p in epithelial_patterns):
            return "epithelial"
        return "other"

    df["lineage"] = df.index.map(classify_lineage)

    # Count per quadrant x lineage
    results = []
    for quad in df["quadrant"].unique():
        quad_data = df[df["quadrant"] == quad]
        total = len(quad_data)
        for lineage in ["immune", "stromal", "epithelial", "other"]:
            count = len(quad_data[quad_data["lineage"] == lineage])
            results.append({
                "quadrant": quad,
                "lineage": lineage,
                "count": count,
                "fraction": round(count / total, 3) if total > 0 else 0,
                "total_in_quadrant": total,
            })

    return pd.DataFrame(results)


def plot_coactivation(coact_df, output_path):
    """Scatter plot: ROS vs altitude mean expression per cell type."""
    if coact_df is None or coact_df.empty:
        return

    from scipy import stats as sp_stats

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(coact_df["ros_mean"], coact_df["altitude_mean"],
               s=60, alpha=0.7, edgecolor="white", linewidth=0.5, c="#2c3e50")

    labeled = set()
    for series in [coact_df.nlargest(5, "ros_mean"),
                   coact_df.nlargest(5, "altitude_mean")]:
        for idx in series.index:
            if idx not in labeled:
                ax.annotate(idx,
                            (coact_df.loc[idx, "ros_mean"],
                             coact_df.loc[idx, "altitude_mean"]),
                            fontsize=7, alpha=0.8,
                            xytext=(5, 5), textcoords="offset points")
                labeled.add(idx)

    r, p = sp_stats.pearsonr(coact_df["ros_mean"], coact_df["altitude_mean"])
    ax.set_title(f"ROS vs Altitude Signature Co-activation\n"
                 f"Pearson r = {r:.3f}, p = {p:.2e}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Mean ROS Signature Expression (nTPM)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean Altitude Signature Expression (nTPM)", fontsize=11, fontweight="bold")

    lims = [0, max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, "--", color="grey", linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# Combined multi-panel figure
# ---------------------------------------------------------------------------

def plot_combined_figure(expression_matrix, gene_summary_df, coact_df, hpa_df,
                         output_path):
    """
    Four-panel summary:
      A) Top cell type per signature gene (horizontal bars)
      B) ROS vs altitude co-activation scatter
      C) Gene coverage per cell type
      D) Mean signature expression per tissue
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # --- A: top cell type per gene ---
    if gene_summary_df is not None and not gene_summary_df.empty:
        ax = axes[0, 0]
        valid = gene_summary_df.dropna(subset=["max_expression"]).copy()
        valid = valid.sort_values("max_expression", ascending=True)
        sig_colors = {"ROS": "#e74c3c", "Altitude": "#3498db", "Both": "#9b59b6"}
        bar_colors = []
        for _, row in valid.iterrows():
            if row["in_ros"] and row["in_altitude"]:
                bar_colors.append(sig_colors["Both"])
            elif row["in_ros"]:
                bar_colors.append(sig_colors["ROS"])
            else:
                bar_colors.append(sig_colors["Altitude"])

        labels = [f"{r['gene']} ({r['max_celltype']})" for _, r in valid.iterrows()]
        ax.barh(range(len(valid)), valid["max_expression"], color=bar_colors)
        ax.set_yticks(range(len(valid)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Max nTPM", fontweight="bold")
        ax.set_title("A) Top Expressing Cell Type per Gene", fontweight="bold")

    # --- B: co-activation scatter ---
    if coact_df is not None and not coact_df.empty:
        ax = axes[0, 1]
        ax.scatter(coact_df["ros_mean"], coact_df["altitude_mean"],
                   s=40, alpha=0.7, edgecolor="white", linewidth=0.3, c="#2c3e50")
        for idx in list(coact_df.nlargest(3, "ros_mean").index) + \
                    list(coact_df.nlargest(3, "altitude_mean").index):
            ax.annotate(idx, (coact_df.loc[idx, "ros_mean"],
                              coact_df.loc[idx, "altitude_mean"]),
                        fontsize=6, alpha=0.7)
        from scipy import stats as sp_stats
        r, _ = sp_stats.pearsonr(coact_df["ros_mean"], coact_df["altitude_mean"])
        ax.set_xlabel("ROS mean nTPM", fontsize=9, fontweight="bold")
        ax.set_ylabel("Altitude mean nTPM", fontsize=9, fontweight="bold")
        ax.set_title(f"B) ROS vs Altitude Co-activation (r={r:.2f})", fontweight="bold")

    # --- C: gene coverage per cell type ---
    if expression_matrix is not None and not expression_matrix.empty:
        ax = axes[1, 0]
        coverage = (expression_matrix > 1).sum(axis=0).sort_values(ascending=True)
        top_cov = coverage.tail(20)
        colors_c = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_cov)))
        ax.barh(range(len(top_cov)), top_cov.values, color=colors_c)
        ax.set_yticks(range(len(top_cov)))
        ax.set_yticklabels(top_cov.index, fontsize=8)
        ax.set_xlabel("Signature Genes Expressed (nTPM > 1)", fontweight="bold")
        ax.set_title(f"C) Gene Coverage (of {len(ALL_SIGNATURE_GENES)})", fontweight="bold")

    # --- D: mean expression per tissue ---
    gene_col = None
    value_col = None
    for c in hpa_df.columns:
        if c.lower() == "gene":
            gene_col = c
        if c.lower() in ("ntpm", "value", "expression", "mean_ntpm"):
            value_col = c

    if gene_col and value_col:
        ax = axes[1, 1]
        sig_data = hpa_df[hpa_df[gene_col].isin(ALL_SIGNATURE_GENES)]
        tissue_mean = sig_data.groupby("tissue")[value_col].mean().sort_values(ascending=True)
        colors_d = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(tissue_mean)))
        ax.barh(range(len(tissue_mean)), tissue_mean.values, color=colors_d)
        ax.set_yticks(range(len(tissue_mean)))
        ax.set_yticklabels(tissue_mean.index, fontsize=8)
        ax.set_xlabel("Mean Signature Gene nTPM", fontweight="bold")
        ax.set_title("D) Mean Signature Expression per Tissue", fontweight="bold")

    fig.suptitle(
        "Signature Integration: 20 HCC Genes Across Cell Types and Tissues",
        fontsize=15, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- SIGNATURE INTEGRATION")
    print("=" * 70)
    print()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    print(f"  Signature genes: {len(ALL_SIGNATURE_GENES)}")
    print(f"    ROS ({len(ROS_GENES)}): {', '.join(ROS_GENES)}")
    print(f"    Altitude ({len(ALTITUDE_GENES)}): {', '.join(ALTITUDE_GENES)}")
    print(f"    Shared: HMOX1")
    print()

    # Load HPA data
    print("--- Loading HPA Data ---")
    hpa_df = load_hpa_data()

    if hpa_df is None or hpa_df.empty:
        print("ERROR: No HPA data found. Run 03_process_hpa_data.py first.")
        sys.exit(1)

    # Compute mean expression per cell type across tissues
    print("\n--- Computing Mean Expression per Cell Type ---")
    expression_matrix = compute_mean_expression_per_celltype(hpa_df)

    if expression_matrix is None or expression_matrix.empty:
        print("ERROR: Could not build expression matrix.")
        sys.exit(1)

    # Select top cell types for visualisation
    top_matrix = select_top_cell_types(expression_matrix, n_top=25)
    print(f"  Selected top {top_matrix.shape[1]} cell types for heatmap")

    # ------------------------------------------------------------------
    # Save CSV tables
    # ------------------------------------------------------------------
    print("\n--- Saving Tables ---")

    # Full expression table (all cell types)
    full_path = os.path.join(TABLES_DIR, "signature_integration.csv")
    expression_matrix.to_csv(full_path)
    print(f"  Full table: {expression_matrix.shape[0]} genes x "
          f"{expression_matrix.shape[1]} cell types -> {full_path}")

    # Top cell types table
    top_path = os.path.join(TABLES_DIR, "signature_integration_top.csv")
    top_matrix.to_csv(top_path)
    print(f"  Top table: {top_matrix.shape[0]} genes x "
          f"{top_matrix.shape[1]} cell types -> {top_path}")

    # Per-gene summary statistics
    gene_summary = []
    for gene in ALL_SIGNATURE_GENES:
        if gene not in expression_matrix.index:
            gene_summary.append({
                "gene": gene,
                "in_ros": gene in ROS_GENES,
                "in_altitude": gene in ALTITUDE_GENES,
                "mean_across_celltypes": np.nan,
                "max_celltype": "N/A",
                "max_expression": np.nan,
                "n_celltypes_expressed": 0,
            })
            continue

        row = expression_matrix.loc[gene]
        gene_summary.append({
            "gene": gene,
            "in_ros": gene in ROS_GENES,
            "in_altitude": gene in ALTITUDE_GENES,
            "mean_across_celltypes": round(row.mean(), 2),
            "max_celltype": row.idxmax(),
            "max_expression": round(row.max(), 2),
            "n_celltypes_expressed": int((row > 0).sum()),
        })

    gene_summary_df = pd.DataFrame(gene_summary)
    summary_path = os.path.join(TABLES_DIR, "signature_gene_summary.csv")
    gene_summary_df.to_csv(summary_path, index=False)
    print(f"  Gene summary: {summary_path}")

    # ------------------------------------------------------------------
    # Summary heatmap (genes x top cell types)
    # ------------------------------------------------------------------
    print("\n--- Creating Summary Heatmap ---")
    heatmap_path = os.path.join(FIGURES_DIR, "signature_integration_heatmap.png")
    plot_summary_heatmap(top_matrix, heatmap_path)

    # ------------------------------------------------------------------
    # Tissue-level heatmap (genes x tissues)
    # ------------------------------------------------------------------
    print("\n--- Tissue-Level Heatmap ---")
    tissue_matrix = compute_tissue_expression(hpa_df)
    if tissue_matrix is not None:
        plot_tissue_heatmap(
            tissue_matrix,
            os.path.join(FIGURES_DIR, "signature_gene_tissue_heatmap.png"),
        )
        tissue_path = os.path.join(TABLES_DIR, "signature_gene_tissue_matrix.csv")
        tissue_matrix.to_csv(tissue_path)
        print(f"  Table: {tissue_path}")

    # ------------------------------------------------------------------
    # ROS vs Altitude co-activation
    # ------------------------------------------------------------------
    print("\n--- ROS vs Altitude Co-activation ---")
    coact_df = analyze_coactivation(hpa_df)
    if coact_df is not None:
        plot_coactivation(
            coact_df,
            os.path.join(FIGURES_DIR, "ros_altitude_coactivation.png"),
        )
        coact_path = os.path.join(TABLES_DIR, "ros_altitude_coactivation.csv")
        coact_df.to_csv(coact_path)
        print(f"  Table: {coact_path}")
    else:
        print("  Not enough data for co-activation analysis.")

    # ------------------------------------------------------------------
    # Liver vs Other Tissues
    # ------------------------------------------------------------------
    print("\n--- Liver vs Other Tissues ---")
    liver_vs_df = compute_liver_vs_other_tissues(hpa_df)
    if liver_vs_df is not None:
        liver_vs_path = os.path.join(TABLES_DIR, "liver_vs_other_tissues.csv")
        liver_vs_df.to_csv(liver_vs_path, index=False)
        print(f"  Table: {liver_vs_path} ({len(liver_vs_df)} rows)")

        # Print summary
        high_fc = liver_vs_df[liver_vs_df["fold_change"] > 1.5]
        if not high_fc.empty:
            print(f"  Genes with liver FC > 1.5: {high_fc['gene'].nunique()}")
            for _, row in high_fc.nlargest(5, "fold_change").iterrows():
                print(f"    {row['gene']} in {row['cell_type']}: "
                      f"FC={row['fold_change']:.2f}")
    else:
        print("  Not enough data for liver comparison.")

    # ------------------------------------------------------------------
    # Quadrant Enrichment
    # ------------------------------------------------------------------
    print("\n--- Quadrant Enrichment ---")
    quadrant_df = compute_quadrant_enrichment(coact_df)
    if quadrant_df is not None:
        quad_path = os.path.join(TABLES_DIR, "quadrant_enrichment.csv")
        quadrant_df.to_csv(quad_path, index=False)
        print(f"  Table: {quad_path}")
        # Print summary
        for quad in quadrant_df["quadrant"].unique():
            q_data = quadrant_df[quadrant_df["quadrant"] == quad]
            top_lineage = q_data.nlargest(1, "fraction")
            if not top_lineage.empty:
                row = top_lineage.iloc[0]
                print(f"    {quad}: dominant lineage = {row['lineage']} "
                      f"({row['fraction']:.0%}, n={row['total_in_quadrant']})")
    else:
        print("  Not enough data for quadrant enrichment.")

    # ------------------------------------------------------------------
    # Combined multi-panel figure
    # ------------------------------------------------------------------
    print("\n--- Combined Summary Figure ---")
    plot_combined_figure(
        expression_matrix, gene_summary_df, coact_df, hpa_df,
        os.path.join(FIGURES_DIR, "signature_integration_summary.png"),
    )

    # ------------------------------------------------------------------
    # Print gene summary to console
    # ------------------------------------------------------------------
    print("\n--- Per-Gene Summary ---")
    print(gene_summary_df.to_string(index=False))

    print()
    print("=" * 70)
    print("SIGNATURE INTEGRATION COMPLETE")
    print(f"  Figures: {FIGURES_DIR}")
    print(f"  Tables:  {TABLES_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
