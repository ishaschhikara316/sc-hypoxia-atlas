#!/usr/bin/env python3
"""
07_hypoxia_specialists.py
Identify cell types consistently in the top quartile of hypoxia scores
across multiple tissues.

A "hypoxia specialist" is a cell type ranked in the top 25% of hypoxia
scores within a tissue, across >= 3 tissues.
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

SCORES_DIR = os.path.join(BASE, "results", "scores")
FIGURES_DIR = os.path.join(BASE, "results", "figures")
TABLES_DIR = os.path.join(BASE, "results", "tables")

MIN_TISSUES = 3  # Must be in top quartile across at least this many tissues
TOP_QUARTILE = 0.75  # Percentile threshold


def load_scores():
    """Load HPA and/or CellxGene scores."""
    dfs = []

    # HPA
    hpa_path = os.path.join(SCORES_DIR, "hpa_scores.csv")
    if os.path.exists(hpa_path):
        hpa = pd.read_csv(hpa_path)
        # Standardize columns
        if "mean_nTPM" in hpa.columns:
            hpa = hpa.rename(columns={"mean_nTPM": "score"})
        dfs.append(("HPA", hpa))

    # CellxGene
    cxg_path = os.path.join(SCORES_DIR, "cellxgene_scores.csv")
    if os.path.exists(cxg_path):
        cxg = pd.read_csv(cxg_path)
        # Aggregate per cell_type per tissue for hallmark_hypoxia
        score_col = "score_hallmark_hypoxia"
        if score_col in cxg.columns:
            agg = cxg.groupby(["tissue", "cell_type"])[score_col].mean().reset_index()
            agg.rename(columns={score_col: "score"}, inplace=True)
            agg["gene_set"] = "hallmark_hypoxia"
            dfs.append(("CellxGene", agg))

    return dfs


def find_specialists(df, gene_set_name="hallmark_hypoxia", source_name=""):
    """
    Identify cell types in the top quartile across multiple tissues.

    Parameters
    ----------
    df : DataFrame
        Must have columns: tissue, cell_type, score, gene_set
    gene_set_name : str
        Which gene set to analyze
    source_name : str
        Data source label

    Returns
    -------
    DataFrame with specialist cell types and their statistics
    """
    gs_df = df[df["gene_set"] == gene_set_name].copy()
    if gs_df.empty:
        print(f"  [{source_name}] No data for {gene_set_name}")
        return None

    tissues = gs_df["tissue"].unique()
    print(f"  [{source_name}] Analyzing {len(tissues)} tissues for {gene_set_name}")

    # Rank cell types within each tissue
    top_quartile_counts = {}
    tissue_scores = {}

    for tissue in tissues:
        tissue_df = gs_df[gs_df["tissue"] == tissue].copy()
        if tissue_df.empty:
            continue

        threshold = tissue_df["score"].quantile(TOP_QUARTILE)
        top_cells = tissue_df[tissue_df["score"] >= threshold]["cell_type"].unique()

        for ct in top_cells:
            if ct not in top_quartile_counts:
                top_quartile_counts[ct] = []
            top_quartile_counts[ct].append(tissue)

        # Store scores for later
        for _, row in tissue_df.iterrows():
            key = row["cell_type"]
            if key not in tissue_scores:
                tissue_scores[key] = {}
            tissue_scores[key][tissue] = row["score"]

    # Find specialists: top quartile in >= MIN_TISSUES tissues
    specialists = []
    for ct, tissues_list in top_quartile_counts.items():
        if len(tissues_list) >= MIN_TISSUES:
            scores = tissue_scores.get(ct, {})
            all_scores = list(scores.values())
            specialists.append({
                "cell_type": ct,
                "n_tissues_top_quartile": len(tissues_list),
                "tissues_top_quartile": "; ".join(sorted(tissues_list)),
                "mean_score": np.mean(all_scores) if all_scores else 0,
                "median_score": np.median(all_scores) if all_scores else 0,
                "max_score": np.max(all_scores) if all_scores else 0,
                "n_tissues_present": len(scores),
                "source": source_name,
                "gene_set": gene_set_name,
            })

    if not specialists:
        print(f"  [{source_name}] No specialists found for {gene_set_name}")
        return None

    result = pd.DataFrame(specialists)
    result = result.sort_values("n_tissues_top_quartile", ascending=False)
    return result


def plot_specialists(specialists_df, output_path, title="Hypoxia Specialist Cell Types"):
    """Create a horizontal bar chart of specialist cell types."""
    if specialists_df is None or specialists_df.empty:
        return

    # Top 20 specialists
    top = specialists_df.head(20).copy()
    top = top.sort_values("n_tissues_top_quartile", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(6, len(top) * 0.4)),
                              gridspec_kw={"width_ratios": [1, 1]})

    # Left: number of tissues in top quartile
    ax1 = axes[0]
    colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(top)))
    ax1.barh(range(len(top)), top["n_tissues_top_quartile"], color=colors)
    ax1.set_yticks(range(len(top)))
    ax1.set_yticklabels(top["cell_type"], fontsize=9)
    ax1.set_xlabel("Number of Tissues in Top Quartile", fontweight="bold")
    ax1.set_title("Consistency Across Tissues", fontweight="bold")

    # Right: mean score
    ax2 = axes[1]
    ax2.barh(range(len(top)), top["mean_score"], color=colors)
    ax2.set_yticks(range(len(top)))
    ax2.set_yticklabels(top["cell_type"], fontsize=9)
    ax2.set_xlabel("Mean Hypoxia Score", fontweight="bold")
    ax2.set_title("Average Hypoxia Score", fontweight="bold")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure saved: {output_path}")


def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- HYPOXIA SPECIALISTS")
    print("=" * 70)
    print()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    # Load scores
    score_sources = load_scores()
    if not score_sources:
        print("ERROR: No scores found. Run 05_gene_set_scoring.py first.")
        sys.exit(1)

    all_specialists = []

    for source_name, df in score_sources:
        print(f"\n--- {source_name} ---")

        # Analyze each gene set
        gene_sets_to_analyze = ["hallmark_hypoxia", "ros_signature",
                                 "altitude_signature", "hif_targets"]

        for gs_name in gene_sets_to_analyze:
            if "gene_set" in df.columns and gs_name in df["gene_set"].values:
                result = find_specialists(df, gs_name, source_name)
                if result is not None:
                    all_specialists.append(result)
                    print(f"  [{source_name}] {gs_name}: {len(result)} specialists found")

    # Combine all results
    if all_specialists:
        combined = pd.concat(all_specialists, ignore_index=True)
        table_path = os.path.join(TABLES_DIR, "hypoxia_specialists.csv")
        combined.to_csv(table_path, index=False)
        print(f"\n  Combined specialists table: {table_path}")

        # Create figure for Hallmark Hypoxia specialists
        hallmark_spec = combined[combined["gene_set"] == "hallmark_hypoxia"]
        if not hallmark_spec.empty:
            fig_path = os.path.join(FIGURES_DIR, "hypoxia_specialists.png")
            plot_specialists(
                hallmark_spec,
                fig_path,
                "Hypoxia Specialist Cell Types\n(Top quartile in >= 3 tissues)"
            )

        # Create figure for ROS signature specialists
        ros_spec = combined[combined["gene_set"] == "ros_signature"]
        if not ros_spec.empty:
            fig_path = os.path.join(FIGURES_DIR, "ros_specialists.png")
            plot_specialists(ros_spec, fig_path, "ROS Signature Specialist Cell Types")

        # Create figure for altitude signature specialists
        alt_spec = combined[combined["gene_set"] == "altitude_signature"]
        if not alt_spec.empty:
            fig_path = os.path.join(FIGURES_DIR, "altitude_specialists.png")
            plot_specialists(alt_spec, fig_path, "Altitude Signature Specialist Cell Types")
    else:
        print("\nNo specialists identified across any gene set.")

    print()
    print("=" * 70)
    print("HYPOXIA SPECIALISTS ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
