#!/usr/bin/env python3
"""
12_regulatory_analysis.py
Infer transcription factor and pathway activities using decoupler.

Uses DoRothEA (TF activity via run_ulm) and PROGENy (pathway activity via
run_mlm) on each tissue's scored h5ad. Aggregates per cell type, focuses
on hypoxia-relevant TFs (HIF1A, EPAS1, etc.), and correlates TF activity
with gene set scores.

Saves to results/tables/ and results/figures/.
"""

import os
import sys
import gc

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
from scipy import stats as sp_stats

try:
    import decoupler as dc
except ImportError:
    print("ERROR: decoupler not installed. Install with: pip install decoupler")
    sys.exit(1)

try:
    import scanpy as sc
except ImportError:
    print("ERROR: scanpy not installed. Install with: pip install scanpy")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROCESSED_DIR = os.path.join(BASE, "data", "cellxgene", "processed")
SCORES_DIR = os.path.join(BASE, "results", "scores")
FIGURES_DIR = os.path.join(BASE, "results", "figures")
TABLES_DIR = os.path.join(BASE, "results", "tables")

HYPOXIA_TFS = ["HIF1A", "EPAS1", "NFE2L2", "ARNT", "HIF1AN", "BACH1", "MAFG"]

TARGET_TISSUES = [
    "liver", "kidney", "lung", "heart", "brain", "pancreas",
    "colon", "stomach", "skin", "blood", "bone_marrow",
    "breast", "prostate", "bladder",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_processed_data(tissue):
    """Load one tissue's scored h5ad file."""
    path = os.path.join(PROCESSED_DIR, f"{tissue}_scored.h5ad")
    if not os.path.exists(path):
        # Try _processed.h5ad as fallback
        path = os.path.join(PROCESSED_DIR, f"{tissue}_processed.h5ad")
    if not os.path.exists(path):
        return None
    adata = sc.read_h5ad(path)
    return adata


def load_gene_set_scores():
    """Load CellxGene gene set scores for correlation analysis."""
    path = os.path.join(SCORES_DIR, "cellxgene_scores.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


# ---------------------------------------------------------------------------
# Regulatory model fetching
# ---------------------------------------------------------------------------

def get_dorothea_regulons():
    """Fetch DoRothEA A-C confidence regulons."""
    try:
        # decoupler v2 API
        net = dc.op.dorothea(organism='human', levels=['A', 'B', 'C'])
        print(f"  DoRothEA regulons: {len(net)} interactions, "
              f"{net['source'].nunique()} TFs")
        return net
    except AttributeError:
        pass
    # Fallback: decoupler v1 API
    try:
        net = dc.get_dorothea(organism='human', levels=['A', 'B', 'C'])
        print(f"  DoRothEA regulons: {len(net)} interactions, "
              f"{net['source'].nunique()} TFs")
        return net
    except Exception as e:
        print(f"  WARNING: Could not fetch DoRothEA regulons: {e}")
        return None


def get_progeny_pathways():
    """Fetch PROGENy pathway models."""
    try:
        # decoupler v2 API
        net = dc.op.progeny(organism='human', top=500)
        print(f"  PROGENy pathways: {len(net)} interactions, "
              f"{net['source'].nunique()} pathways")
        return net
    except AttributeError:
        pass
    # Fallback: decoupler v1 API
    try:
        net = dc.get_progeny(organism='human', top=500)
        print(f"  PROGENy pathways: {len(net)} interactions, "
              f"{net['source'].nunique()} pathways")
        return net
    except Exception as e:
        print(f"  WARNING: Could not fetch PROGENy pathways: {e}")
        return None


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _run_method(method_name, adata, net):
    """Run a decoupler method, supporting both v1 and v2 APIs."""
    # Try v2 API first (dc.mt.ulm / dc.mt.mlm)
    try:
        method_fn = getattr(dc.mt, method_name)
        method_fn(adata, net, verbose=False)
        # v2 stores as score_{method} in obsm
        score_key = f'score_{method_name}'
        if score_key in adata.obsm:
            return adata.obsm[score_key].copy()
        # Also check legacy key
        est_key = f'{method_name}_estimate'
        if est_key in adata.obsm:
            return adata.obsm[est_key].copy()
        return None
    except (AttributeError, TypeError):
        pass

    # Fallback: v1 API (dc.run_ulm / dc.run_mlm)
    try:
        run_fn = getattr(dc, f'run_{method_name}', None)
        if run_fn is None:
            return None
        run_fn(
            mat=adata,
            net=net,
            source='source',
            target='target',
            weight='weight',
            verbose=False,
            use_raw=False,
        )
        key = f'{method_name}_estimate'
        if key in adata.obsm:
            return adata.obsm[key].copy()
    except Exception:
        pass
    return None


def infer_tf_activities(adata, regulons):
    """
    Run ULM (univariate linear model) for TF activity inference.
    Returns DataFrame: cell_type x TF activity scores.
    """
    if regulons is None or adata is None:
        return None

    try:
        tf_acts = _run_method('ulm', adata, regulons)
    except Exception as e:
        print(f"    WARNING: run_ulm failed: {e}")
        return None

    if tf_acts is None:
        print("    WARNING: ulm_estimate not found")
        return None

    # Ensure it's a DataFrame
    if not isinstance(tf_acts, pd.DataFrame):
        tf_acts = pd.DataFrame(tf_acts, index=adata.obs_names)

    # Aggregate per cell type
    if 'cell_type' not in adata.obs.columns:
        return tf_acts

    tf_acts['cell_type'] = adata.obs['cell_type'].values
    mean_acts = tf_acts.groupby('cell_type').mean()

    return mean_acts


def infer_pathway_activities(adata, pathways):
    """
    Run MLM (multivariate linear model) for pathway activity inference.
    Returns DataFrame: cell_type x pathway activity scores.
    """
    if pathways is None or adata is None:
        return None

    try:
        pw_acts = _run_method('mlm', adata, pathways)
    except Exception as e:
        print(f"    WARNING: run_mlm failed: {e}")
        return None

    if pw_acts is None:
        print("    WARNING: mlm_estimate not found")
        return None

    if not isinstance(pw_acts, pd.DataFrame):
        pw_acts = pd.DataFrame(pw_acts, index=adata.obs_names)

    if 'cell_type' not in adata.obs.columns:
        return pw_acts

    pw_acts['cell_type'] = adata.obs['cell_type'].values
    mean_acts = pw_acts.groupby('cell_type').mean()

    return mean_acts


# ---------------------------------------------------------------------------
# Hypoxia-focused analysis
# ---------------------------------------------------------------------------

def focus_hypoxia_tfs(tf_df):
    """Filter TF activity DataFrame to hypoxia-relevant TFs."""
    if tf_df is None:
        return None
    available = [tf for tf in HYPOXIA_TFS if tf in tf_df.columns]
    if not available:
        print(f"  WARNING: None of {HYPOXIA_TFS} found in TF activities")
        return None
    return tf_df[available]


def correlate_tf_genesets(tf_df, gs_scores_df):
    """
    Spearman correlation between TF activity and gene set scores.
    Both DataFrames indexed by cell_type.
    """
    if tf_df is None or gs_scores_df is None:
        return None

    # Find common cell types
    common = tf_df.index.intersection(gs_scores_df.index)
    if len(common) < 5:
        return None

    tf_sub = tf_df.loc[common]
    gs_sub = gs_scores_df.loc[common]

    results = []
    for tf in tf_sub.columns:
        for gs in gs_sub.columns:
            rho, pval = sp_stats.spearmanr(tf_sub[tf], gs_sub[gs])
            results.append({
                "tf": tf,
                "gene_set": gs,
                "spearman_rho": round(rho, 4),
                "p_value": pval,
                "n_cell_types": len(common),
            })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_tf_heatmap(tf_df, output_path):
    """Heatmap of TF activities per cell type."""
    if tf_df is None or tf_df.empty:
        return

    # Select top 30 cell types by total absolute TF activity
    abs_sums = tf_df.abs().sum(axis=1).sort_values(ascending=False)
    top_ct = abs_sums.head(30).index
    plot_df = tf_df.loc[top_ct]

    fig_h = max(8, len(top_ct) * 0.35 + 2)
    fig_w = max(8, len(plot_df.columns) * 0.7 + 3)

    try:
        g = sns.clustermap(
            plot_df, cmap="RdBu_r", center=0,
            figsize=(fig_w, fig_h),
            linewidths=0.5, linecolor="white",
            xticklabels=True, yticklabels=True,
            row_cluster=plot_df.shape[0] > 2,
            col_cluster=plot_df.shape[1] > 2,
            dendrogram_ratio=(0.1, 0.06),
            cbar_kws={"label": "TF Activity (ULM)"},
        )
        g.fig.suptitle(
            "Transcription Factor Activities Across Cell Types\n"
            "(DoRothEA A-C regulons, ULM inference)",
            fontsize=13, fontweight="bold", y=1.04,
        )
        g.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"  Saved: {output_path}")
    except Exception as e:
        print(f"  ERROR plotting TF heatmap: {e}")


def plot_tf_correlation(corr_df, output_path):
    """Heatmap of TF-gene set Spearman correlations."""
    if corr_df is None or corr_df.empty:
        return

    pivot = corr_df.pivot_table(
        index="tf", columns="gene_set", values="spearman_rho"
    ).fillna(0)

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.2 + 2),
                                     max(5, len(pivot) * 0.5 + 2)))
    sns.heatmap(
        pivot, cmap="RdBu_r", center=0, annot=True, fmt=".2f",
        linewidths=0.5, linecolor="white", ax=ax,
        cbar_kws={"label": "Spearman rho"},
    )
    ax.set_title("TF Activity vs Gene Set Score Correlations\n(Spearman)",
                  fontsize=13, fontweight="bold")
    ax.set_xlabel("Gene Set", fontsize=11, fontweight="bold")
    ax.set_ylabel("Transcription Factor", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=30, labelsize=9)
    ax.tick_params(axis="y", labelsize=10)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_pathway_heatmap(pw_df, output_path):
    """Heatmap of pathway activities per cell type."""
    if pw_df is None or pw_df.empty:
        return

    abs_sums = pw_df.abs().sum(axis=1).sort_values(ascending=False)
    top_ct = abs_sums.head(30).index
    plot_df = pw_df.loc[top_ct]

    fig_h = max(8, len(top_ct) * 0.35 + 2)
    fig_w = max(8, len(plot_df.columns) * 0.7 + 3)

    try:
        g = sns.clustermap(
            plot_df, cmap="RdBu_r", center=0,
            figsize=(fig_w, fig_h),
            linewidths=0.5, linecolor="white",
            xticklabels=True, yticklabels=True,
            row_cluster=plot_df.shape[0] > 2,
            col_cluster=plot_df.shape[1] > 2,
            dendrogram_ratio=(0.1, 0.06),
            cbar_kws={"label": "Pathway Activity (MLM)"},
        )
        g.fig.suptitle(
            "Pathway Activities Across Cell Types\n"
            "(PROGENy models, MLM inference)",
            fontsize=13, fontweight="bold", y=1.04,
        )
        g.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"  Saved: {output_path}")
    except Exception as e:
        print(f"  ERROR plotting pathway heatmap: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- REGULATORY ANALYSIS")
    print("=" * 70)
    print()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    # Fetch regulatory models
    print("--- Fetching Regulatory Models ---")
    regulons = get_dorothea_regulons()
    pathways = get_progeny_pathways()

    if regulons is None and pathways is None:
        print("ERROR: Could not fetch any regulatory models.")
        print("       Check internet connection and decoupler version.")
        sys.exit(1)

    # Process each tissue
    all_tf_dfs = []
    all_pw_dfs = []
    gs_scores_all = []

    print("\n--- Processing Tissues ---")
    for tissue in TARGET_TISSUES:
        print(f"\n  [{tissue}]")
        adata = load_processed_data(tissue)
        if adata is None:
            print(f"    Skipping (no processed data)")
            continue

        print(f"    Loaded: {adata.n_obs:,} cells x {adata.n_vars:,} genes")

        # TF inference
        if regulons is not None:
            print(f"    Running TF inference (ULM)...")
            tf_acts = infer_tf_activities(adata, regulons)
            if tf_acts is not None:
                tf_acts_copy = tf_acts.copy()
                tf_acts_copy["tissue"] = tissue
                all_tf_dfs.append(tf_acts_copy)
                print(f"    TF activities: {tf_acts.shape[0]} cell types x "
                      f"{tf_acts.shape[1]} TFs")

        # Pathway inference
        if pathways is not None:
            print(f"    Running pathway inference (MLM)...")
            pw_acts = infer_pathway_activities(adata, pathways)
            if pw_acts is not None:
                pw_acts_copy = pw_acts.copy()
                pw_acts_copy["tissue"] = tissue
                all_pw_dfs.append(pw_acts_copy)
                print(f"    Pathway activities: {pw_acts.shape[0]} cell types x "
                      f"{pw_acts.shape[1]} pathways")

        # Collect gene set scores from adata.obs if available
        score_cols = [c for c in adata.obs.columns if c.startswith("score_")]
        if score_cols and "cell_type" in adata.obs.columns:
            gs_mean = adata.obs.groupby("cell_type")[score_cols].mean()
            gs_mean_copy = gs_mean.copy()
            gs_mean_copy["tissue"] = tissue
            gs_scores_all.append(gs_mean_copy)

        # Free memory
        del adata
        gc.collect()

    # ------------------------------------------------------------------
    # Aggregate results
    # ------------------------------------------------------------------
    print("\n--- Aggregating Results ---")

    # TF activities
    tf_combined = None
    if all_tf_dfs:
        tf_combined = pd.concat(all_tf_dfs, axis=0)
        # Drop tissue column for mean across tissues
        tissue_col = tf_combined.pop("tissue")
        # Mean per cell type across tissues
        tf_mean = tf_combined.groupby(tf_combined.index).mean()
        print(f"  Combined TF activities: {tf_mean.shape[0]} cell types x "
              f"{tf_mean.shape[1]} TFs")

        # Save full (per-tissue) and mean
        tf_full = tf_combined.copy()
        tf_full["tissue"] = tissue_col.values
        tf_full.index.name = "cell_type"
        tf_full.to_csv(os.path.join(TABLES_DIR, "tf_activities_per_tissue.csv"))

        tf_mean.index.name = "cell_type"
        tf_mean.to_csv(os.path.join(TABLES_DIR, "tf_activities_per_celltype.csv"))
        print(f"  Saved: tf_activities_per_celltype.csv")
    else:
        tf_mean = None

    # Pathway activities
    pw_combined = None
    if all_pw_dfs:
        pw_combined = pd.concat(all_pw_dfs, axis=0)
        tissue_col = pw_combined.pop("tissue")
        pw_mean = pw_combined.groupby(pw_combined.index).mean()
        print(f"  Combined pathway activities: {pw_mean.shape[0]} cell types x "
              f"{pw_mean.shape[1]} pathways")

        pw_full = pw_combined.copy()
        pw_full["tissue"] = tissue_col.values
        pw_full.index.name = "cell_type"
        pw_full.to_csv(os.path.join(TABLES_DIR, "pathway_activities_per_tissue.csv"))

        pw_mean.index.name = "cell_type"
        pw_mean.to_csv(os.path.join(TABLES_DIR, "pathway_activities_per_celltype.csv"))
        print(f"  Saved: pathway_activities_per_celltype.csv")
    else:
        pw_mean = None

    # ------------------------------------------------------------------
    # Hypoxia TF focus
    # ------------------------------------------------------------------
    print("\n--- Hypoxia TF Focus ---")
    hypoxia_tf_df = focus_hypoxia_tfs(tf_mean)
    if hypoxia_tf_df is not None:
        print(f"  Hypoxia TFs found: {list(hypoxia_tf_df.columns)}")
        print(f"  Top 5 cell types by HIF1A activity:")
        if "HIF1A" in hypoxia_tf_df.columns:
            top5 = hypoxia_tf_df["HIF1A"].nlargest(5)
            for ct, val in top5.items():
                print(f"    {ct}: {val:.3f}")

    # ------------------------------------------------------------------
    # TF-gene set correlations
    # ------------------------------------------------------------------
    print("\n--- TF-Gene Set Correlations ---")
    corr_df = None

    # Use collected gene set scores
    if gs_scores_all and hypoxia_tf_df is not None:
        gs_combined = pd.concat(gs_scores_all, axis=0)
        gs_combined.pop("tissue")
        gs_mean = gs_combined.groupby(gs_combined.index).mean()
        # Clean column names
        gs_mean.columns = [c.replace("score_", "") for c in gs_mean.columns]

        corr_df = correlate_tf_genesets(hypoxia_tf_df, gs_mean)
        if corr_df is not None:
            corr_path = os.path.join(TABLES_DIR, "tf_geneset_correlations.csv")
            corr_df.to_csv(corr_path, index=False)
            print(f"  Saved: {corr_path}")
            print(f"  {len(corr_df)} TF-gene set pairs")

            # Print notable correlations
            notable = corr_df[corr_df["p_value"] < 0.05].sort_values(
                "spearman_rho", ascending=False
            )
            if not notable.empty:
                print(f"\n  Notable correlations (p < 0.05):")
                for _, row in notable.head(10).iterrows():
                    print(f"    {row['tf']} vs {row['gene_set']}: "
                          f"rho={row['spearman_rho']:.3f}, p={row['p_value']:.2e}")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    print("\n--- Creating Figures ---")

    if hypoxia_tf_df is not None:
        plot_tf_heatmap(
            hypoxia_tf_df,
            os.path.join(FIGURES_DIR, "tf_activity_heatmap.png"),
        )

    if corr_df is not None:
        plot_tf_correlation(
            corr_df,
            os.path.join(FIGURES_DIR, "tf_geneset_correlation.png"),
        )

    if pw_mean is not None:
        plot_pathway_heatmap(
            pw_mean,
            os.path.join(FIGURES_DIR, "pathway_activity_heatmap.png"),
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("REGULATORY ANALYSIS COMPLETE")
    print(f"  TF activities: {tf_mean.shape if tf_mean is not None else 'N/A'}")
    print(f"  Pathway activities: {pw_mean.shape if pw_mean is not None else 'N/A'}")
    print(f"  TF-gene set correlations: {len(corr_df) if corr_df is not None else 'N/A'}")
    print(f"  Figures: {FIGURES_DIR}")
    print(f"  Tables:  {TABLES_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
