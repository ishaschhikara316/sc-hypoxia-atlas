#!/usr/bin/env python3
"""
09_statistical_tests.py
Statistical testing of hypoxia score differences across cell types.

Tests:
  - Kruskal-Wallis across cell types per tissue (scipy.stats.kruskal)
  - Manual Dunn's post-hoc with Bonferroni correction (no scikit-posthocs)
  - Cliff's delta effect size (manual implementation)

All results saved to results/tables/.
"""

import os
import sys
import json
from itertools import combinations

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
from scipy import stats


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCORES_DIR = os.path.join(BASE, "results", "scores")
FIGURES_DIR = os.path.join(BASE, "results", "figures")
TABLES_DIR = os.path.join(BASE, "results", "tables")
GENE_SETS_DIR = os.path.join(BASE, "data", "gene_sets")

ROS_GENES = [
    "TXNRD1", "MAFG", "G6PD", "SQSTM1", "SLC7A11",
    "GSR", "NCF2", "MSRA", "HMOX1", "GLRX2", "BACH1",
]
ALTITUDE_GENES = [
    "LDHA", "GRB2", "HK2", "SENP1", "CDC42",
    "GC", "EPO", "AEBP2", "HMOX1",
]

GENE_SETS_TO_TEST = [
    "hallmark_hypoxia",
    "ros_signature",
    "altitude_signature",
    "hif_targets",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_cross_tissue_scores():
    """
    Load cross-tissue score files from results/scores/.

    Returns a dict with keys 'hpa' and 'cellxgene' holding DataFrames
    (or None if unavailable).
    """
    data = {"hpa": None, "cellxgene": None}

    hpa_path = os.path.join(SCORES_DIR, "hpa_scores.csv")
    if os.path.exists(hpa_path):
        df = pd.read_csv(hpa_path)
        if "mean_nTPM" in df.columns:
            df = df.rename(columns={"mean_nTPM": "score"})
        data["hpa"] = df
        print(f"  Loaded HPA scores: {len(df):,} rows")

    cxg_path = os.path.join(SCORES_DIR, "cellxgene_scores.csv")
    if os.path.exists(cxg_path):
        df = pd.read_csv(cxg_path)
        data["cellxgene"] = df
        print(f"  Loaded CellxGene scores: {len(df):,} rows")

    # Also load any additional tissue score CSVs
    if os.path.isdir(SCORES_DIR):
        for fname in sorted(os.listdir(SCORES_DIR)):
            if fname in ("hpa_scores.csv", "cellxgene_scores.csv"):
                continue
            if not fname.endswith(".csv"):
                continue
            path = os.path.join(SCORES_DIR, fname)
            df = pd.read_csv(path)
            key = fname.replace("_scores.csv", "").replace(".csv", "")
            data[key] = df
            print(f"  Loaded {fname}: {len(df):,} rows")

    return data


# ---------------------------------------------------------------------------
# Cliff's delta (manual implementation)
# ---------------------------------------------------------------------------

def cliffs_delta(x, y):
    """
    Compute Cliff's delta effect size between two groups.

    delta = (n_more - n_less) / (n1 * n2)
    where n_more = count of pairs (x_i, y_j) where x_i > y_j
          n_less = count of pairs (x_i, y_j) where x_i < y_j

    Returns (delta, interpretation) tuple.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]

    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan, "undefined"

    # Vectorised dominance counting
    n_more = 0
    n_less = 0
    for xi in x:
        n_more += np.sum(xi > y)
        n_less += np.sum(xi < y)

    delta = (n_more - n_less) / (n1 * n2)

    # Interpretation thresholds (Romano et al. 2006)
    abs_d = abs(delta)
    if abs_d < 0.147:
        interp = "negligible"
    elif abs_d < 0.33:
        interp = "small"
    elif abs_d < 0.474:
        interp = "medium"
    else:
        interp = "large"

    return round(delta, 4), interp


# ---------------------------------------------------------------------------
# Kruskal-Wallis test
# ---------------------------------------------------------------------------

def kruskal_wallis_per_tissue(df, tissue_col, celltype_col, value_col):
    """
    Run Kruskal-Wallis H-test across cell types for each tissue.

    Returns a DataFrame with one row per tissue.
    """
    results = []

    for tissue in sorted(df[tissue_col].unique()):
        tissue_df = df[df[tissue_col] == tissue]
        cell_types = tissue_df[celltype_col].unique()

        if len(cell_types) < 2:
            continue

        groups = []
        labels = []
        for ct in cell_types:
            vals = tissue_df.loc[tissue_df[celltype_col] == ct, value_col].dropna().values
            if len(vals) > 0:
                groups.append(vals)
                labels.append(ct)

        if len(groups) < 2:
            continue

        try:
            h_stat, p_val = stats.kruskal(*groups)
        except ValueError:
            continue

        n_total = sum(len(g) for g in groups)
        k = len(groups)
        # Eta-squared approximation from H
        eta_sq = (h_stat - k + 1) / (n_total - k) if n_total > k else np.nan

        results.append({
            "tissue": tissue,
            "n_cell_types": k,
            "n_observations": n_total,
            "H_statistic": round(h_stat, 4),
            "p_value": p_val,
            "eta_squared": round(eta_sq, 4) if not np.isnan(eta_sq) else np.nan,
        })

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        n_tests = len(results_df)
        results_df["p_bonferroni"] = np.minimum(
            results_df["p_value"] * n_tests, 1.0
        )
        results_df["significant_005"] = results_df["p_value"] < 0.05
        results_df["significant_bonferroni"] = results_df["p_bonferroni"] < 0.05

    return results_df


# ---------------------------------------------------------------------------
# Dunn's post-hoc test (manual implementation, no scikit-posthocs)
# ---------------------------------------------------------------------------

def dunns_posthoc(df, group_col, value_col):
    """
    Manual Dunn's test with Bonferroni correction.

    Uses z-test on mean ranks for all pairwise group comparisons.
    Implements tie correction in the variance estimate.

    Returns a DataFrame of pairwise comparison results.
    """
    data = df[[group_col, value_col]].dropna().copy()
    if data.empty:
        return pd.DataFrame()

    groups = sorted(data[group_col].unique())
    if len(groups) < 2:
        return pd.DataFrame()

    # Compute overall ranks
    data["_rank"] = stats.rankdata(data[value_col])
    n_total = len(data)

    # Group statistics
    group_info = {}
    for g in groups:
        g_data = data[data[group_col] == g]
        group_info[g] = {
            "n": len(g_data),
            "mean_rank": g_data["_rank"].mean(),
        }

    # Tie correction factor
    _, tie_counts = np.unique(data["_rank"], return_counts=True)
    C = 1.0 - np.sum(tie_counts ** 3 - tie_counts) / (n_total ** 3 - n_total)
    if C <= 0:
        C = 1.0

    # Pairwise z-tests
    pairs = list(combinations(groups, 2))
    results = []

    for g1, g2 in pairs:
        n1 = group_info[g1]["n"]
        n2 = group_info[g2]["n"]
        diff = abs(group_info[g1]["mean_rank"] - group_info[g2]["mean_rank"])

        # Standard error with tie correction
        se = np.sqrt(
            (C * n_total * (n_total + 1) / 12.0) * (1.0 / n1 + 1.0 / n2)
        )

        if se == 0:
            z_stat = 0.0
            p_val = 1.0
        else:
            z_stat = diff / se
            p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))

        results.append({
            "group_1": g1,
            "group_2": g2,
            "n_1": n1,
            "n_2": n2,
            "mean_rank_1": round(group_info[g1]["mean_rank"], 2),
            "mean_rank_2": round(group_info[g2]["mean_rank"], 2),
            "z_statistic": round(z_stat, 4),
            "p_value": p_val,
        })

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        n_comparisons = len(results_df)
        results_df["p_bonferroni"] = np.minimum(
            results_df["p_value"] * n_comparisons, 1.0
        )
        results_df["significant"] = results_df["p_bonferroni"] < 0.05

    return results_df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_tests_hpa(hpa_df):
    """Run statistical tests on HPA score data."""
    all_kw = []
    all_dunn = []
    all_cliff = []

    for gs_name in GENE_SETS_TO_TEST:
        gs_df = hpa_df[hpa_df["gene_set"] == gs_name].copy() \
            if "gene_set" in hpa_df.columns else pd.DataFrame()

        if gs_df.empty:
            continue

        value_col = "score" if "score" in gs_df.columns else "mean_nTPM"
        if value_col not in gs_df.columns:
            continue

        print(f"\n  Gene set: {gs_name}")

        # Kruskal-Wallis
        kw = kruskal_wallis_per_tissue(gs_df, "tissue", "cell_type", value_col)
        if not kw.empty:
            kw.insert(0, "gene_set", gs_name)
            kw.insert(0, "source", "HPA")
            all_kw.append(kw)
            n_sig = kw["significant_005"].sum()
            print(f"    KW: {len(kw)} tissues tested, {n_sig} significant (p<0.05)")

        # Dunn's post-hoc per tissue (only where KW significant)
        sig_tissues = kw[kw["significant_005"]]["tissue"].tolist() if not kw.empty else []
        for tissue in sig_tissues:
            tissue_data = gs_df[gs_df["tissue"] == tissue]
            if tissue_data["cell_type"].nunique() < 3:
                continue

            dunn = dunns_posthoc(tissue_data, "cell_type", value_col)
            if not dunn.empty:
                dunn.insert(0, "tissue", tissue)
                dunn.insert(0, "gene_set", gs_name)
                dunn.insert(0, "source", "HPA")
                all_dunn.append(dunn)

        # Cliff's delta for top cell type pairs per tissue
        for tissue in gs_df["tissue"].unique():
            tissue_data = gs_df[gs_df["tissue"] == tissue]
            cell_types = sorted(tissue_data["cell_type"].unique())
            pairs = list(combinations(cell_types, 2))[:50]

            for ct1, ct2 in pairs:
                x = tissue_data.loc[tissue_data["cell_type"] == ct1, value_col].dropna().values
                y = tissue_data.loc[tissue_data["cell_type"] == ct2, value_col].dropna().values
                if len(x) == 0 or len(y) == 0:
                    continue
                delta, interp = cliffs_delta(x, y)
                all_cliff.append({
                    "source": "HPA",
                    "gene_set": gs_name,
                    "tissue": tissue,
                    "group_1": ct1,
                    "group_2": ct2,
                    "n_1": len(x),
                    "n_2": len(y),
                    "cliffs_delta": delta,
                    "interpretation": interp,
                })

    return all_kw, all_dunn, all_cliff


def run_tests_cellxgene(cxg_df):
    """Run statistical tests on CellxGene per-cell score data."""
    all_kw = []
    all_dunn = []
    all_cliff = []

    score_cols = [c for c in cxg_df.columns
                  if c.startswith("score_") or c.startswith("aucell_")]

    for score_col in score_cols:
        gs_name = score_col.replace("score_", "").replace("aucell_", "")
        print(f"\n  Score column: {score_col}")

        # Kruskal-Wallis
        kw = kruskal_wallis_per_tissue(cxg_df, "tissue", "cell_type", score_col)
        if not kw.empty:
            kw.insert(0, "gene_set", gs_name)
            kw.insert(0, "source", "CellxGene")
            all_kw.append(kw)
            n_sig = kw["significant_005"].sum()
            print(f"    KW: {len(kw)} tissues, {n_sig} significant")

        # Dunn's post-hoc per tissue (significant KW only)
        sig_tissues = kw[kw["significant_005"]]["tissue"].tolist() if not kw.empty else []
        for tissue in sig_tissues:
            tissue_data = cxg_df[cxg_df["tissue"] == tissue]
            if tissue_data["cell_type"].nunique() < 3:
                continue

            # Subsample for speed (Dunn's on full data can be slow)
            if len(tissue_data) > 5000:
                tissue_data = tissue_data.groupby("cell_type").apply(
                    lambda x: x.sample(min(len(x), 500), random_state=42)
                ).reset_index(drop=True)

            dunn = dunns_posthoc(tissue_data, "cell_type", score_col)
            if not dunn.empty:
                dunn.insert(0, "tissue", tissue)
                dunn.insert(0, "gene_set", gs_name)
                dunn.insert(0, "source", "CellxGene")
                all_dunn.append(dunn)
                n_sig_d = dunn["significant"].sum()
                print(f"    Dunn's ({tissue}): {len(dunn)} pairs, {n_sig_d} significant")

        # Cliff's delta for top cell types across tissues
        if "cell_type" in cxg_df.columns:
            mean_scores = cxg_df.groupby("cell_type")[score_col].mean()
            top_types = mean_scores.nlargest(10).index.tolist()

            for ct1, ct2 in combinations(top_types, 2):
                vals1 = cxg_df.loc[cxg_df["cell_type"] == ct1, score_col].dropna().values
                vals2 = cxg_df.loc[cxg_df["cell_type"] == ct2, score_col].dropna().values
                if len(vals1) < 5 or len(vals2) < 5:
                    continue
                # Subsample for speed
                if len(vals1) > 500:
                    np.random.seed(42)
                    vals1 = np.random.choice(vals1, 500, replace=False)
                if len(vals2) > 500:
                    np.random.seed(42)
                    vals2 = np.random.choice(vals2, 500, replace=False)

                delta, interp = cliffs_delta(vals1, vals2)
                all_cliff.append({
                    "source": "CellxGene",
                    "gene_set": gs_name,
                    "tissue": "all",
                    "group_1": ct1,
                    "group_2": ct2,
                    "n_1": len(vals1),
                    "n_2": len(vals2),
                    "cliffs_delta": delta,
                    "interpretation": interp,
                })

    return all_kw, all_dunn, all_cliff


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_kw_summary(kw_df, output_path):
    """Heatmap of Kruskal-Wallis H-statistic per tissue x gene set."""
    if kw_df.empty:
        return

    pivot = kw_df.pivot_table(
        index="tissue", columns="gene_set", values="H_statistic", aggfunc="mean"
    )
    if pivot.empty or pivot.shape[0] < 2:
        return

    # Build significance annotation
    p_pivot = kw_df.pivot_table(
        index="tissue", columns="gene_set", values="p_value", aggfunc="mean"
    )
    annot = pivot.round(1).astype(str)
    for t in p_pivot.index:
        for gs in p_pivot.columns:
            try:
                p = p_pivot.loc[t, gs]
            except KeyError:
                continue
            if pd.notna(p):
                if p < 0.001:
                    annot.loc[t, gs] = annot.loc[t, gs] + "***"
                elif p < 0.01:
                    annot.loc[t, gs] = annot.loc[t, gs] + "**"
                elif p < 0.05:
                    annot.loc[t, gs] = annot.loc[t, gs] + "*"

    fig, ax = plt.subplots(figsize=(max(8, pivot.shape[1] * 2.5),
                                     max(6, pivot.shape[0] * 0.5)))
    sns.heatmap(
        pivot, annot=annot, fmt="", cmap="YlOrRd",
        linewidths=0.5, linecolor="white", ax=ax,
        cbar_kws={"label": "Kruskal-Wallis H"},
    )
    ax.set_title(
        "Kruskal-Wallis H Statistic by Tissue and Gene Set\n"
        "* p<0.05  ** p<0.01  *** p<0.001",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlabel("Gene Set", fontsize=11, fontweight="bold")
    ax.set_ylabel("Tissue", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=30, labelsize=9)
    ax.tick_params(axis="y", labelsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_effect_size_bars(cliff_df, output_path, top_n=40):
    """Horizontal bar chart of top pairwise comparisons by |Cliff's delta|."""
    if cliff_df.empty:
        return

    large = cliff_df[cliff_df["interpretation"].isin(["large", "medium"])].copy()
    if large.empty:
        large = cliff_df.copy()

    large["abs_delta"] = large["cliffs_delta"].abs()
    top = large.nlargest(min(top_n, len(large)), "abs_delta").copy()
    top["pair_label"] = (top["group_1"] + " vs " + top["group_2"]
                         + " (" + top.get("tissue", "") + ")")
    top = top.sort_values("cliffs_delta", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(6, len(top) * 0.35)))
    colors = ["#e74c3c" if d > 0 else "#3498db" for d in top["cliffs_delta"]]
    ax.barh(range(len(top)), top["cliffs_delta"], color=colors, edgecolor="none")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["pair_label"], fontsize=7)
    ax.set_xlabel("Cliff's Delta", fontsize=11, fontweight="bold")
    ax.set_title(
        "Top Pairwise Effect Sizes\n"
        "Red = Group 1 higher | Blue = Group 2 higher",
        fontsize=12, fontweight="bold",
    )
    ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
    for boundary in [0.147, 0.33, 0.474]:
        ax.axvline(boundary, color="grey", linewidth=0.3, linestyle=":")
        ax.axvline(-boundary, color="grey", linewidth=0.3, linestyle=":")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_effect_size_distribution(cliff_df, output_path):
    """Histogram + magnitude breakdown of Cliff's delta values."""
    if cliff_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    deltas = cliff_df["cliffs_delta"].dropna()
    axes[0].hist(deltas, bins=50, color="#2c3e50", edgecolor="white", alpha=0.8)
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1)
    for b in [0.147, 0.33, 0.474]:
        axes[0].axvline(b, color="grey", linestyle=":", linewidth=0.7)
        axes[0].axvline(-b, color="grey", linestyle=":", linewidth=0.7)
    axes[0].set_xlabel("Cliff's Delta", fontweight="bold")
    axes[0].set_ylabel("Count", fontweight="bold")
    axes[0].set_title("Distribution of Effect Sizes", fontweight="bold")

    order = ["negligible", "small", "medium", "large"]
    counts = cliff_df["interpretation"].value_counts()
    mag_counts = [counts.get(m, 0) for m in order]
    palette = ["#95a5a6", "#f39c12", "#e67e22", "#e74c3c"]
    axes[1].bar(order, mag_counts, color=palette, edgecolor="white")
    axes[1].set_xlabel("Effect Magnitude", fontweight="bold")
    axes[1].set_ylabel("Number of Pairs", fontweight="bold")
    axes[1].set_title("Effect Size Magnitude Distribution", fontweight="bold")
    total = sum(mag_counts)
    if total > 0:
        for i, c in enumerate(mag_counts):
            pct = 100 * c / total
            axes[1].text(i, c + total * 0.01, f"{pct:.1f}%", ha="center", fontsize=9)

    fig.suptitle("Pairwise Effect Size Summary", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- STATISTICAL TESTS")
    print("=" * 70)
    print()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    # Load data
    print("--- Loading cross-tissue scores ---")
    data = load_cross_tissue_scores()

    if not any(v is not None for v in data.values()):
        print("ERROR: No score files found in results/scores/")
        print("       Run upstream scoring scripts first.")
        sys.exit(1)

    all_kw = []
    all_dunn = []
    all_cliff = []

    # -----------------------------------------------------------------------
    # HPA tests
    # -----------------------------------------------------------------------
    if data.get("hpa") is not None:
        print("\n--- HPA Statistical Tests ---")
        kw, dunn, cliff = run_tests_hpa(data["hpa"])
        all_kw.extend(kw)
        all_dunn.extend(dunn)
        all_cliff.extend(cliff)

    # -----------------------------------------------------------------------
    # CellxGene tests
    # -----------------------------------------------------------------------
    if data.get("cellxgene") is not None:
        print("\n--- CellxGene Statistical Tests ---")
        kw, dunn, cliff = run_tests_cellxgene(data["cellxgene"])
        all_kw.extend(kw)
        all_dunn.extend(dunn)
        all_cliff.extend(cliff)

    # -----------------------------------------------------------------------
    # Save Kruskal-Wallis results
    # -----------------------------------------------------------------------
    print("\n--- Saving Results ---")

    if all_kw:
        kw_combined = pd.concat(all_kw, ignore_index=True)
        kw_path = os.path.join(TABLES_DIR, "kruskal_wallis_results.csv")
        kw_combined.to_csv(kw_path, index=False)
        print(f"  Kruskal-Wallis: {len(kw_combined)} tests -> {kw_path}")

        n_sig = kw_combined["significant_005"].sum()
        n_bonf = kw_combined["significant_bonferroni"].sum()
        print(f"    {n_sig} significant at p < 0.05")
        print(f"    {n_bonf} significant after Bonferroni")
    else:
        print("  No Kruskal-Wallis results.")

    # -----------------------------------------------------------------------
    # Save Dunn's post-hoc results
    # -----------------------------------------------------------------------
    if all_dunn:
        dunn_combined = pd.concat(all_dunn, ignore_index=True)
        dunn_path = os.path.join(TABLES_DIR, "dunns_posthoc_results.csv")
        dunn_combined.to_csv(dunn_path, index=False)
        print(f"  Dunn's post-hoc: {len(dunn_combined)} comparisons -> {dunn_path}")

        n_sig = dunn_combined["significant"].sum()
        print(f"    {n_sig} significant pairwise comparisons (Bonferroni)")

        # Save significant pairs separately
        sig_pairs = dunn_combined[dunn_combined["significant"]].copy()
        if not sig_pairs.empty:
            sig_pairs = sig_pairs.sort_values("p_bonferroni")
            sig_path = os.path.join(TABLES_DIR, "dunns_significant_pairs.csv")
            sig_pairs.to_csv(sig_path, index=False)
            print(f"  Significant pairs: {len(sig_pairs)} -> {sig_path}")
    else:
        print("  No Dunn's post-hoc results.")

    # -----------------------------------------------------------------------
    # Save Cliff's delta results
    # -----------------------------------------------------------------------
    if all_cliff:
        cliff_df = pd.DataFrame(all_cliff)
        cliff_path = os.path.join(TABLES_DIR, "cliffs_delta_results.csv")
        cliff_df.to_csv(cliff_path, index=False)
        print(f"  Cliff's delta: {len(cliff_df)} comparisons -> {cliff_path}")

        interp_counts = cliff_df["interpretation"].value_counts()
        print(f"    Effect size distribution:")
        for interp, count in interp_counts.items():
            print(f"      {interp}: {count}")

        # Save large effects separately
        large = cliff_df[cliff_df["interpretation"] == "large"]
        if not large.empty:
            large_path = os.path.join(TABLES_DIR, "cliffs_delta_large_effects.csv")
            large.sort_values("cliffs_delta", key=abs, ascending=False).to_csv(
                large_path, index=False
            )
            print(f"  Large effects: {len(large)} -> {large_path}")
    else:
        print("  No Cliff's delta results.")

    # -----------------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------------
    print("\n--- Generating Figures ---")

    if all_kw:
        kw_combined = pd.concat(all_kw, ignore_index=True)
        plot_kw_summary(
            kw_combined,
            os.path.join(FIGURES_DIR, "kruskal_wallis_summary.png"),
        )

    if all_cliff:
        cliff_combined = pd.DataFrame(all_cliff)
        plot_effect_size_bars(
            cliff_combined,
            os.path.join(FIGURES_DIR, "effect_size_summary.png"),
        )
        plot_effect_size_distribution(
            cliff_combined,
            os.path.join(FIGURES_DIR, "effect_size_distribution.png"),
        )

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    print("\n--- Summary ---")
    summary_rows = []

    if all_kw:
        kw_all = pd.concat(all_kw, ignore_index=True)
        summary_rows.append({
            "test": "Kruskal-Wallis",
            "n_comparisons": len(kw_all),
            "n_significant": int(kw_all["significant_bonferroni"].sum()),
        })

    if all_dunn:
        dunn_all = pd.concat(all_dunn, ignore_index=True)
        summary_rows.append({
            "test": "Dunn's post-hoc (Bonferroni)",
            "n_comparisons": len(dunn_all),
            "n_significant": int(dunn_all["significant"].sum()),
        })

    if all_cliff:
        cliff_all = pd.DataFrame(all_cliff)
        summary_rows.append({
            "test": "Cliff's delta (large effect)",
            "n_comparisons": len(cliff_all),
            "n_significant": int((cliff_all["interpretation"] == "large").sum()),
        })

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = os.path.join(TABLES_DIR, "statistical_tests_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"  Saved: {summary_path}")
        print()
        print(summary_df.to_string(index=False))

    print()
    print("=" * 70)
    print("STATISTICAL TESTS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
