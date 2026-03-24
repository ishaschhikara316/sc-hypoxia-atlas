#!/usr/bin/env python3
"""
10_interactive_viz.py
Generate a narrative, publication-worthy interactive Plotly dashboard for the
Single-Cell Hypoxia Atlas.

Layout: 5 narrative sections with sub-tabs, sticky navigation, stat cards,
context panels, and a cohesive life-sciences design system.

Output: results/figures/interactive/dashboard.html
"""

import os
import sys
import json
from datetime import datetime

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import matplotlib
matplotlib.use("Agg")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    print("ERROR: plotly not installed. Install with: pip install plotly")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCORES_DIR = os.path.join(BASE, "results", "scores")
TABLES_DIR = os.path.join(BASE, "results", "tables")
INTERACTIVE_DIR = os.path.join(BASE, "results", "figures", "interactive")
GENE_SETS_DIR = os.path.join(BASE, "data", "gene_sets")

GENE_SETS_TO_VIZ = [
    "hallmark_hypoxia",
    "ros_signature",
    "altitude_signature",
    "hif_targets",
    "altitude_genes_114",
    "combined_hcc_signature",
]

GS_LABELS = {
    "hallmark_hypoxia": "Hallmark Hypoxia",
    "ros_signature": "ROS Signature",
    "altitude_signature": "Altitude Signature",
    "hif_targets": "HIF Targets",
    "altitude_genes_114": "Altitude Genes (114)",
    "combined_hcc_signature": "Combined HCC Signature",
}

GS_DESCRIPTIONS = {
    "hallmark_hypoxia": "MSigDB Hallmark gene set capturing the canonical transcriptional response to low oxygen, including glycolytic enzymes and angiogenic factors.",
    "ros_signature": "Genes involved in reactive oxygen species production and scavenging, linking oxidative stress to the hypoxic microenvironment.",
    "altitude_signature": "Differentially expressed genes in high-altitude adapted populations, reflecting chronic hypoxia selection pressures.",
    "hif_targets": "Direct transcriptional targets of HIF-1alpha and HIF-2alpha, the master regulators of oxygen sensing.",
    "altitude_genes_114": "Extended set of 114 genes associated with high-altitude adaptation across multiple genome-wide studies.",
    "combined_hcc_signature": "Integrated signature combining hypoxia, ROS, and metabolic genes relevant to hepatocellular carcinoma progression.",
}

# Design tokens
COLORS = {
    "primary": "#1B4332",
    "accent": "#D4A574",
    "bg": "#FAFBFC",
    "card": "#FFFFFF",
    "text_heading": "#1a1a2e",
    "text_body": "#4a4a5a",
    "context_bg": "#f0f7f4",
    "border_light": "rgba(0,0,0,0.08)",
}

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

# Custom diverging colorscale: deep green -> white -> warm gold
DIVERGING_COLORSCALE = [
    [0, "#1B4332"],
    [0.5, "#FAFBFC"],
    [1, "#D4A574"],
]

PLOTLY_LAYOUT_DEFAULTS = dict(
    font=dict(family=FONT_FAMILY, color=COLORS["text_body"]),
    title_font=dict(size=18, color=COLORS["text_heading"], family=FONT_FAMILY),
    plot_bgcolor="white",
    paper_bgcolor=COLORS["bg"],
    xaxis=dict(gridcolor="#eee"),
    yaxis=dict(gridcolor="#eee"),
)

PLOTLY_CONFIG = {
    "responsive": True,
    "displayModeBar": True,
    "displaylogo": False,
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_scores():
    """Load HPA and CellxGene score data."""
    data = {}
    hpa_path = os.path.join(SCORES_DIR, "hpa_scores.csv")
    if os.path.exists(hpa_path):
        df = pd.read_csv(hpa_path)
        if "mean_nTPM" in df.columns:
            df = df.rename(columns={"mean_nTPM": "score"})
        data["HPA"] = df
        print(f"  Loaded HPA scores: {len(df):,} rows")

    cxg_path = os.path.join(SCORES_DIR, "cellxgene_scores.csv")
    if os.path.exists(cxg_path):
        df = pd.read_csv(cxg_path)
        data["CellxGene"] = df
        print(f"  Loaded CellxGene scores: {len(df):,} rows")
    return data


def load_specialists():
    """Load hypoxia specialist cell types."""
    path = os.path.join(TABLES_DIR, "hypoxia_specialists.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"  Loaded specialists: {len(df)} rows")
        return df
    return None


def load_statistics():
    """Load statistical test results."""
    files = {
        "kruskal_wallis": "kruskal_wallis_results.csv",
        "cliffs_delta": "cliffs_delta_results.csv",
        "dunns": "dunns_significant_pairs.csv",
        "summary": "statistical_tests_summary.csv",
    }
    stats = {}
    for key, fname in files.items():
        path = os.path.join(TABLES_DIR, fname)
        if os.path.exists(path):
            stats[key] = pd.read_csv(path)
            print(f"  Loaded {key}: {len(stats[key])} rows")
    return stats


def load_signature_data():
    """Load HCC connection data."""
    files = {
        "signature_top": "signature_integration_top.csv",
        "coactivation": "ros_altitude_coactivation.csv",
        "liver_scores": "liver_cellxgene_scores.csv",
        "gene_summary": "signature_gene_summary.csv",
        "liver_vs_other": "liver_vs_other_tissues.csv",
        "quadrant_enrichment": "quadrant_enrichment.csv",
    }
    sig = {}
    for key, fname in files.items():
        path = os.path.join(TABLES_DIR, fname)
        if os.path.exists(path):
            sig[key] = pd.read_csv(path)
            print(f"  Loaded {key}: {len(sig[key])} rows")
    return sig


def load_regulatory_data():
    """Load regulatory analysis data (TF and pathway activities)."""
    files = {
        "tf_activities": "tf_activities_per_celltype.csv",
        "pathway_activities": "pathway_activities_per_celltype.csv",
        "tf_correlations": "tf_geneset_correlations.csv",
    }
    reg = {}
    for key, fname in files.items():
        path = os.path.join(TABLES_DIR, fname)
        if os.path.exists(path):
            reg[key] = pd.read_csv(path)
            print(f"  Loaded {key}: {len(reg[key])} rows")
    return reg


def load_validation_data():
    """Load external validation results."""
    files = {
        "validation_scores": "validation_scores.csv",
        "validation_comparison": "validation_comparison.csv",
    }
    val = {}
    for key, fname in files.items():
        path = os.path.join(TABLES_DIR, fname)
        if os.path.exists(path):
            val[key] = pd.read_csv(path)
            print(f"  Loaded {key}: {len(val[key])} rows")
    return val


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _apply_layout(fig, **kwargs):
    """Apply standard layout defaults to a figure."""
    layout = dict(PLOTLY_LAYOUT_DEFAULTS)
    layout.update(kwargs)
    fig.update_layout(**layout)
    return fig


def _fig_to_div(fig, div_id):
    """Convert a Plotly figure to an HTML div with a specific ID."""
    html = fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id=div_id,
        config=PLOTLY_CONFIG,
    )
    return html


def _to_long_form(scores_df):
    """Convert scores DataFrame to long form: tissue, cell_type, gene_set, score."""
    if "gene_set" in scores_df.columns:
        value_col = "score" if "score" in scores_df.columns else "mean_nTPM"
        plot_df = scores_df[["tissue", "cell_type", "gene_set", value_col]].copy()
        plot_df.rename(columns={value_col: "score"}, inplace=True)
    else:
        score_cols = [c for c in scores_df.columns if c.startswith("score_")]
        if not score_cols or "cell_type" not in scores_df.columns:
            return None
        id_cols = [c for c in ["tissue", "cell_type"] if c in scores_df.columns]
        if len(id_cols) < 2:
            return None
        agg = scores_df.groupby(id_cols)[score_cols].mean().reset_index()
        plot_df = agg.melt(
            id_vars=id_cols, value_vars=score_cols,
            var_name="gene_set", value_name="score",
        )
        plot_df["gene_set"] = plot_df["gene_set"].str.replace("score_", "")
    return plot_df if not plot_df.empty else None


# ---------------------------------------------------------------------------
# Existing figure builders (updated styling)
# ---------------------------------------------------------------------------

def build_heatmap(scores_df, gene_set_name, source_name):
    """Heatmap of z-scored expression across cell types and tissues."""
    if "gene_set" in scores_df.columns:
        gs_df = scores_df[scores_df["gene_set"] == gene_set_name].copy()
        value_col = "score" if "score" in gs_df.columns else "mean_nTPM"
    else:
        score_col = f"score_{gene_set_name}"
        if score_col not in scores_df.columns:
            return None
        gs_df = scores_df[["tissue", "cell_type", score_col]].copy()
        gs_df = gs_df.groupby(["tissue", "cell_type"])[score_col].mean().reset_index()
        value_col = score_col

    if gs_df.empty or "tissue" not in gs_df.columns or "cell_type" not in gs_df.columns:
        return None

    pivot = gs_df.pivot_table(
        index="cell_type", columns="tissue", values=value_col, aggfunc="mean"
    ).fillna(0)
    pivot = pivot.loc[pivot.sum(axis=1) > 0]
    if pivot.empty or pivot.shape[0] < 2:
        return None

    row_mean = pivot.mean(axis=1)
    row_std = pivot.std(axis=1)
    row_std[row_std == 0] = 1
    pivot_z = pivot.subtract(row_mean, axis=0).divide(row_std, axis=0)

    fig = go.Figure(data=go.Heatmap(
        z=pivot_z.values,
        x=pivot_z.columns.tolist(),
        y=pivot_z.index.tolist(),
        customdata=pivot.values,
        colorscale=DIVERGING_COLORSCALE,
        colorbar=dict(title=dict(text="Z-score", font=dict(size=12))),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Tissue: %{x}<br>"
            "Z-score: %{z:.3f}<br>"
            "Raw score: %{customdata:.3f}"
            "<extra></extra>"
        ),
    ))
    label = GS_LABELS.get(gene_set_name, gene_set_name)
    _apply_layout(
        fig,
        title=dict(text=f"{source_name}: {label}", font=dict(size=18, color=COLORS["text_heading"])),
        xaxis=dict(title="Tissue", tickangle=45, gridcolor="#eee"),
        yaxis=dict(title="Cell Type", tickfont=dict(size=9), gridcolor="#eee"),
        height=max(500, pivot_z.shape[0] * 22),
        width=min(max(800, pivot_z.shape[1] * 80), 1360),
        margin=dict(l=200, r=50, t=80, b=120),
    )
    return fig


def build_tissue_bars(scores_df, gene_set_name, source_name):
    """Per-tissue horizontal bar charts showing top cell types."""
    if "gene_set" in scores_df.columns:
        gs_df = scores_df[scores_df["gene_set"] == gene_set_name].copy()
        value_col = "score" if "score" in gs_df.columns else "mean_nTPM"
    else:
        score_col = f"score_{gene_set_name}"
        if score_col not in scores_df.columns:
            return None
        gs_df = scores_df[["tissue", "cell_type", score_col]].copy()
        gs_df = gs_df.groupby(["tissue", "cell_type"])[score_col].mean().reset_index()
        gs_df.rename(columns={score_col: "score"}, inplace=True)
        value_col = "score"

    if gs_df.empty:
        return None

    tissues = sorted(gs_df["tissue"].unique())
    n_tissues = len(tissues)
    if n_tissues == 0:
        return None

    n_cols = min(3, n_tissues)
    n_rows = int(np.ceil(n_tissues / n_cols))

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=tissues[:n_rows * n_cols],
        vertical_spacing=0.08,
        horizontal_spacing=0.15,
    )
    bar_colors = ["#1B4332", "#2D6A4F", "#40916C", "#52B788", "#74C69D",
                  "#95D5B2", "#B7E4C7", "#D4A574", "#C08B5C", "#A67243",
                  "#8B5E3C", "#6B4226", "#4A2C17", "#D8B4A0"]

    for idx, tissue in enumerate(tissues):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        tissue_data = gs_df[gs_df["tissue"] == tissue].copy()
        tissue_data = tissue_data.sort_values(value_col, ascending=True).tail(15)
        # Truncate long cell type names for y-axis display
        tissue_data["cell_type_display"] = tissue_data["cell_type"].apply(
            lambda x: (x[:37] + "...") if len(x) > 40 else x
        )
        fig.add_trace(
            go.Bar(
                x=tissue_data[value_col],
                y=tissue_data["cell_type_display"],
                orientation="h",
                marker_color=bar_colors[idx % len(bar_colors)],
                name=tissue,
                showlegend=False,
                customdata=tissue_data["cell_type"],
                hovertemplate="<b>%{customdata}</b><br>Score: %{x:.3f}<extra></extra>",
            ),
            row=row, col=col,
        )
        fig.update_yaxes(tickfont=dict(size=8), row=row, col=col)

    label = GS_LABELS.get(gene_set_name, gene_set_name)
    _apply_layout(
        fig,
        title=dict(text=f"{source_name}: {label} by Tissue"),
        height=max(400, n_rows * 400),
        width=min(max(800, n_cols * 400), 1360),
        margin=dict(l=250, r=50, t=80, b=40),
        showlegend=False,
    )
    return fig


def build_cell_type_comparison(scores_df, source_name):
    """Grouped bar chart: top 20 cell types across gene sets."""
    plot_df = _to_long_form(scores_df)
    if plot_df is None:
        return None

    top_ct = plot_df.groupby("cell_type")["score"].mean().nlargest(20).index.tolist()
    ct_means = plot_df[plot_df["cell_type"].isin(top_ct)].copy()
    ct_means = ct_means.groupby(["cell_type", "gene_set"])["score"].mean().reset_index()
    ct_means["gene_set_label"] = ct_means["gene_set"].map(lambda x: GS_LABELS.get(x, x))

    fig = px.bar(
        ct_means, x="cell_type", y="score", color="gene_set_label",
        barmode="group",
        title=f"{source_name}: Gene Set Scores by Cell Type (Top 20)",
        labels={"score": "Mean Score", "cell_type": "Cell Type", "gene_set_label": "Gene Set"},
        color_discrete_sequence=["#1B4332", "#2D6A4F", "#52B788", "#D4A574", "#C08B5C", "#8B5E3C"],
    )
    _apply_layout(
        fig,
        xaxis=dict(tickangle=45, tickfont=dict(size=9), gridcolor="#eee"),
        height=600, width=1200,
        legend=dict(title="Gene Set"),
    )
    return fig


def build_cell_type_drilldown(scores_df, source_name):
    """Faceted bar chart: top 10 cell types with tissue breakdown."""
    plot_df = _to_long_form(scores_df)
    if plot_df is None:
        return None

    top_ct = plot_df.groupby("cell_type")["score"].mean().nlargest(10).index.tolist()
    drill_df = plot_df[plot_df["cell_type"].isin(top_ct)].copy()
    drill_df = drill_df.groupby(["cell_type", "tissue", "gene_set"])["score"].mean().reset_index()
    drill_df["gene_set_label"] = drill_df["gene_set"].map(lambda x: GS_LABELS.get(x, x))

    if drill_df.empty:
        return None

    fig = px.bar(
        drill_df, x="tissue", y="score", color="gene_set_label",
        facet_row="cell_type", barmode="group",
        title=f"{source_name}: Cell Type Drill-Down (Top 10)",
        labels={"score": "Score", "tissue": "Tissue", "gene_set_label": "Gene Set"},
        color_discrete_sequence=["#1B4332", "#2D6A4F", "#52B788", "#D4A574", "#C08B5C", "#8B5E3C"],
    )
    _apply_layout(
        fig,
        height=max(600, len(top_ct) * 200), width=1000,
        xaxis=dict(tickangle=45, gridcolor="#eee"),
        legend=dict(title="Gene Set", orientation="h", y=-0.05),
    )
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    return fig


def build_radar(scores_df, source_name):
    """Radar chart of tissue profiles for top 5 cell types."""
    plot_df = _to_long_form(scores_df)
    if plot_df is None:
        return None

    top5 = plot_df.groupby("cell_type")["score"].mean().nlargest(5).index.tolist()
    radar_colors = ["#1B4332", "#D4A574", "#52B788", "#C08B5C", "#2D6A4F"]

    fig = go.Figure()
    for i, ct in enumerate(top5):
        ct_data = plot_df[plot_df["cell_type"] == ct]
        if ct_data.empty:
            continue
        radar_df = ct_data.groupby("tissue")["score"].mean().reset_index()
        radar_df = radar_df.sort_values("score", ascending=False).head(12)
        if len(radar_df) < 3:
            continue
        fig.add_trace(go.Scatterpolar(
            r=radar_df["score"].tolist() + [radar_df["score"].iloc[0]],
            theta=radar_df["tissue"].tolist() + [radar_df["tissue"].iloc[0]],
            fill="toself",
            name=ct,
            line_color=radar_colors[i % len(radar_colors)],
            opacity=0.6,
        ))

    if not fig.data:
        return None

    _apply_layout(
        fig,
        polar=dict(radialaxis=dict(visible=True, gridcolor="#eee")),
        title=f"{source_name}: Tissue Profiles (Top 5 Cell Types)",
        height=600, width=700,
        legend=dict(title="Cell Type"),
    )
    return fig


# ---------------------------------------------------------------------------
# NEW figure builders
# ---------------------------------------------------------------------------

def build_specialist_bubble(specialists_df):
    """Bubble chart: specialists by tissue coverage and mean score."""
    if specialists_df is None or specialists_df.empty:
        return None

    df = specialists_df.copy()
    # Normalize max_score for bubble sizing
    size_min, size_max = 15, 60
    if df["max_score"].max() > df["max_score"].min():
        df["bubble_size"] = size_min + (df["max_score"] - df["max_score"].min()) / (
            df["max_score"].max() - df["max_score"].min()
        ) * (size_max - size_min)
    else:
        df["bubble_size"] = 30

    fig = go.Figure()
    sources = df["source"].unique()
    source_colors = {"HPA": "#1B4332", "CellxGene": "#D4A574"}

    for source in sources:
        sdf = df[df["source"] == source]
        fig.add_trace(go.Scatter(
            x=sdf["n_tissues_top_quartile"],
            y=sdf["mean_score"],
            mode="markers",
            marker=dict(
                size=sdf["bubble_size"],
                color=source_colors.get(source, "#52B788"),
                opacity=0.75,
                line=dict(width=1, color="white"),
            ),
            name=source,
            customdata=np.stack([
                sdf["cell_type"],
                sdf["n_tissues_top_quartile"],
                sdf["max_score"],
                sdf["tissues_top_quartile"],
                sdf["gene_set"].map(lambda x: GS_LABELS.get(x, x)),
            ], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Source: " + source + "<br>"
                "Gene set: %{customdata[4]}<br>"
                "Top-quartile tissues: %{customdata[1]}<br>"
                "Mean score: %{y:.3f}<br>"
                "Max score: %{customdata[2]}"
                "<extra></extra>"
            ),
        ))

    # Annotate only the top 4 most notable specialists (by n_tissues_top_quartile then mean_score)
    top_annotate = df.sort_values(
        ["n_tissues_top_quartile", "mean_score"], ascending=[False, False]
    ).drop_duplicates(subset="cell_type").head(4)
    for _, row in top_annotate.iterrows():
        fig.add_annotation(
            x=row["n_tissues_top_quartile"],
            y=row["mean_score"],
            text=row["cell_type"],
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowcolor="#666",
            ax=30, ay=-25,
            font=dict(size=9, color=COLORS["text_heading"]),
            bgcolor="rgba(255,255,255,0.85)",
            borderpad=2,
        )

    _apply_layout(
        fig,
        title="Hypoxia Specialist Cell Types",
        xaxis=dict(title="Number of Tissues in Top Quartile", gridcolor="#eee", dtick=1),
        yaxis=dict(title="Mean Hypoxia Score", gridcolor="#eee"),
        height=550, width=900,
        legend=dict(title="Data Source"),
    )
    return fig


def build_specialist_table(specialists_df):
    """Formatted interactive table of specialist cell types."""
    if specialists_df is None or specialists_df.empty:
        return None

    df = specialists_df.sort_values("mean_score", ascending=False).copy()
    df["gene_set_label"] = df["gene_set"].map(lambda x: GS_LABELS.get(x, x))

    header_color = COLORS["primary"]
    row_colors = ["#f0f7f4", "white"]

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=["<b>Cell Type</b>", "<b>Source</b>", "<b>Gene Set</b>",
                    "<b>Top-Q Tissues</b>", "<b>Mean Score</b>",
                    "<b>Median Score</b>", "<b>Max Score</b>",
                    "<b>Tissues Present</b>", "<b>Top-Quartile Tissues</b>"],
            fill_color=header_color,
            font=dict(color="white", size=12, family=FONT_FAMILY),
            align="left",
            height=36,
        ),
        cells=dict(
            values=[
                df["cell_type"], df["source"], df["gene_set_label"],
                df["n_tissues_top_quartile"],
                df["mean_score"].round(2),
                df["median_score"].round(2),
                df["max_score"].round(2),
                df["n_tissues_present"],
                df["tissues_top_quartile"].str.replace("; ", ", "),
            ],
            fill_color=[
                [row_colors[i % 2] for i in range(len(df))]
            ] * 9,
            font=dict(size=11, family=FONT_FAMILY, color=COLORS["text_body"]),
            align="left",
            height=30,
        ),
    )])
    _apply_layout(
        fig,
        title="Hypoxia Specialist Cell Types (Full Table)",
        height=max(400, 40 + len(df) * 32),
        width=1200,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def build_kw_heatmap(kw_df):
    """Heatmap of Kruskal-Wallis significance: tissue x gene_set."""
    if kw_df is None or kw_df.empty:
        return None

    df = kw_df.copy()
    df["neg_log_p"] = -np.log10(df["p_value"].clip(lower=1e-300))
    df["gene_set_label"] = df["gene_set"].map(lambda x: GS_LABELS.get(x, x))

    # Build separate heatmaps for each source
    sources = df["source"].unique()
    figs = {}

    for source in sources:
        sdf = df[df["source"] == source]
        pivot = sdf.pivot_table(
            index="gene_set_label", columns="tissue", values="neg_log_p", aggfunc="mean"
        ).fillna(0)

        sig_pivot = sdf.pivot_table(
            index="gene_set_label", columns="tissue",
            values="significant_bonferroni", aggfunc="max"
        ).fillna(False)

        # Create annotation text: mark significant cells
        annotations = np.where(sig_pivot.values, "*", "")

        fig = go.Figure(data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            text=annotations,
            texttemplate="%{text}",
            colorscale="YlOrRd",
            colorbar=dict(title=dict(text="-log10(p)", font=dict(size=11))),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Tissue: %{x}<br>"
                "-log10(p): %{z:.2f}"
                "<extra></extra>"
            ),
        ))
        _apply_layout(
            fig,
            title=f"Kruskal-Wallis Significance ({source})",
            xaxis=dict(title="Tissue", tickangle=45, gridcolor="#eee"),
            yaxis=dict(title="Gene Set", gridcolor="#eee"),
            height=400,
            width=max(700, pivot.shape[1] * 55),
            margin=dict(l=180, r=50, t=80, b=120),
        )
        figs[source] = fig

    return figs


def build_effect_distribution(cliffs_df):
    """Stacked bar chart of effect size categories per gene set."""
    if cliffs_df is None or cliffs_df.empty:
        return None

    df = cliffs_df.copy()
    df["gene_set_label"] = df["gene_set"].map(lambda x: GS_LABELS.get(x, x))

    # Count interpretations per gene set
    counts = df.groupby(["gene_set_label", "interpretation"]).size().reset_index(name="count")

    order = ["negligible", "small", "medium", "large"]
    effect_colors = {
        "negligible": "#B7E4C7",
        "small": "#52B788",
        "medium": "#D4A574",
        "large": "#1B4332",
    }

    fig = go.Figure()
    for effect in order:
        edf = counts[counts["interpretation"] == effect]
        fig.add_trace(go.Bar(
            x=edf["gene_set_label"],
            y=edf["count"],
            name=effect.capitalize(),
            marker_color=effect_colors[effect],
            hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y}<extra></extra>",
        ))

    _apply_layout(
        fig,
        title="Cliff's Delta Effect Size Distribution by Gene Set",
        barmode="stack",
        xaxis=dict(title="Gene Set", tickangle=30, gridcolor="#eee"),
        yaxis=dict(title="Number of Pairwise Comparisons", gridcolor="#eee"),
        height=500, width=800,
        legend=dict(title="Effect Size"),
    )
    return fig


def build_volcano(dunns_df):
    """Volcano-style plot: z-statistic vs -log10(p) for Dunn's pairs."""
    if dunns_df is None or dunns_df.empty:
        return None

    df = dunns_df.copy()
    df["neg_log_p"] = -np.log10(df["p_value"].clip(lower=1e-300))
    df["gene_set_label"] = df["gene_set"].map(lambda x: GS_LABELS.get(x, x))

    # Subsample if too many points for performance
    if len(df) > 2000:
        df = df.sample(2000, random_state=42)

    gs_colors = {
        "Hallmark Hypoxia": "#1B4332",
        "ROS Signature": "#52B788",
        "Altitude Signature": "#D4A574",
        "HIF Targets": "#C08B5C",
        "Altitude Genes (114)": "#2D6A4F",
        "Combined HCC Signature": "#8B5E3C",
    }

    fig = go.Figure()
    for gs_label in sorted(df["gene_set_label"].unique()):
        gsdf = df[df["gene_set_label"] == gs_label]
        fig.add_trace(go.Scatter(
            x=gsdf["z_statistic"],
            y=gsdf["neg_log_p"],
            mode="markers",
            marker=dict(
                size=5,
                color=gs_colors.get(gs_label, "#999"),
                opacity=0.5,
            ),
            name=gs_label,
            customdata=np.stack([
                gsdf["tissue"], gsdf["group_1"], gsdf["group_2"]
            ], axis=-1),
            hovertemplate=(
                "<b>%{customdata[1]} vs %{customdata[2]}</b><br>"
                "Tissue: %{customdata[0]}<br>"
                "z-statistic: %{x:.2f}<br>"
                "-log10(p): %{y:.2f}"
                "<extra></extra>"
            ),
        ))

    _apply_layout(
        fig,
        title="Dunn's Post-Hoc Test Results (Volcano-Style)",
        xaxis=dict(title="Z-Statistic", gridcolor="#eee", zeroline=True, zerolinecolor="#ccc"),
        yaxis=dict(title="-log10(p-value)", gridcolor="#eee"),
        height=550, width=900,
        legend=dict(title="Gene Set"),
    )
    return fig


def build_signature_heatmap(sig_df):
    """Heatmap of signature gene expression across cell types."""
    if sig_df is None or sig_df.empty:
        return None

    df = sig_df.copy()
    genes = df["gene"].tolist()
    cell_types = [c for c in df.columns if c != "gene"]
    z_values = df[cell_types].values.astype(float)

    fig = go.Figure(data=go.Heatmap(
        z=z_values,
        x=cell_types,
        y=genes,
        colorscale="RdYlBu_r",
        colorbar=dict(title=dict(text="Expression", font=dict(size=11))),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Cell type: %{x}<br>"
            "Expression: %{z:.2f}"
            "<extra></extra>"
        ),
    ))
    _apply_layout(
        fig,
        title="HCC Signature Gene Expression Across Cell Types",
        xaxis=dict(title="Cell Type", tickangle=45, tickfont=dict(size=9), gridcolor="#eee"),
        yaxis=dict(title="Gene", tickfont=dict(size=10), gridcolor="#eee"),
        height=max(450, len(genes) * 25),
        width=max(800, len(cell_types) * 50),
        margin=dict(l=100, r=50, t=80, b=150),
    )
    return fig


def build_coactivation_scatter(coact_df):
    """Scatter plot of ROS vs altitude co-activation with quadrant annotations."""
    if coact_df is None or coact_df.empty:
        return None

    df = coact_df.copy()
    ros_median = df["ros_mean"].median()
    alt_median = df["altitude_mean"].median()

    fig = go.Figure()

    # Quadrant coloring
    df["quadrant"] = "Low ROS / Low Alt"
    df.loc[(df["ros_mean"] >= ros_median) & (df["altitude_mean"] >= alt_median), "quadrant"] = "High ROS / High Alt"
    df.loc[(df["ros_mean"] >= ros_median) & (df["altitude_mean"] < alt_median), "quadrant"] = "High ROS / Low Alt"
    df.loc[(df["ros_mean"] < ros_median) & (df["altitude_mean"] >= alt_median), "quadrant"] = "Low ROS / High Alt"

    quad_colors = {
        "High ROS / High Alt": "#1B4332",
        "High ROS / Low Alt": "#D4A574",
        "Low ROS / High Alt": "#52B788",
        "Low ROS / Low Alt": "#B7E4C7",
    }

    for quad, color in quad_colors.items():
        qdf = df[df["quadrant"] == quad]
        fig.add_trace(go.Scatter(
            x=qdf["ros_mean"],
            y=qdf["altitude_mean"],
            mode="markers+text",
            marker=dict(size=10, color=color, opacity=0.8, line=dict(width=1, color="white")),
            text=qdf["cell_type"],
            textposition="top right",
            textfont=dict(size=8),
            name=quad,
            hovertemplate=(
                "<b>%{text}</b><br>"
                "ROS mean: %{x:.2f}<br>"
                "Altitude mean: %{y:.2f}"
                "<extra></extra>"
            ),
        ))

    # Quadrant lines
    fig.add_hline(y=alt_median, line_dash="dash", line_color="#ccc", line_width=1)
    fig.add_vline(x=ros_median, line_dash="dash", line_color="#ccc", line_width=1)

    # Quadrant label annotations
    x_range = df["ros_mean"].max() - df["ros_mean"].min()
    y_range = df["altitude_mean"].max() - df["altitude_mean"].min()
    fig.add_annotation(x=df["ros_mean"].max() - x_range * 0.05, y=df["altitude_mean"].max() - y_range * 0.02,
                       text="High ROS / High Altitude", showarrow=False,
                       font=dict(size=10, color="#1B4332"), opacity=0.6)
    fig.add_annotation(x=df["ros_mean"].min() + x_range * 0.05, y=df["altitude_mean"].min() + y_range * 0.02,
                       text="Low ROS / Low Altitude", showarrow=False,
                       font=dict(size=10, color="#999"), opacity=0.6)

    _apply_layout(
        fig,
        title="ROS-Altitude Co-Activation Across Cell Types",
        xaxis=dict(title="Mean ROS Signature Score", gridcolor="#eee"),
        yaxis=dict(title="Mean Altitude Signature Score", gridcolor="#eee"),
        height=600, width=800,
        legend=dict(title="Quadrant"),
    )
    return fig


def build_liver_bars(liver_df):
    """Grouped bar chart of liver cell type scores."""
    if liver_df is None or liver_df.empty:
        return None

    df = liver_df.copy()
    score_cols = [c for c in df.columns if c.startswith("score_")]
    if not score_cols:
        return None

    melted = df.melt(
        id_vars=["cell_type"], value_vars=score_cols,
        var_name="gene_set", value_name="score",
    )
    melted["gene_set"] = melted["gene_set"].str.replace("score_", "")
    melted["gene_set_label"] = melted["gene_set"].map(lambda x: GS_LABELS.get(x, x))

    fig = px.bar(
        melted, x="gene_set_label", y="score", color="cell_type",
        barmode="group",
        title="Liver Cell Type Gene Set Scores (CellxGene)",
        labels={"score": "Mean Score", "gene_set_label": "Gene Set", "cell_type": "Cell Type"},
        color_discrete_sequence=["#1B4332", "#D4A574"],
    )
    _apply_layout(
        fig,
        xaxis=dict(tickangle=30, gridcolor="#eee"),
        height=450, width=700,
        legend=dict(title="Cell Type"),
    )
    return fig


# ---------------------------------------------------------------------------
# Regulatory figure builders
# ---------------------------------------------------------------------------

def build_tf_heatmap(reg_data):
    """Interactive heatmap of TF activities per cell type."""
    tf_df = reg_data.get("tf_activities")
    if tf_df is None or tf_df.empty:
        return None

    df = tf_df.copy()
    if "cell_type" in df.columns:
        df = df.set_index("cell_type")

    # Select top 25 cell types by absolute activity
    abs_sums = df.abs().sum(axis=1).sort_values(ascending=False)
    top_ct = abs_sums.head(25).index
    plot_df = df.loc[top_ct]

    fig = go.Figure(data=go.Heatmap(
        z=plot_df.values,
        x=plot_df.columns.tolist(),
        y=plot_df.index.tolist(),
        colorscale="RdBu_r",
        zmid=0,
        colorbar=dict(title=dict(text="TF Activity", font=dict(size=11))),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "TF: %{x}<br>"
            "Activity: %{z:.3f}"
            "<extra></extra>"
        ),
    ))
    _apply_layout(
        fig,
        title="Transcription Factor Activities (DoRothEA + ULM)",
        xaxis=dict(title="Transcription Factor", tickangle=45, gridcolor="#eee"),
        yaxis=dict(title="Cell Type", tickfont=dict(size=9), gridcolor="#eee"),
        height=max(500, len(top_ct) * 22),
        width=min(max(800, len(plot_df.columns) * 60), 1360),
        margin=dict(l=200, r=50, t=80, b=120),
    )
    return fig


def build_tf_correlation(reg_data):
    """Heatmap of TF-gene set Spearman correlations."""
    corr_df = reg_data.get("tf_correlations")
    if corr_df is None or corr_df.empty:
        return None

    pivot = corr_df.pivot_table(
        index="tf", columns="gene_set", values="spearman_rho"
    ).fillna(0)

    # Clean gene set names for display
    pivot.columns = [GS_LABELS.get(c, c.replace("_", " ").title())
                     for c in pivot.columns]

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="RdBu_r",
        zmid=0,
        text=np.round(pivot.values, 2).astype(str),
        texttemplate="%{text}",
        colorbar=dict(title=dict(text="Spearman rho", font=dict(size=11))),
        hovertemplate=(
            "<b>%{y}</b> vs <b>%{x}</b><br>"
            "Spearman rho: %{z:.3f}"
            "<extra></extra>"
        ),
    ))
    _apply_layout(
        fig,
        title="TF Activity vs Gene Set Score Correlations",
        xaxis=dict(title="Gene Set", tickangle=30, gridcolor="#eee"),
        yaxis=dict(title="Transcription Factor", gridcolor="#eee"),
        height=max(400, len(pivot) * 40),
        width=max(600, len(pivot.columns) * 100),
        margin=dict(l=120, r=50, t=80, b=120),
    )
    return fig


def build_pathway_bars(reg_data):
    """Grouped bar chart of pathway activities for top cell types."""
    pw_df = reg_data.get("pathway_activities")
    if pw_df is None or pw_df.empty:
        return None

    df = pw_df.copy()
    if "cell_type" in df.columns:
        df = df.set_index("cell_type")

    # Top 20 cell types by absolute pathway activity
    abs_sums = df.abs().sum(axis=1).sort_values(ascending=False)
    top_ct = abs_sums.head(20).index
    plot_df = df.loc[top_ct]

    fig = go.Figure(data=go.Heatmap(
        z=plot_df.values,
        x=plot_df.columns.tolist(),
        y=plot_df.index.tolist(),
        colorscale="RdBu_r",
        zmid=0,
        colorbar=dict(title=dict(text="Pathway Activity", font=dict(size=11))),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Pathway: %{x}<br>"
            "Activity: %{z:.3f}"
            "<extra></extra>"
        ),
    ))
    _apply_layout(
        fig,
        title="Pathway Activities (PROGENy + MLM)",
        xaxis=dict(title="Pathway", tickangle=45, gridcolor="#eee"),
        yaxis=dict(title="Cell Type", tickfont=dict(size=9), gridcolor="#eee"),
        height=max(500, len(top_ct) * 22),
        width=min(max(800, len(plot_df.columns) * 70), 1360),
        margin=dict(l=200, r=50, t=80, b=120),
    )
    return fig


# ---------------------------------------------------------------------------
# HCC enhancement figure builders
# ---------------------------------------------------------------------------

def build_gene_baselines_table(sig_data):
    """Table showing which signature genes are highly expressed in normal tissues."""
    gene_summary = sig_data.get("gene_summary")
    if gene_summary is None or gene_summary.empty:
        return None

    df = gene_summary.sort_values("max_expression", ascending=False).copy()

    # Color-code by signature
    sig_colors = []
    for _, row in df.iterrows():
        if row.get("in_ros") and row.get("in_altitude"):
            sig_colors.append("Both")
        elif row.get("in_ros"):
            sig_colors.append("ROS")
        else:
            sig_colors.append("Altitude")

    header_color = COLORS["primary"]
    row_colors = ["#f0f7f4", "white"]

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=["<b>Gene</b>", "<b>Signature</b>", "<b>Mean nTPM</b>",
                    "<b>Max nTPM</b>", "<b>Top Cell Type</b>",
                    "<b>Cell Types Expressed</b>"],
            fill_color=header_color,
            font=dict(color="white", size=12, family=FONT_FAMILY),
            align="left",
            height=36,
        ),
        cells=dict(
            values=[
                df["gene"],
                sig_colors,
                df["mean_across_celltypes"].round(1),
                df["max_expression"].round(1),
                df["max_celltype"],
                df["n_celltypes_expressed"],
            ],
            fill_color=[
                [row_colors[i % 2] for i in range(len(df))]
            ] * 6,
            font=dict(size=11, family=FONT_FAMILY, color=COLORS["text_body"]),
            align="left",
            height=30,
        ),
    )])
    _apply_layout(
        fig,
        title="HCC Signature Gene Baselines in Normal Tissues",
        height=max(400, 40 + len(df) * 32),
        width=900,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def build_liver_comparison(sig_data):
    """Paired bars comparing liver expression to other-tissue mean."""
    liver_vs = sig_data.get("liver_vs_other")
    if liver_vs is None or liver_vs.empty:
        return None

    # Aggregate: mean per gene across shared cell types
    gene_agg = liver_vs.groupby("gene").agg({
        "liver_nTPM": "mean",
        "other_mean_nTPM": "mean",
        "fold_change": "mean",
    }).sort_values("fold_change", ascending=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=gene_agg.index.tolist(),
        x=gene_agg["liver_nTPM"].values,
        name="Liver",
        orientation="h",
        marker_color="#1B4332",
        hovertemplate="<b>%{y}</b><br>Liver: %{x:.1f} nTPM<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=gene_agg.index.tolist(),
        x=gene_agg["other_mean_nTPM"].values,
        name="Other Tissues (mean)",
        orientation="h",
        marker_color="#D4A574",
        hovertemplate="<b>%{y}</b><br>Other tissues: %{x:.1f} nTPM<extra></extra>",
    ))

    _apply_layout(
        fig,
        title="Liver vs Other Tissues: Signature Gene Expression",
        barmode="group",
        xaxis=dict(title="Mean Expression (nTPM)", gridcolor="#eee"),
        yaxis=dict(title="Gene", tickfont=dict(size=10), gridcolor="#eee"),
        height=max(400, len(gene_agg) * 30),
        width=800,
        legend=dict(title="Tissue"),
    )
    return fig


# ---------------------------------------------------------------------------
# Validation figure builders
# ---------------------------------------------------------------------------

def build_validation_scatter(val_data):
    """Correlation scatter: atlas score vs validation fold change."""
    comp_df = val_data.get("validation_comparison")
    if comp_df is None or comp_df.empty:
        return None

    df = comp_df.dropna(subset=["atlas_mean_specialist_score", "validation_log2fc"])
    if len(df) < 2:
        return None

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["atlas_mean_specialist_score"],
        y=df["validation_log2fc"],
        mode="markers+text",
        marker=dict(size=14, color="#1B4332", opacity=0.85,
                    line=dict(width=1.5, color="white")),
        text=df["gene_set"].apply(lambda x: GS_LABELS.get(x, x.replace("_", " ").title())),
        textposition="top right",
        textfont=dict(size=9),
        hovertemplate=(
            "<b>%{text}</b><br>"
            "Atlas score: %{x:.3f}<br>"
            "Validation log2FC: %{y:.3f}"
            "<extra></extra>"
        ),
    ))

    fig.add_hline(y=0, line_dash="dash", line_color="#ccc", line_width=1)

    _apply_layout(
        fig,
        title="Atlas Specialist Score vs External Validation Response",
        xaxis=dict(title="Atlas Mean Specialist Score", gridcolor="#eee"),
        yaxis=dict(title="Validation log2(Hypoxia/Normoxia)", gridcolor="#eee"),
        height=500, width=700,
        showlegend=False,
    )
    return fig


def build_validation_bars(val_data):
    """Grouped bars: gene set scores in hypoxia vs normoxia."""
    scores_df = val_data.get("validation_scores")
    comp_df = val_data.get("validation_comparison")
    if comp_df is None or comp_df.empty:
        return None

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[GS_LABELS.get(gs, gs) for gs in comp_df["gene_set"]],
        y=comp_df["validation_hypoxia_mean"],
        name="Hypoxia",
        marker_color="#1B4332",
    ))
    fig.add_trace(go.Bar(
        x=[GS_LABELS.get(gs, gs) for gs in comp_df["gene_set"]],
        y=comp_df["validation_normoxia_mean"],
        name="Normoxia",
        marker_color="#D4A574",
    ))

    _apply_layout(
        fig,
        title="Gene Set Scores: Hypoxia vs Normoxia (External Validation)",
        barmode="group",
        xaxis=dict(title="Gene Set", tickangle=30, gridcolor="#eee"),
        yaxis=dict(title="Mean Score", gridcolor="#eee"),
        height=450, width=800,
        legend=dict(title="Condition"),
    )
    return fig


# ---------------------------------------------------------------------------
# HTML / CSS / JS generation
# ---------------------------------------------------------------------------

def get_css():
    """Return the complete dashboard CSS."""
    return """
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    *, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }

    body {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        background: #FAFBFC;
        color: #4a4a5a;
        line-height: 1.6;
    }

    /* --- Sticky Navigation --- */
    .nav-primary {
        position: sticky;
        top: 0;
        z-index: 1000;
        background: #1B4332;
        display: flex;
        align-items: center;
        padding: 0 24px;
        height: 56px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.15);
    }
    .nav-logo {
        font-size: 16px;
        font-weight: 700;
        color: white;
        margin-right: 32px;
        white-space: nowrap;
        letter-spacing: -0.3px;
    }
    .nav-logo span { color: #D4A574; }
    .nav-buttons { display: flex; gap: 4px; }
    .nav-btn {
        padding: 8px 20px;
        border: none;
        background: transparent;
        color: rgba(255,255,255,0.7);
        font-family: inherit;
        font-size: 13px;
        font-weight: 500;
        cursor: pointer;
        border-radius: 6px;
        transition: all 0.2s ease;
        white-space: nowrap;
    }
    .nav-btn:hover { background: rgba(255,255,255,0.1); color: white; }
    .nav-btn.active {
        color: white;
        background: rgba(255,255,255,0.15);
        border-bottom: 2px solid #D4A574;
    }

    /* --- Container --- */
    .container { max-width: 1400px; margin: 0 auto; padding: 24px; }

    /* --- Sections --- */
    .dashboard-section { display: none; }
    .dashboard-section.active { display: block; }

    /* --- Section Headers --- */
    .section-header {
        border-left: 4px solid #D4A574;
        padding-left: 16px;
        margin-bottom: 24px;
        margin-top: 8px;
    }
    .section-header h2 {
        font-size: 24px;
        font-weight: 700;
        color: #1a1a2e;
        letter-spacing: -0.5px;
    }
    .section-header p {
        font-size: 14px;
        color: #4a4a5a;
        margin-top: 4px;
    }

    /* --- Stat Cards --- */
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 28px;
    }
    .stat-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.12);
    }
    .stat-value {
        font-size: 32px;
        font-weight: 700;
        color: #1B4332;
        line-height: 1.1;
    }
    .stat-label {
        font-size: 13px;
        color: #4a4a5a;
        margin-top: 6px;
        font-weight: 500;
    }
    .stat-accent .stat-value { color: #D4A574; }

    /* --- Context Panels --- */
    .context-panel {
        background: #f0f7f4;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 24px;
        font-size: 13.5px;
        line-height: 1.7;
        color: #2d3436;
        border: 1px solid rgba(27,67,50,0.08);
    }
    .context-panel strong { color: #1B4332; }

    /* --- Sub-tabs --- */
    .subtab-bar {
        display: flex;
        gap: 6px;
        margin-bottom: 20px;
        flex-wrap: wrap;
    }
    .subtab-btn {
        padding: 7px 16px;
        border: 1px solid #ddd;
        background: white;
        color: #4a4a5a;
        font-family: inherit;
        font-size: 12.5px;
        font-weight: 500;
        cursor: pointer;
        border-radius: 6px;
        transition: all 0.2s ease;
    }
    .subtab-btn:hover { border-color: #1B4332; color: #1B4332; }
    .subtab-btn.active {
        background: #1B4332;
        color: white;
        border-color: #1B4332;
    }
    .subtab-content { display: none; }
    .subtab-content.active { display: block; }

    /* --- Filter controls --- */
    .filter-bar {
        display: flex;
        gap: 12px;
        align-items: center;
        margin-bottom: 16px;
        flex-wrap: wrap;
    }
    .filter-bar label {
        font-size: 12.5px;
        font-weight: 600;
        color: #1a1a2e;
    }
    .filter-bar select {
        padding: 6px 12px;
        border: 1px solid #ddd;
        border-radius: 6px;
        font-family: inherit;
        font-size: 12.5px;
        color: #4a4a5a;
        background: white;
        cursor: pointer;
        outline: none;
        transition: border-color 0.2s;
    }
    .filter-bar select:focus { border-color: #1B4332; }

    /* --- Chart card wrapper --- */
    .chart-card {
        background: white;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        overflow-x: auto;
    }

    /* --- Chart explanation panels --- */
    .chart-explain {
        font-size: 13px;
        color: #4a4a5a;
        line-height: 1.6;
        padding: 10px 16px;
        margin-bottom: 8px;
        border-left: 3px solid #D4A574;
        background: #fffcf8;
        border-radius: 0 6px 6px 0;
    }
    .chart-explain strong { color: #1B4332; }

    /* --- Quick-jump buttons --- */
    .jump-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 12px;
        margin-top: 24px;
    }
    .jump-btn {
        display: flex;
        flex-direction: column;
        align-items: center;
        padding: 16px;
        background: white;
        border: 1px solid #e8e8e8;
        border-radius: 10px;
        cursor: pointer;
        transition: all 0.2s ease;
        text-decoration: none;
        color: inherit;
        font-family: inherit;
    }
    .jump-btn:hover {
        border-color: #1B4332;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    .jump-btn .jump-num {
        font-size: 22px;
        font-weight: 700;
        color: #D4A574;
        margin-bottom: 4px;
    }
    .jump-btn .jump-title {
        font-size: 13px;
        font-weight: 600;
        color: #1a1a2e;
    }
    .jump-btn .jump-desc {
        font-size: 11px;
        color: #4a4a5a;
        margin-top: 4px;
        text-align: center;
    }

    /* --- Footer --- */
    .dashboard-footer {
        text-align: center;
        padding: 32px 24px;
        border-top: 1px solid #eee;
        margin-top: 40px;
        font-size: 12px;
        color: #999;
    }
    .dashboard-footer strong { color: #4a4a5a; }

    /* --- Responsive --- */
    @media (max-width: 768px) {
        .stat-grid { grid-template-columns: repeat(2, 1fr); }
        .jump-grid { grid-template-columns: repeat(2, 1fr); }
        .nav-primary { flex-wrap: wrap; height: auto; padding: 12px 16px; }
        .nav-logo { margin-bottom: 8px; }
        .nav-buttons { flex-wrap: wrap; }
        .container { padding: 16px; }
        .filter-bar { flex-direction: column; align-items: flex-start; }
    }
    @media (max-width: 480px) {
        .stat-grid { grid-template-columns: 1fr; }
        .jump-grid { grid-template-columns: 1fr; }
    }
    """


def get_javascript():
    """Return the complete dashboard JavaScript."""
    return """
    function showSection(sectionId) {
        document.querySelectorAll('.dashboard-section').forEach(function(el) {
            el.classList.remove('active');
        });
        document.querySelectorAll('.nav-btn').forEach(function(el) {
            el.classList.remove('active');
        });
        var section = document.getElementById(sectionId);
        if (section) {
            section.classList.add('active');
        }
        var btn = document.querySelector('[data-section="' + sectionId + '"]');
        if (btn) {
            btn.classList.add('active');
        }
        window.scrollTo({ top: 0, behavior: 'smooth' });
        // Trigger Plotly resize for correct chart dimensions
        setTimeout(function() {
            window.dispatchEvent(new Event('resize'));
        }, 100);
    }

    function showSubTab(sectionId, tabId) {
        var section = document.getElementById(sectionId);
        if (!section) return;
        section.querySelectorAll('.subtab-content').forEach(function(el) {
            el.classList.remove('active');
        });
        section.querySelectorAll('.subtab-btn').forEach(function(el) {
            el.classList.remove('active');
        });
        var tab = document.getElementById(tabId);
        if (tab) {
            tab.classList.add('active');
        }
        var btn = section.querySelector('[data-subtab="' + tabId + '"]');
        if (btn) {
            btn.classList.add('active');
        }
        setTimeout(function() {
            window.dispatchEvent(new Event('resize'));
        }, 100);
    }

    function updateLandscapeView() {
        var source = document.getElementById('landscape-source').value;
        var gs = document.getElementById('landscape-geneset').value;
        var activeSubtab = document.querySelector('#landscape .subtab-btn.active');
        var chartType = activeSubtab ? activeSubtab.getAttribute('data-charttype') : 'heatmap';

        // Hide all landscape chart divs
        document.querySelectorAll('.landscape-chart').forEach(function(el) {
            el.style.display = 'none';
        });

        // Show the matching one
        var targetId = 'lc-' + chartType + '-' + source + '-' + gs;
        var target = document.getElementById(targetId);
        if (target) {
            target.style.display = 'block';
        }

        setTimeout(function() {
            window.dispatchEvent(new Event('resize'));
        }, 100);
    }

    function switchLandscapeTab(tabName) {
        document.querySelectorAll('#landscape .subtab-btn').forEach(function(el) {
            el.classList.remove('active');
        });
        var btn = document.querySelector('#landscape .subtab-btn[data-charttype="' + tabName + '"]');
        if (btn) btn.classList.add('active');
        // Toggle explanation panels
        document.querySelectorAll('.landscape-explain').forEach(function(el) {
            el.style.display = 'none';
        });
        var explainEl = document.getElementById('explain-' + tabName);
        if (explainEl) explainEl.style.display = 'block';
        updateLandscapeView();
    }

    // Initialize on load
    document.addEventListener('DOMContentLoaded', function() {
        showSection('overview');
    });
    """


# ---------------------------------------------------------------------------
# Dashboard assembly
# ---------------------------------------------------------------------------

def build_dashboard(data, specialists_df, stats, sig_data, output_dir,
                    reg_data=None, val_data=None):
    """Assemble all sections into a single narrative HTML dashboard."""

    chart_counter = [0]

    def next_id(prefix="chart"):
        chart_counter[0] += 1
        return f"{prefix}-{chart_counter[0]}"

    def fig_html(fig, prefix="chart"):
        """Convert figure to embedded HTML with unique ID."""
        if fig is None:
            return ""
        cid = next_id(prefix)
        return f'<div class="chart-card">{_fig_to_div(fig, cid)}</div>'

    # ------------------------------------------------------------------
    # Pre-build all figures
    # ------------------------------------------------------------------
    print("\n  Building figures...")

    # Compute stats for overview
    hpa_df = data.get("HPA")
    cxg_df = data.get("CellxGene")
    n_tissues = 0
    n_cell_types = 0
    if hpa_df is not None:
        n_tissues = hpa_df["tissue"].nunique()
        n_cell_types = hpa_df["cell_type"].nunique()
    top_specialist = "N/A"
    if specialists_df is not None and not specialists_df.empty:
        top_specialist = specialists_df.sort_values("n_tissues_top_quartile", ascending=False).iloc[0]["cell_type"]

    # Overview hero heatmap
    hero_heatmap = None
    if hpa_df is not None:
        hero_heatmap = build_heatmap(hpa_df, "hallmark_hypoxia", "HPA")
        if hero_heatmap:
            print("    Built: Overview hero heatmap")

    # Cross-Tissue Landscape: build all source x gene_set x chart_type combos
    landscape_charts = {}  # key: (chart_type, source, gene_set) -> html
    available_sources = []
    available_gene_sets = set()

    for source_name, scores_df in data.items():
        available_sources.append(source_name)
        for gs_name in GENE_SETS_TO_VIZ:
            # Heatmap
            fig = build_heatmap(scores_df, gs_name, source_name)
            if fig:
                key = f"lc-heatmap-{source_name}-{gs_name}"
                landscape_charts[key] = _fig_to_div(fig, next_id("lc-hm"))
                available_gene_sets.add(gs_name)
                print(f"    Built: Landscape heatmap {source_name}/{gs_name}")

            # Tissue bars
            fig = build_tissue_bars(scores_df, gs_name, source_name)
            if fig:
                key = f"lc-bars-{source_name}-{gs_name}"
                landscape_charts[key] = _fig_to_div(fig, next_id("lc-tb"))
                available_gene_sets.add(gs_name)
                print(f"    Built: Landscape bars {source_name}/{gs_name}")

        # Radar (not per gene set, uses all combined)
        fig = build_radar(scores_df, source_name)
        if fig:
            for gs_name in GENE_SETS_TO_VIZ:
                key = f"lc-radar-{source_name}-{gs_name}"
                landscape_charts[key] = _fig_to_div(fig, next_id("lc-rd"))
            print(f"    Built: Landscape radar {source_name}")

    available_gene_sets = [gs for gs in GENE_SETS_TO_VIZ if gs in available_gene_sets]

    # Specialists
    specialist_bubble = build_specialist_bubble(specialists_df)
    if specialist_bubble:
        print("    Built: Specialist bubble chart")
    specialist_table = build_specialist_table(specialists_df)
    if specialist_table:
        print("    Built: Specialist table")

    # Cell type comparison & drilldown (per source)
    ct_comparisons = {}
    ct_drilldowns = {}
    for source_name, scores_df in data.items():
        fig = build_cell_type_comparison(scores_df, source_name)
        if fig:
            ct_comparisons[source_name] = fig
            print(f"    Built: Cell type comparison ({source_name})")
        fig = build_cell_type_drilldown(scores_df, source_name)
        if fig:
            ct_drilldowns[source_name] = fig
            print(f"    Built: Cell type drilldown ({source_name})")

    # Statistics
    kw_heatmaps = {}
    effect_dist = None
    volcano = None
    kw_sig = 0
    kw_total = 0
    dunns_sig = 0
    medium_large_pct = 0

    if stats:
        kw_df = stats.get("kruskal_wallis")
        if kw_df is not None:
            kw_figs = build_kw_heatmap(kw_df)
            if kw_figs:
                kw_heatmaps = kw_figs
                print("    Built: KW significance heatmaps")
            kw_total = len(kw_df)
            kw_sig = int(kw_df["significant_bonferroni"].sum()) if "significant_bonferroni" in kw_df.columns else 0

        cliffs_df = stats.get("cliffs_delta")
        if cliffs_df is not None:
            effect_dist = build_effect_distribution(cliffs_df)
            if effect_dist:
                print("    Built: Effect size distribution")
            n_total = len(cliffs_df)
            n_medium_large = len(cliffs_df[cliffs_df["interpretation"].isin(["medium", "large"])])
            medium_large_pct = round(100 * n_medium_large / n_total, 1) if n_total > 0 else 0

        dunns_df = stats.get("dunns")
        if dunns_df is not None:
            volcano = build_volcano(dunns_df)
            if volcano:
                print("    Built: Volcano plot")
            dunns_sig = int(dunns_df["significant"].sum()) if "significant" in dunns_df.columns else len(dunns_df)

    # HCC Connection
    sig_heatmap = None
    coact_scatter = None
    liver_bars = None
    gene_baselines_table = None
    liver_comparison = None
    if sig_data:
        if "signature_top" in sig_data:
            sig_heatmap = build_signature_heatmap(sig_data["signature_top"])
            if sig_heatmap:
                print("    Built: Signature heatmap")
        if "coactivation" in sig_data:
            coact_scatter = build_coactivation_scatter(sig_data["coactivation"])
            if coact_scatter:
                print("    Built: Co-activation scatter")
        if "liver_scores" in sig_data:
            liver_bars = build_liver_bars(sig_data["liver_scores"])
            if liver_bars:
                print("    Built: Liver bars")
        if "gene_summary" in sig_data:
            gene_baselines_table = build_gene_baselines_table(sig_data)
            if gene_baselines_table:
                print("    Built: Gene baselines table")
        if "liver_vs_other" in sig_data:
            liver_comparison = build_liver_comparison(sig_data)
            if liver_comparison:
                print("    Built: Liver comparison")

    # Regulatory Network
    reg_tf_heatmap = None
    reg_tf_corr = None
    reg_pathway = None
    if reg_data:
        reg_tf_heatmap = build_tf_heatmap(reg_data)
        if reg_tf_heatmap:
            print("    Built: TF activity heatmap")
        reg_tf_corr = build_tf_correlation(reg_data)
        if reg_tf_corr:
            print("    Built: TF correlation heatmap")
        reg_pathway = build_pathway_bars(reg_data)
        if reg_pathway:
            print("    Built: Pathway activity heatmap")

    # External Validation
    val_scatter = None
    val_bars = None
    if val_data:
        val_scatter = build_validation_scatter(val_data)
        if val_scatter:
            print("    Built: Validation scatter")
        val_bars = build_validation_bars(val_data)
        if val_bars:
            print("    Built: Validation bars")

    # ------------------------------------------------------------------
    # Assemble HTML
    # ------------------------------------------------------------------
    print("\n  Assembling HTML...")

    # --- Section 1: Overview ---
    overview_html = f"""
    <section id="overview" class="dashboard-section active">
        <div class="section-header">
            <h2>Single-Cell Hypoxia Atlas</h2>
            <p>Mapping oxygen-sensing gene programs across human tissues at single-cell resolution</p>
        </div>

        <div class="context-panel">
            <strong>Research Question:</strong> How do hypoxia-responsive gene programs vary across
            human cell types and tissues? This atlas integrates protein expression data from the
            Human Protein Atlas (v23) and single-cell RNA-seq from CellxGene Census to score
            {n_cell_types}+ cell types across {n_tissues} tissues against six curated gene
            signatures spanning canonical hypoxia response, ROS signaling, altitude adaptation,
            and HIF target regulation.
        </div>

        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-value">{n_tissues}</div>
                <div class="stat-label">Tissues Analyzed</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{n_cell_types}</div>
                <div class="stat-label">Cell Types Scored</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">6</div>
                <div class="stat-label">Gene Sets Mapped</div>
            </div>
            <div class="stat-card stat-accent">
                <div class="stat-value" style="font-size:22px; text-transform:capitalize;">{top_specialist}</div>
                <div class="stat-label">Top Hypoxia Specialist</div>
            </div>
        </div>

        <div class="chart-explain">
            <strong>What this shows:</strong> This heatmap displays z-scored Hallmark Hypoxia gene set activity
            across all cell types (rows) and tissues (columns). Green indicates below-average activity; gold
            indicates above-average. Clustering reveals which cell types have conserved hypoxia programs across tissues.
        </div>
        {fig_html(hero_heatmap, "hero")}

        <div class="jump-grid">
            <button class="jump-btn" onclick="showSection('landscape')">
                <span class="jump-num">2</span>
                <span class="jump-title">Cross-Tissue Landscape</span>
                <span class="jump-desc">Heatmaps, tissue bars, and radar profiles</span>
            </button>
            <button class="jump-btn" onclick="showSection('specialists')">
                <span class="jump-num">3</span>
                <span class="jump-title">Hypoxia Specialists</span>
                <span class="jump-desc">Cell types with consistently high scores</span>
            </button>
            <button class="jump-btn" onclick="showSection('statistics')">
                <span class="jump-num">4</span>
                <span class="jump-title">Statistical Evidence</span>
                <span class="jump-desc">KW tests, effect sizes, post-hoc analysis</span>
            </button>
            <button class="jump-btn" onclick="showSection('hcc')">
                <span class="jump-num">5</span>
                <span class="jump-title">HCC Connection</span>
                <span class="jump-desc">Linking atlas findings to liver cancer</span>
            </button>
            <button class="jump-btn" onclick="showSection('regulatory')">
                <span class="jump-num">6</span>
                <span class="jump-title">Regulatory Network</span>
                <span class="jump-desc">TF activities and pathway inference</span>
            </button>
        </div>
    </section>
    """

    # --- Section 2: Cross-Tissue Landscape ---
    # Build source dropdown options
    source_options = "".join(
        f'<option value="{s}">{s}</option>' for s in available_sources
    )
    gs_options = "".join(
        f'<option value="{gs}">{GS_LABELS.get(gs, gs)}</option>' for gs in available_gene_sets
    )

    # Build all landscape chart divs (hidden by default, JS toggles)
    landscape_divs = []
    for key, html_content in landscape_charts.items():
        landscape_divs.append(
            f'<div id="{key}" class="landscape-chart" style="display:none;">'
            f'<div class="chart-card">{html_content}</div></div>'
        )
    landscape_charts_html = "\n".join(landscape_divs)

    # Gene set descriptions panel
    gs_desc_items = "".join(
        f"<li><strong>{GS_LABELS.get(gs, gs)}:</strong> {GS_DESCRIPTIONS.get(gs, '')}</li>"
        for gs in available_gene_sets
    )

    default_source = available_sources[0] if available_sources else "HPA"
    default_gs = available_gene_sets[0] if available_gene_sets else "hallmark_hypoxia"

    landscape_html = f"""
    <section id="landscape" class="dashboard-section">
        <div class="section-header">
            <h2>Cross-Tissue Landscape</h2>
            <p>Explore hypoxia gene set activity across tissues and cell types</p>
        </div>

        <div class="context-panel">
            <strong>Gene Set Descriptions:</strong>
            <ul style="margin-top:8px; padding-left:18px;">
                {gs_desc_items}
            </ul>
        </div>

        <div class="subtab-bar">
            <button class="subtab-btn active" data-charttype="heatmap"
                    onclick="switchLandscapeTab('heatmap')">Heatmaps</button>
            <button class="subtab-btn" data-charttype="bars"
                    onclick="switchLandscapeTab('bars')">Tissue Bars</button>
            <button class="subtab-btn" data-charttype="radar"
                    onclick="switchLandscapeTab('radar')">Radar Profiles</button>
        </div>

        <div class="chart-explain landscape-explain" id="explain-heatmap">
            <strong>Heatmap:</strong> Rows are cell types, columns are tissues. Color intensity shows z-scored
            gene set activity — green = below average, gold = above average for that cell type. Look for
            horizontal bands (cell types active everywhere) vs vertical bands (tissue-wide activation).
        </div>
        <div class="chart-explain landscape-explain" id="explain-bars" style="display:none;">
            <strong>Tissue Bars:</strong> Each panel shows one tissue. Bars represent the top 15 cell types
            ranked by mean gene set score. Longer bars = higher hypoxia-related activity in that cell type
            within that tissue. Each tissue uses a distinct color for visual differentiation.
        </div>
        <div class="chart-explain landscape-explain" id="explain-radar" style="display:none;">
            <strong>Radar Profiles:</strong> Each polygon represents one cell type's score profile across tissues.
            Wider spread = more tissues with high activity. Overlapping polygons indicate cell types with similar
            tissue profiles.
        </div>

        <div class="filter-bar">
            <label for="landscape-source">Data Source:</label>
            <select id="landscape-source" onchange="updateLandscapeView()">
                {source_options}
            </select>
            <label for="landscape-geneset">Gene Set:</label>
            <select id="landscape-geneset" onchange="updateLandscapeView()">
                {gs_options}
            </select>
        </div>

        {landscape_charts_html}
    </section>

    <script>
    // Show initial landscape chart after DOM is ready
    document.addEventListener('DOMContentLoaded', function() {{
        setTimeout(function() {{
            var initialChart = document.getElementById('lc-heatmap-{default_source}-{default_gs}');
            if (initialChart) initialChart.style.display = 'block';
        }}, 200);
    }});
    </script>
    """

    # --- Section 3: Specialists ---
    # Sub-tabs: Bubble | Table | Comparison | Drilldown
    specialist_subtabs = []
    specialist_contents = []

    # Bubble chart
    bubble_explain = (
        '<div class="chart-explain"><strong>Bubble Chart:</strong> Each bubble is a specialist cell type. '
        'X-axis = number of tissues where it ranks in the top quartile. Y-axis = mean score. '
        'Bubble size = max score in any tissue. Further right + higher = more consistent and stronger '
        'hypoxia activation.</div>'
    )
    specialist_subtabs.append(
        '<button class="subtab-btn active" data-subtab="spec-bubble" '
        'onclick="showSubTab(\'specialists\', \'spec-bubble\')">Bubble Chart</button>'
    )
    specialist_contents.append(
        f'<div id="spec-bubble" class="subtab-content active">{bubble_explain}{fig_html(specialist_bubble, "spec-bub")}</div>'
    )

    # Table
    table_explain = (
        '<div class="chart-explain"><strong>Data Table:</strong> Complete ranked table of all specialist '
        'cell types. Sort by any column to explore different rankings.</div>'
    )
    specialist_subtabs.append(
        '<button class="subtab-btn" data-subtab="spec-table" '
        'onclick="showSubTab(\'specialists\', \'spec-table\')">Data Table</button>'
    )
    specialist_contents.append(
        f'<div id="spec-table" class="subtab-content">{table_explain}{fig_html(specialist_table, "spec-tbl")}</div>'
    )

    # Comparison charts (per source)
    comp_explain = (
        '<div class="chart-explain"><strong>Comparison:</strong> Grouped bars show the top 20 cell types '
        'ranked by average gene set score across all tissues. Each color is a different gene set — compare '
        'which signatures co-activate in the same cell type.</div>'
    )
    for source_name, fig in ct_comparisons.items():
        tab_id = f"spec-comp-{source_name.lower()}"
        specialist_subtabs.append(
            f'<button class="subtab-btn" data-subtab="{tab_id}" '
            f'onclick="showSubTab(\'specialists\', \'{tab_id}\')">Comparison ({source_name})</button>'
        )
        specialist_contents.append(
            f'<div id="{tab_id}" class="subtab-content">{comp_explain}{fig_html(fig, "spec-comp")}</div>'
        )

    # Drilldown charts (per source)
    drill_explain = (
        '<div class="chart-explain"><strong>Drill-Down:</strong> For each of the top 10 cell types, this shows '
        'their score broken down by tissue. Compare how the same cell type activates different gene sets in '
        'different tissue contexts.</div>'
    )
    for source_name, fig in ct_drilldowns.items():
        tab_id = f"spec-drill-{source_name.lower()}"
        specialist_subtabs.append(
            f'<button class="subtab-btn" data-subtab="{tab_id}" '
            f'onclick="showSubTab(\'specialists\', \'{tab_id}\')">Drill-Down ({source_name})</button>'
        )
        specialist_contents.append(
            f'<div id="{tab_id}" class="subtab-content">{drill_explain}{fig_html(fig, "spec-drill")}</div>'
        )

    specialists_html = f"""
    <section id="specialists" class="dashboard-section">
        <div class="section-header">
            <h2>Hypoxia Specialists</h2>
            <p>Cell types with consistently elevated hypoxia gene set scores across multiple tissues</p>
        </div>

        <div class="context-panel">
            <strong>Definition:</strong> A "hypoxia specialist" is a cell type that scores in the
            <strong>top quartile</strong> of its gene set in <strong>three or more tissues</strong>.
            These cell types exhibit robust, tissue-independent activation of oxygen-sensing programs,
            suggesting intrinsic hypoxia-responsive transcriptional wiring rather than tissue-specific
            environmental effects.
        </div>

        <div class="subtab-bar">
            {"".join(specialist_subtabs)}
        </div>
        {"".join(specialist_contents)}
    </section>
    """

    # --- Section 4: Statistics ---
    stats_subtabs = []
    stats_contents = []

    # KW heatmaps
    kw_explain = (
        '<div class="chart-explain"><strong>KW Significance Heatmap:</strong> Each cell shows -log10(p-value) '
        'from a Kruskal-Wallis test across cell types within that tissue/gene set. Darker red = more significant. '
        'Asterisks (*) mark Bonferroni-corrected significance (p &lt; 0.05).</div>'
    )
    kw_content_parts = []
    for source_name, fig in kw_heatmaps.items():
        kw_content_parts.append(fig_html(fig, "kw"))
    kw_combined = "\n".join(kw_content_parts) if kw_content_parts else "<p>No data available.</p>"

    stats_subtabs.append(
        '<button class="subtab-btn active" data-subtab="stat-kw" '
        'onclick="showSubTab(\'statistics\', \'stat-kw\')">KW Significance</button>'
    )
    stats_contents.append(f'<div id="stat-kw" class="subtab-content active">{kw_explain}{kw_combined}</div>')

    # Effect distribution
    effect_explain = (
        '<div class="chart-explain"><strong>Effect Size Distribution:</strong> Stacked bars show how pairwise '
        'cell-type comparisons distribute across effect size categories (Cliff\'s delta). "Large" means '
        'near-complete separation between two cell types\' score distributions.</div>'
    )
    stats_subtabs.append(
        '<button class="subtab-btn" data-subtab="stat-effect" '
        'onclick="showSubTab(\'statistics\', \'stat-effect\')">Effect Sizes</button>'
    )
    stats_contents.append(
        f'<div id="stat-effect" class="subtab-content">{effect_explain}{fig_html(effect_dist, "eff")}</div>'
    )

    # Volcano
    volcano_explain = (
        '<div class="chart-explain"><strong>Volcano Plot:</strong> Each dot is one pairwise comparison from '
        'Dunn\'s post-hoc test. X-axis = z-statistic (magnitude of difference), Y-axis = -log10(p-value) '
        '(statistical significance). Top-left and top-right corners = most significant differences.</div>'
    )
    stats_subtabs.append(
        '<button class="subtab-btn" data-subtab="stat-volcano" '
        'onclick="showSubTab(\'statistics\', \'stat-volcano\')">Volcano Plot</button>'
    )
    stats_contents.append(
        f'<div id="stat-volcano" class="subtab-content">{volcano_explain}{fig_html(volcano, "vol")}</div>'
    )

    statistics_html = f"""
    <section id="statistics" class="dashboard-section">
        <div class="section-header">
            <h2>Statistical Evidence</h2>
            <p>Non-parametric tests quantifying cell-type differences in hypoxia gene set scores</p>
        </div>

        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-value">{kw_sig}/{kw_total}</div>
                <div class="stat-label">KW Tests Significant (Bonferroni)</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{dunns_sig:,}</div>
                <div class="stat-label">Significant Pairwise Comparisons</div>
            </div>
            <div class="stat-card stat-accent">
                <div class="stat-value">{medium_large_pct}%</div>
                <div class="stat-label">Medium or Large Effect Size</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">6</div>
                <div class="stat-label">Gene Sets Tested</div>
            </div>
        </div>

        <div class="context-panel">
            <strong>Why non-parametric tests?</strong> Single-cell gene set scores are often
            non-normally distributed, with heavy tails and zero-inflation. The Kruskal-Wallis
            H-test assesses whether score distributions differ significantly across cell types
            within each tissue, without assuming normality. Dunn's post-hoc test with Bonferroni
            correction identifies specific cell-type pairs driving significant differences. Cliff's
            delta provides a robust, distribution-free effect size: values near 0 indicate overlapping
            distributions (negligible effect), while values near +/-1 indicate near-complete separation
            (large effect). An asterisk (*) on the KW heatmap indicates Bonferroni-corrected significance.
        </div>

        <div class="subtab-bar">
            {"".join(stats_subtabs)}
        </div>
        {"".join(stats_contents)}
    </section>
    """

    # --- Section 5: HCC Connection ---
    hcc_subtabs = []
    hcc_contents = []

    sig_heatmap_explain = (
        '<div class="chart-explain"><strong>Signature Heatmap:</strong> Rows are the 20 HCC signature genes; '
        'columns are the top 25 cell types. Color = expression level (nTPM). Red = high expression. Look for '
        'genes broadly active across cell types (rows with uniform color) vs cell-type-specific genes.</div>'
    )
    hcc_subtabs.append(
        '<button class="subtab-btn active" data-subtab="hcc-sig" '
        'onclick="showSubTab(\'hcc\', \'hcc-sig\')">Signature Heatmap</button>'
    )
    hcc_contents.append(
        f'<div id="hcc-sig" class="subtab-content active">{sig_heatmap_explain}{fig_html(sig_heatmap, "hcc-sig")}</div>'
    )

    coact_explain = (
        '<div class="chart-explain"><strong>Co-Activation Scatter:</strong> Each dot is a cell type. '
        'X-axis = mean ROS signature score, Y-axis = mean altitude signature score. Dashed lines mark medians '
        'defining four quadrants. Top-right quadrant = cell types with high activity in both pathways — '
        'the most HCC-relevant pattern.</div>'
    )
    hcc_subtabs.append(
        '<button class="subtab-btn" data-subtab="hcc-coact" '
        'onclick="showSubTab(\'hcc\', \'hcc-coact\')">ROS-Altitude Co-Activation</button>'
    )
    hcc_contents.append(
        f'<div id="hcc-coact" class="subtab-content">{coact_explain}{fig_html(coact_scatter, "hcc-co")}</div>'
    )

    liver_explain = (
        '<div class="chart-explain"><strong>Liver Cell Types:</strong> Gene set scores for liver cell types '
        'from CellxGene single-cell data. Compare how different liver cells activate each hypoxia-related pathway.</div>'
    )
    hcc_subtabs.append(
        '<button class="subtab-btn" data-subtab="hcc-liver" '
        'onclick="showSubTab(\'hcc\', \'hcc-liver\')">Liver Cell Types</button>'
    )
    hcc_contents.append(
        f'<div id="hcc-liver" class="subtab-content">{liver_explain}{fig_html(liver_bars, "hcc-liv")}</div>'
    )

    now_str = datetime.now().strftime("%d %B %Y, %H:%M")

    # HCC Gene Baselines sub-tab
    if gene_baselines_table is not None:
        baselines_explain = (
            '<div class="chart-explain"><strong>Gene Baselines:</strong> This table shows the baseline expression '
            'of each HCC signature gene across normal tissues. Genes with high baseline expression in many cell types '
            'may be constitutively active, while those with restricted expression are more likely disease-specific.</div>'
        )
        hcc_subtabs.append(
            '<button class="subtab-btn" data-subtab="hcc-baselines" '
            'onclick="showSubTab(\'hcc\', \'hcc-baselines\')">HCC Gene Baselines</button>'
        )
        hcc_contents.append(
            f'<div id="hcc-baselines" class="subtab-content">{baselines_explain}{fig_html(gene_baselines_table, "hcc-bl")}</div>'
        )

    # Liver vs Other Tissues sub-tab
    if liver_comparison is not None:
        liver_comp_explain = (
            '<div class="chart-explain"><strong>Liver vs Other Tissues:</strong> Paired bars comparing '
            'liver expression to other-tissue mean for shared cell types (macrophages, endothelial, fibroblasts, '
            'T-cells). Genes where liver expression exceeds other tissues suggest liver-specific upregulation '
            'that may predispose to HCC-relevant metabolic patterns.</div>'
        )
        hcc_subtabs.append(
            '<button class="subtab-btn" data-subtab="hcc-liver-comp" '
            'onclick="showSubTab(\'hcc\', \'hcc-liver-comp\')">Liver vs Other Tissues</button>'
        )
        hcc_contents.append(
            f'<div id="hcc-liver-comp" class="subtab-content">{liver_comp_explain}{fig_html(liver_comparison, "hcc-lc")}</div>'
        )

    # External Validation sub-tab
    if val_scatter is not None or val_bars is not None:
        val_explain = (
            '<div class="chart-explain"><strong>External Validation:</strong> Gene set scores from an independent '
            'hypoxia perturbation dataset (hypoxia vs normoxia). Positive log2 fold-change confirms that our '
            'gene sets capture genuine hypoxia-responsive programs. The scatter plot correlates atlas specialist '
            'scores with external validation fold-changes.</div>'
        )
        val_content = val_explain
        if val_scatter is not None:
            val_content += fig_html(val_scatter, "val-sc")
        if val_bars is not None:
            val_content += fig_html(val_bars, "val-bar")

        hcc_subtabs.append(
            '<button class="subtab-btn" data-subtab="hcc-validation" '
            'onclick="showSubTab(\'hcc\', \'hcc-validation\')">External Validation</button>'
        )
        hcc_contents.append(
            f'<div id="hcc-validation" class="subtab-content">{val_content}</div>'
        )

    hcc_html = f"""
    <section id="hcc" class="dashboard-section">
        <div class="section-header">
            <h2>HCC Connection</h2>
            <p>Linking atlas-wide hypoxia patterns to the hepatocellular carcinoma microenvironment</p>
        </div>

        <div class="context-panel">
            <strong>From atlas to disease:</strong> Section 3 identified macrophages as the top hypoxia
            specialist — consistently in the top quartile across 14+ tissues. Here we show they also
            co-activate both ROS and altitude-adaptation programs, creating a predisposition for
            HCC-relevant metabolic reprogramming. Hepatocellular carcinoma (HCC) tumours are among the
            most hypoxic solid cancers, with oxygen gradients shaping immune evasion, metabolic
            reprogramming, and therapeutic resistance. The combined HCC signature integrates genes from
            hypoxia, ROS, and metabolic pathways that are co-regulated in the tumour microenvironment.
            By mapping these signatures back to our pan-tissue atlas, we identify which cell types are
            intrinsically primed for HCC-relevant hypoxic programmes and which may acquire these
            programmes only in the liver context. The ROS-altitude co-activation plot reveals four
            quadrants: <strong>High ROS / High Altitude</strong> (top-right) captures cell types with
            dual oxidative-hypoxic stress — the most HCC-relevant pattern; <strong>High ROS / Low
            Altitude</strong> reflects oxidative stress without altitude-adaptation;
            <strong>Low ROS / High Altitude</strong> suggests metabolic adaptation without ROS burden;
            and <strong>Low ROS / Low Altitude</strong> represents baseline activity.
        </div>

        <div class="subtab-bar">
            {"".join(hcc_subtabs)}
        </div>
        {"".join(hcc_contents)}
    </section>
    """

    # --- Section 6: Regulatory Network ---
    reg_subtabs = []
    reg_contents = []

    if reg_tf_heatmap is not None:
        tf_hm_explain = (
            '<div class="chart-explain"><strong>TF Activity Heatmap:</strong> Transcription factor activities '
            'inferred using DoRothEA regulons (confidence A-C) with the ULM method. Red = positive activity '
            '(TF targets are upregulated); blue = negative. Hypoxia-relevant TFs like HIF1A, EPAS1, and NFE2L2 '
            'are highlighted. Cell types with high HIF1A activity are expected to have high hallmark_hypoxia scores.</div>'
        )
        reg_subtabs.append(
            '<button class="subtab-btn active" data-subtab="reg-tf" '
            'onclick="showSubTab(\'regulatory\', \'reg-tf\')">TF Activities</button>'
        )
        reg_contents.append(
            f'<div id="reg-tf" class="subtab-content active">{tf_hm_explain}{fig_html(reg_tf_heatmap, "reg-tf")}</div>'
        )

    if reg_tf_corr is not None:
        corr_explain = (
            '<div class="chart-explain"><strong>TF-Gene Set Correlations:</strong> Spearman rank correlations '
            'between hypoxia-relevant TF activities and gene set scores. A positive correlation between HIF1A '
            'activity and hallmark_hypoxia score validates the biological coherence of our scoring approach. '
            'Cross-correlations reveal which TFs drive which gene programs.</div>'
        )
        tab_class = "" if reg_subtabs else " active"
        content_class = "" if reg_subtabs else " active"
        reg_subtabs.append(
            '<button class="subtab-btn' + tab_class + '" data-subtab="reg-corr" '
            'onclick="showSubTab(\'regulatory\', \'reg-corr\')">TF-Gene Set Correlations</button>'
        )
        reg_contents.append(
            f'<div id="reg-corr" class="subtab-content{content_class}">{corr_explain}{fig_html(reg_tf_corr, "reg-co")}</div>'
        )

    if reg_pathway is not None:
        pw_explain = (
            '<div class="chart-explain"><strong>Pathway Activities:</strong> Pathway activities inferred using '
            'PROGENy pathway models with the MLM method. Pathways like Hypoxia, JAK-STAT, and VEGF are '
            'directly relevant to the tumor microenvironment. Compare which cell types activate which signaling '
            'pathways — convergence of hypoxia and inflammatory pathways in the same cell type suggests '
            'microenvironment-shaping potential.</div>'
        )
        tab_class = "" if reg_subtabs else " active"
        content_class = "" if reg_subtabs else " active"
        reg_subtabs.append(
            '<button class="subtab-btn' + tab_class + '" data-subtab="reg-pw" '
            'onclick="showSubTab(\'regulatory\', \'reg-pw\')">Pathway Activities</button>'
        )
        reg_contents.append(
            f'<div id="reg-pw" class="subtab-content{content_class}">{pw_explain}{fig_html(reg_pathway, "reg-pw")}</div>'
        )

    # Only create section if we have content
    if reg_subtabs:
        regulatory_html = f"""
        <section id="regulatory" class="dashboard-section">
            <div class="section-header">
                <h2>Regulatory Network</h2>
                <p>Transcription factor and pathway activity inference across cell types</p>
            </div>

            <div class="context-panel">
                <strong>Beyond gene sets:</strong> While gene set scoring captures pathway-level activity,
                it does not identify the upstream regulators driving these programs. Using
                <strong>DoRothEA</strong> (curated TF-target regulons) and <strong>PROGENy</strong>
                (pathway-responsive gene footprints), we infer transcription factor and signaling
                pathway activities for each cell type. This reveals whether high hypoxia scores are
                driven by canonical HIF signaling (HIF1A/EPAS1) or alternative regulators (NFE2L2
                for oxidative stress, BACH1 for heme metabolism). The TF-gene set correlation matrix
                validates biological coherence and identifies novel regulatory relationships.
            </div>

            <div class="subtab-bar">
                {"".join(reg_subtabs)}
            </div>
            {"".join(reg_contents)}
        </section>
        """
    else:
        regulatory_html = ""

    # --- Footer ---
    footer_html = f"""
    <footer class="dashboard-footer">
        <strong>Single-Cell Hypoxia Atlas</strong> | Isha Chhikara<br>
        Data sources: Human Protein Atlas v23, CellxGene Census<br>
        Generated on {now_str}
    </footer>
    """

    # --- Full HTML Document ---
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Single-Cell Hypoxia Atlas Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
{get_css()}
</style>
</head>
<body>

<nav class="nav-primary">
    <div class="nav-logo">SC-Hypoxia <span>Atlas</span></div>
    <div class="nav-buttons">
        <button class="nav-btn active" data-section="overview" onclick="showSection('overview')">Overview</button>
        <button class="nav-btn" data-section="landscape" onclick="showSection('landscape')">Cross-Tissue</button>
        <button class="nav-btn" data-section="specialists" onclick="showSection('specialists')">Specialists</button>
        <button class="nav-btn" data-section="statistics" onclick="showSection('statistics')">Statistics</button>
        <button class="nav-btn" data-section="hcc" onclick="showSection('hcc')">HCC Connection</button>
        <button class="nav-btn" data-section="regulatory" onclick="showSection('regulatory')">Regulatory</button>
    </div>
</nav>

<main class="container">
{overview_html}
{landscape_html}
{specialists_html}
{statistics_html}
{hcc_html}
{regulatory_html}
</main>

{footer_html}

<script>
{get_javascript()}
</script>

</body>
</html>"""

    # Write to file
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "dashboard.html")
    with open(out_path, "w") as f:
        f.write(full_html)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"\n  Dashboard saved: {out_path} ({size_mb:.1f} MB)")
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- INTERACTIVE DASHBOARD")
    print("=" * 70)
    print()

    print("Loading data...")
    data = load_scores()
    if not data:
        print("ERROR: No score files found in results/scores/")
        print("       Run upstream scoring scripts first.")
        sys.exit(1)

    specialists_df = load_specialists()
    stats = load_statistics()
    sig_data = load_signature_data()
    reg_data = load_regulatory_data()
    val_data = load_validation_data()

    print("\nBuilding dashboard...")
    out_path = build_dashboard(data, specialists_df, stats, sig_data, INTERACTIVE_DIR,
                               reg_data=reg_data, val_data=val_data)

    # Clean up old individual HTML files
    for f in os.listdir(INTERACTIVE_DIR):
        if f != "dashboard.html" and f.endswith(".html"):
            os.remove(os.path.join(INTERACTIVE_DIR, f))

    print()
    print("=" * 70)
    print("INTERACTIVE DASHBOARD COMPLETE")
    print(f"  Output: {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
