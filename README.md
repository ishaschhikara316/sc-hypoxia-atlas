# Single-Cell Hypoxia Atlas

A systematic atlas of hypoxia transcriptional programs across human tissues at single-cell resolution. This project leverages the Human Protein Atlas (HPA) single-cell RNA-seq data and CellxGene Census to map hypoxia pathway activity across 14 human tissues and dozens of cell types.

This work extends findings from two hepatocellular carcinoma (HCC) studies that identified hypoxia and oxidative stress gene signatures, asking: **where else in the human body are these programs active, and which cell types are hypoxia specialists?**

## Key Findings

1. **Macrophages are the top hypoxia specialists** -- consistently in the top quartile across all 14 tissues analyzed, with the highest mean Hallmark Hypoxia score (169.1 nTPM) among all cell types
2. **54 of 184 Kruskal-Wallis tests** (29.3%) show significant between-cell-type variation in hypoxia scores within tissues, confirming that hypoxia transcriptional programs are cell-type-specific, not tissue-wide
3. **1,821 of 4,062 pairwise comparisons** (44.8%) are significant after Bonferroni correction (Dunn's post-hoc), with the majority showing medium-to-large Cliff's delta effect sizes
4. **ROS and altitude signatures show co-activation** in immune and epithelial lineages, with macrophages, neutrophils, and Langerhans cells occupying the high-ROS/high-altitude quadrant
5. **20 HCC signature genes are constitutively active** in normal-tissue cell types (hepatocytes, syncytiotrophoblasts, neutrophils), suggesting these pathways are co-opted rather than de novo activated in HCC

## Interactive Dashboard

The project generates a self-contained interactive HTML dashboard with 5 narrative sections:

1. **Overview** -- Summary statistics and hero heatmap
2. **Cross-Tissue Landscape** -- Heatmaps, tissue bars, and radar profiles with data source / gene set selectors
3. **Hypoxia Specialists** -- Bubble chart, ranked table, and cell type comparisons
4. **Statistical Evidence** -- KW significance heatmap, effect size distributions, volcano plot
5. **HCC Connection** -- Signature gene heatmap, ROS-altitude co-activation, liver cell type analysis

**To view the dashboard:**
```bash
open results/figures/interactive/dashboard.html    # macOS
xdg-open results/figures/interactive/dashboard.html # Linux
```

## Graphical Abstract

```
                        SC-HYPOXIA ATLAS PIPELINE
    ┌─────────────┐    ┌──────────────┐    ┌─────────────────┐
    │  HPA v23    │    │  CellxGene   │    │  Gene Sets (5)  │
    │  nTPM data  │    │  Census      │    │  Hallmark, ROS, │
    │  14 tissues │    │  single-cell │    │  Altitude, HIF, │
    └──────┬──────┘    └──────┬───────┘    │  Combined HCC   │
           │                  │            └────────┬────────┘
           ▼                  ▼                     │
    ┌──────────────────────────────────────────────┐│
    │         Gene Set Scoring (AUCell /            ││
    │         scanpy score_genes)                   │◄┘
    └──────────────────┬───────────────────────────┘
                       │
           ┌───────────┼───────────────┐
           ▼           ▼               ▼
    ┌────────────┐ ┌──────────┐ ┌────────────────┐
    │ Cross-     │ │ Hypoxia  │ │  Statistical   │
    │ Tissue     │ │ Special- │ │  Testing       │
    │ Analysis   │ │ ists     │ │  KW + Dunn's   │
    └─────┬──────┘ └────┬─────┘ │  + Cliff's δ   │
          │             │       └───────┬────────┘
          ▼             ▼               ▼
    ┌──────────────────────────────────────────────┐
    │          Liver Deep Dive +                    │
    │          Signature Integration                │
    │          (HCC Connection)                     │
    └──────────────────┬───────────────────────────┘
                       │
                       ▼
    ┌──────────────────────────────────────────────┐
    │       Interactive Dashboard (5 sections)      │
    │       results/figures/interactive/             │
    │       dashboard.html                          │
    └──────────────────────────────────────────────┘
```

## Connection to HCC Signature Work

Two prior studies identified 20 signature genes from HCC contexts:

**ROS Signature (11 genes):** TXNRD1, MAFG, G6PD, SQSTM1, SLC7A11, GSR, NCF2, MSRA, HMOX1, GLRX2, BACH1

**Altitude Signature (9 genes):** LDHA, GRB2, HK2, SENP1, CDC42, GC, EPO, AEBP2, HMOX1

This atlas maps these signatures across normal human tissues to understand their baseline activity patterns and identify cell types where these programs are constitutively active -- providing context for why certain HCC subtypes may co-opt these pathways.

## Data Sources

| Source | Description | Size | URL |
|--------|-------------|------|-----|
| Human Protein Atlas v23 | Single-cell type nTPM expression | ~50 MB | https://v23.proteinatlas.org/ |
| CellxGene Census | Single-cell RNA-seq atlas | Variable | https://chanzuckerberg.github.io/cellxgene-census/ |
| MSigDB Hallmark | HYPOXIA gene set (~200 genes) | - | https://www.gsea-msigdb.org/ |

## Methods

1. **Data acquisition**: HPA nTPM matrix + CellxGene Census single-cell data for 14 tissues. HPA provides population-level cell type averages (nTPM); CellxGene provides per-cell resolution for finer-grained scoring.

2. **Gene set definition**: 5 curated gene sets -- Hallmark Hypoxia (~200 canonical hypoxia response genes from MSigDB), altitude-related genes (114 genes from high-altitude adaptation studies), HIF targets (direct HIF-1/2 transcriptional targets), and the 20 HCC-derived signatures (11 ROS + 9 altitude). Gene sets stored as JSON in `data/gene_sets/`.

3. **Gene set scoring**: AUCell (rank-based, threshold-free) for CellxGene single-cell data; mean nTPM of gene set members for HPA aggregate data. AUCell was chosen for single-cell data because it is robust to dropout and does not require normalization assumptions.

4. **Cross-tissue analysis**: Hierarchical clustering (Ward's method, Euclidean distance) of cell type x tissue hypoxia score matrices to identify conserved vs. tissue-specific programs.

5. **Specialist identification**: A cell type is classified as a "hypoxia specialist" if it ranks in the **top quartile** of hypoxia scores within a tissue, in **3 or more tissues**. This threshold balances sensitivity (catching genuinely high-scoring types) with specificity (excluding types that are high in only one context).

6. **Statistical testing**: Kruskal-Wallis tests (non-parametric, appropriate for non-normal score distributions) across cell types within each tissue, followed by Dunn's post-hoc with Bonferroni correction. Cliff's delta quantifies effect sizes without distributional assumptions. Non-parametric tests were chosen because gene set score distributions are typically right-skewed and heteroscedastic.

7. **Liver deep dive**: Focused analysis of liver cell types connecting the atlas-wide findings to the HCC microenvironment, integrating expression of the 20 signature genes with cell-type-resolved hypoxia scores.

## How to Run

```bash
# 1. Create environment
conda create -n sc-hypoxia python=3.10 -y
conda activate sc-hypoxia

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run full pipeline (scripts are numbered and should run in order)
python scripts/01_download_data.py
python scripts/02_define_gene_sets.py
python scripts/03_process_hpa_data.py
python scripts/04_process_cellxgene.py
python scripts/05_gene_set_scoring.py
python scripts/06_cross_tissue_analysis.py
python scripts/07_hypoxia_specialists.py
python scripts/08_liver_deep_dive.py
python scripts/09_statistical_tests.py
python scripts/10_interactive_viz.py
python scripts/11_signature_integration.py
```

**Expected runtime**: ~15-30 minutes for the full pipeline (CellxGene download is the bottleneck). Steps 01-04 require internet access; steps 05-11 run offline on downloaded data.

**Environment export** (for exact reproducibility):
```bash
pip freeze > requirements_frozen.txt
```

## Expected Outputs

### Figures (`results/figures/`)
- `cross_tissue_heatmap.png` -- Hero clustermap of hypoxia scores across all tissues and cell types
- `hypoxia_specialists.png` -- Ranked visualization of specialist cell types
- `liver_deep_dive.png` -- Liver cell type hypoxia profiles
- `signature_integration.png` -- 20 HCC signature genes mapped across the atlas
- `interactive/dashboard.html` -- Self-contained interactive dashboard (5 sections, ~1 MB)

### Tables (`results/tables/`)
- `hypoxia_specialists.csv` -- Top-ranked specialist cell types with tissue coverage
- `kruskal_wallis_results.csv` -- KW test results for each tissue x gene set
- `cliffs_delta_results.csv` -- Effect sizes for all pairwise cell type comparisons
- `dunns_significant_pairs.csv` -- Significant Dunn's post-hoc pairs
- `statistical_tests_summary.csv` -- Summary counts of significant tests
- `signature_integration_top.csv` -- 20 HCC genes x top 25 cell types expression matrix
- `ros_altitude_coactivation.csv` -- ROS vs altitude mean scores per cell type
- `liver_cellxgene_scores.csv` -- Liver cell type gene set scores

### Scores (`results/scores/`)
- `hpa_scores.csv` -- Gene set scores from HPA data (cell type averages)
- `cellxgene_scores.csv` -- Per-cell gene set scores from CellxGene

## Project Structure

```
sc-hypoxia-atlas/
├── scripts/
│   ├── 01_download_data.py        # Fetch HPA + CellxGene data
│   ├── 02_define_gene_sets.py     # Curate 5 gene set JSONs
│   ├── 03_process_hpa_data.py     # Process HPA nTPM matrix
│   ├── 04_process_cellxgene.py    # Query CellxGene Census
│   ├── 05_gene_set_scoring.py     # AUCell / mean nTPM scoring
│   ├── 06_cross_tissue_analysis.py# Clustering + heatmaps
│   ├── 07_hypoxia_specialists.py  # Identify specialist cell types
│   ├── 08_liver_deep_dive.py      # HCC-focused liver analysis
│   ├── 09_statistical_tests.py    # KW, Dunn's, Cliff's delta
│   ├── 10_interactive_viz.py      # Interactive HTML dashboard
│   └── 11_signature_integration.py# Map 20 HCC genes across atlas
├── data/
│   ├── hpa/                       # Downloaded HPA data
│   ├── cellxgene/                 # Downloaded CellxGene data
│   └── gene_sets/                 # Curated gene set JSONs
├── results/
│   ├── figures/
│   │   ├── interactive/           # dashboard.html
│   │   └── *.png                  # Static figures
│   ├── tables/                    # CSV result tables
│   └── scores/                    # Per-cell / per-type scores
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Cite

If you use this atlas or its findings, please cite:

> Chhikara, I. (2025). Single-Cell Hypoxia Atlas: Mapping hypoxia transcriptional programs across human tissues at single-cell resolution. GitHub repository.

Related repositories:
- [hcc-ros-signature](../hcc-ros-signature) -- ROS signature derivation from HCC data
- [hcc-altitude-signature](../hcc-altitude-signature) -- Altitude adaptation signature in HCC

## License

Research use only. Data subject to HPA and CellxGene usage terms.
