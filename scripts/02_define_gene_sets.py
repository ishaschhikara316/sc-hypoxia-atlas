#!/usr/bin/env python3
"""
02_define_gene_sets.py
Define and save all gene sets used in the hypoxia atlas.

Gene sets:
  1. MSigDB Hallmark HYPOXIA (~200 genes)
  2. Altitude-related genes (114 curated from literature)
  3. ROS signature genes (11 from HCC paper)
  4. Altitude signature genes (9 from HCC paper)
  5. HIF target genes (~50 key targets)

All saved as JSON in data/gene_sets/.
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

GENE_SETS_DIR = os.path.join(BASE, "data", "gene_sets")


# ---------------------------------------------------------------------------
# 1. MSigDB Hallmark HYPOXIA
# ---------------------------------------------------------------------------

HALLMARK_HYPOXIA = [
    "PGK1", "PDK1", "GBE1", "PFKL", "ALDOA", "ENO2", "LDHA", "GAPDH",
    "TPI1", "PGAM1", "ENO1", "GPI", "PFKFB3", "PKM", "HK1", "HK2",
    "PFKP", "BHLHE40", "BNIP3", "BNIP3L", "NDRG1", "P4HA1", "P4HA2",
    "PLOD1", "PLOD2", "LOX", "SLC2A1", "SLC2A3", "VEGFA", "ADM",
    "ANGPTL4", "SLC16A3", "CA9", "EGLN1", "EGLN3", "FLT1", "KDM3A",
    "MXI1", "DDIT4", "CITED2", "ETS1", "HMOX1", "EDN1", "SERPINE1",
    "TGFB3", "TGFA", "IGFBP1", "IGFBP3", "ERO1A", "ERRFI1", "IDS",
    "GYS1", "PGAM2", "AK4", "ALDOC", "AMPD3", "ANG", "ANKZF1",
    "ANXA2", "B3GALT6", "B4GALNT2", "BCL2", "BGN", "BIK", "BCAN",
    "BTG1", "CA12", "CASP6", "CAV1", "CCNG2", "CDKN1A", "CDKN1B",
    "CHST2", "CHST3", "CLIP4", "COL5A1", "COPRS", "CP", "CREBBP",
    "CSRP2", "CXCR4", "CYR61", "DCAF6", "DTNA", "DUSP1", "EDN2",
    "EFNA1", "EFNA3", "EGR1", "EIF4EBP1", "ENO3", "EPO", "F3",
    "FAM162A", "FOS", "FOSL2", "GAA", "GALK1", "GCK", "GFPT2",
    "GPC1", "GPC3", "GPC4", "HEXA", "HIF1A", "HIKESHI", "HILPDA",
    "HK3", "HOXB9", "HS3ST1", "HSPA5", "IER3", "IGFBP2", "IL6",
    "ILVBL", "INSIG2", "ISG20", "JMJD6", "JUN", "KDM5B", "KIF5A",
    "KLF6", "KLF7", "LALBA", "LARGE1", "LDHC", "LOXL2", "MAFF",
    "MAP3K1", "MIF", "MT1E", "MT2A", "MUC1", "MXD1", "NADK",
    "NAGK", "NDST1", "NDST2", "NFIL3", "NR3C1", "NUPR1", "OSMR",
    "PAM", "PCK1", "PDGFB", "PDK3", "PFKFB4", "PGF", "PGM1",
    "PGM2", "PIGA", "PIM1", "PKLR", "PLAC8", "PLAUR", "PLIN2",
    "PNRC1", "PPARGC1A", "PPFIA4", "PPP1R15A", "PPP1R3C", "PRDX5",
    "PRKCDBP", "PROK2", "PTRF", "PYGM", "RBPJ", "RORA", "RRAGD",
    "S100A4", "SAP30", "SCARB1", "SDC2", "SDC3", "SDC4", "SELENBP1",
    "SIAH2", "SLC25A1", "SLC37A4", "SLC6A6", "SLC8A3", "SOCS3",
    "SOD2", "SRD5A3", "STC1", "STC2", "STBD1", "SULT2B1",
    "TES", "TFRC", "TGFBI", "TIPARP", "TMEM45A", "TPBG", "TPD52",
    "TXN", "TXNIP", "UGP2", "UPP1", "VDAC1", "VEGFB", "VHL",
    "VLDLR", "WISP2", "WSB1", "XPNPEP1", "ZFP36", "ZNF292",
]


# ---------------------------------------------------------------------------
# 2. Altitude-related genes (114 curated)
# ---------------------------------------------------------------------------

ALTITUDE_GENES = [
    # HIF pathway core
    "HIF1A", "EPAS1", "HIF3A", "ARNT", "VHL", "PHD2", "EGLN1", "EGLN2",
    "EGLN3", "HIF1AN", "EP300", "CREBBP",
    # EPO signaling
    "EPO", "EPOR", "JAK2", "STAT5A", "STAT5B", "SHP1", "SOCS1", "SOCS3",
    # Glycolysis shift
    "HK1", "HK2", "HK3", "GPI", "PFKL", "PFKM", "PFKP", "ALDOA",
    "ALDOB", "ALDOC", "TPI1", "GAPDH", "PGK1", "PGAM1", "PGAM2",
    "ENO1", "ENO2", "ENO3", "PKM", "PKLR", "LDHA", "LDHB", "LDHC",
    "PDK1", "PDK2", "PDK3", "PDK4",
    # Hemoglobin and iron
    "HBA1", "HBA2", "HBB", "HBG1", "HBG2", "HBD", "HBE1", "HBZ",
    "TFRC", "TF", "SLC40A1", "HAMP", "FTH1", "FTL",
    # VEGF and angiogenesis
    "VEGFA", "VEGFB", "VEGFC", "FLT1", "KDR", "FLT4", "PGF",
    "ANGPT1", "ANGPT2", "TEK", "NOS3", "EDN1",
    # Oxidative stress and antioxidant
    "SOD1", "SOD2", "SOD3", "CAT", "GPX1", "GPX4", "PRDX1", "PRDX5",
    "TXN", "TXNRD1", "HMOX1", "NQO1", "NFE2L2",
    # Metabolic adaptation
    "SLC2A1", "SLC2A3", "CA9", "CA12", "SLC16A3", "MCT1",
    "BNIP3", "BNIP3L",
    # Pulmonary response
    "NOS2", "BMPR2", "KCNK3", "KCNA5",
    # Altitude study genes from HCC paper
    "GRB2", "SENP1", "CDC42", "GC", "AEBP2", "MAFG",
    # Additional HIF targets
    "ADM", "NDRG1", "SERPINE1", "MIF", "CXCR4", "LOX",
]

# De-duplicate
ALTITUDE_GENES = sorted(set(ALTITUDE_GENES))


# ---------------------------------------------------------------------------
# 3. ROS Signature (11 genes from HCC paper)
# ---------------------------------------------------------------------------

ROS_SIGNATURE = [
    "TXNRD1", "MAFG", "G6PD", "SQSTM1", "SLC7A11", "GSR",
    "NCF2", "MSRA", "HMOX1", "GLRX2", "BACH1",
]


# ---------------------------------------------------------------------------
# 4. Altitude Signature (9 genes from HCC paper)
# ---------------------------------------------------------------------------

ALTITUDE_SIGNATURE = [
    "LDHA", "GRB2", "HK2", "SENP1", "CDC42", "GC", "EPO", "AEBP2", "HMOX1",
]


# ---------------------------------------------------------------------------
# 5. HIF Target Genes (~50 key targets)
# ---------------------------------------------------------------------------

HIF_TARGETS = [
    # Direct HIF1A transcriptional targets
    "VEGFA", "EPO", "SLC2A1", "SLC2A3", "LDHA", "PDK1", "PGK1",
    "HK2", "PFKFB3", "ENO1", "ALDOA", "GAPDH", "CA9", "BNIP3",
    "BNIP3L", "NDRG1", "ADM", "LOX", "LOXL2", "P4HA1", "P4HA2",
    "PLOD1", "PLOD2", "SERPINE1", "ANGPTL4", "EGLN1", "EGLN3",
    "EDN1", "NOS2", "HMOX1", "TFRC", "CXCR4", "MIF", "SLC16A3",
    "GPI", "PGAM1", "TPI1", "PKM", "PFKL", "FLT1", "PGF",
    "DDIT4", "CITED2", "BHLHE40", "IGFBP1", "IGFBP3", "STC1",
    "STC2", "ERO1A", "MXI1",
]


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- GENE SET DEFINITIONS")
    print("=" * 70)
    print()

    os.makedirs(GENE_SETS_DIR, exist_ok=True)

    gene_sets = {
        "hallmark_hypoxia": sorted(set(HALLMARK_HYPOXIA)),
        "altitude_genes_114": sorted(set(ALTITUDE_GENES)),
        "ros_signature": ROS_SIGNATURE,
        "altitude_signature": ALTITUDE_SIGNATURE,
        "hif_targets": sorted(set(HIF_TARGETS)),
    }

    # Combined signature (union of ROS + altitude)
    combined = sorted(set(ROS_SIGNATURE + ALTITUDE_SIGNATURE))
    gene_sets["combined_hcc_signature"] = combined

    for name, genes in gene_sets.items():
        path = os.path.join(GENE_SETS_DIR, f"{name}.json")
        with open(path, "w") as f:
            json.dump(genes, f, indent=2)
        print(f"  {name}: {len(genes)} genes -> {path}")

    # Save a master file with all gene sets
    master_path = os.path.join(GENE_SETS_DIR, "all_gene_sets.json")
    with open(master_path, "w") as f:
        json.dump(gene_sets, f, indent=2)
    print(f"\n  Master file: {master_path}")

    # Summary
    print()
    print("Gene set summary:")
    print(f"  Hallmark Hypoxia:     {len(gene_sets['hallmark_hypoxia'])} genes")
    print(f"  Altitude (114):       {len(gene_sets['altitude_genes_114'])} genes")
    print(f"  ROS signature:        {len(gene_sets['ros_signature'])} genes")
    print(f"  Altitude signature:   {len(gene_sets['altitude_signature'])} genes")
    print(f"  HIF targets:          {len(gene_sets['hif_targets'])} genes")
    print(f"  Combined HCC sig:     {len(gene_sets['combined_hcc_signature'])} genes")

    # Overlap analysis
    print()
    print("Overlap analysis:")
    ros_set = set(ROS_SIGNATURE)
    alt_set = set(ALTITUDE_SIGNATURE)
    overlap = ros_set & alt_set
    print(f"  ROS ∩ Altitude signature: {overlap} ({len(overlap)} genes)")

    hallmark_set = set(HALLMARK_HYPOXIA)
    sig_in_hallmark = (ros_set | alt_set) & hallmark_set
    print(f"  HCC signatures in Hallmark Hypoxia: {sig_in_hallmark} ({len(sig_in_hallmark)} genes)")

    print()
    print("DONE")


if __name__ == "__main__":
    main()
