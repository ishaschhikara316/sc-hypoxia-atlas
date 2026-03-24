#!/usr/bin/env python3
"""
01_download_data.py
Download data from Human Protein Atlas and CellxGene Census.

HPA: Single-cell type nTPM expression matrix (~50 MB zip)
CellxGene Census: Single-cell RNA-seq for 14 target tissues

Falls back to HPA-only if CellxGene download fails.
"""

import os
import sys
import zipfile
import urllib.request
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import matplotlib
matplotlib.use('Agg')
import warnings
warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HPA_URL = "https://v23.proteinatlas.org/download/rna_single_cell_type_tissue.tsv.zip"
HPA_DIR = os.path.join(BASE, "data", "hpa")
CELLXGENE_DIR = os.path.join(BASE, "data", "cellxgene")

TARGET_TISSUES = [
    "liver", "kidney", "lung", "heart", "brain", "pancreas",
    "colon", "stomach", "skin", "blood", "bone_marrow",
    "breast", "prostate", "bladder",
]


# ---------------------------------------------------------------------------
# HPA Download
# ---------------------------------------------------------------------------

def download_hpa():
    """Download and extract the HPA single-cell nTPM matrix."""
    os.makedirs(HPA_DIR, exist_ok=True)
    zip_path = os.path.join(HPA_DIR, "rna_single_cell_type_tissue.tsv.zip")
    tsv_path = os.path.join(HPA_DIR, "rna_single_cell_type_tissue.tsv")

    if os.path.exists(tsv_path):
        size_mb = os.path.getsize(tsv_path) / (1024 * 1024)
        print(f"[HPA] TSV already exists ({size_mb:.1f} MB), skipping download.")
        return tsv_path

    print(f"[HPA] Downloading from {HPA_URL} ...")
    start = time.time()

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb = downloaded / (1024 * 1024)
            print(f"\r[HPA] Downloaded {mb:.1f} MB ({pct:.0f}%)", end="", flush=True)

    try:
        urllib.request.urlretrieve(HPA_URL, zip_path, reporthook=_progress)
        elapsed = time.time() - start
        print(f"\n[HPA] Download complete in {elapsed:.0f}s.")
    except Exception as e:
        print(f"\n[HPA] ERROR downloading: {e}")
        print("[HPA] Please download manually from:")
        print(f"  {HPA_URL}")
        print(f"  Save to: {zip_path}")
        return None

    # Extract
    print("[HPA] Extracting zip ...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(HPA_DIR)
        print("[HPA] Extraction complete.")
    except Exception as e:
        print(f"[HPA] ERROR extracting: {e}")
        return None

    # Find the TSV file (name may vary slightly)
    for fname in os.listdir(HPA_DIR):
        if fname.endswith(".tsv"):
            tsv_path = os.path.join(HPA_DIR, fname)
            break

    if os.path.exists(tsv_path):
        size_mb = os.path.getsize(tsv_path) / (1024 * 1024)
        print(f"[HPA] Ready: {tsv_path} ({size_mb:.1f} MB)")
    else:
        print("[HPA] WARNING: TSV file not found after extraction.")

    # Clean up zip
    if os.path.exists(zip_path):
        os.remove(zip_path)
        print("[HPA] Removed zip file.")

    return tsv_path


# ---------------------------------------------------------------------------
# CellxGene Census Download
# ---------------------------------------------------------------------------

def download_cellxgene():
    """
    Download single-cell data from CellxGene Discover via REST API.
    Searches for datasets per tissue, downloads .h5ad files directly.

    No cellxgene-census package needed (it doesn't support Python 3.14).
    Falls back gracefully on any failure.
    """
    import json
    import urllib.error

    os.makedirs(CELLXGENE_DIR, exist_ok=True)

    # CellxGene Discover API - collection/dataset search
    API_BASE = "https://api.cellxgene.cziscience.com"

    # Map our tissue names to CellxGene tissue ontology labels
    tissue_mapping = {
        "liver":       "liver",
        "kidney":      "kidney",
        "lung":        "lung",
        "heart":       "heart",
        "brain":       "brain",
        "pancreas":    "pancreas",
        "colon":       "large intestine",
        "stomach":     "stomach",
        "skin":        "skin of body",
        "blood":       "blood",
        "bone_marrow": "bone marrow",
        "breast":      "breast",
        "prostate":    "prostate gland",
        "bladder":     "urinary bladder",
    }

    success_count = 0
    MAX_TOTAL_MB = 3500  # 3.5 GB total budget
    total_downloaded_mb = 0

    # Strategy: use CellxGene Census REST endpoints to download per-tissue
    # datasets as h5ad. We query the datasets endpoint and pick one high-quality
    # dataset per tissue (normal tissue, human, scRNA-seq).

    print("[CellxGene] Querying datasets from CellxGene Discover API ...")

    try:
        # Fetch all datasets
        req = urllib.request.Request(
            f"{API_BASE}/curation/v1/datasets",
            headers={"Accept": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            all_datasets = json.loads(resp.read().decode())
        print(f"[CellxGene] Found {len(all_datasets)} total datasets in catalog.")
    except Exception as e:
        print(f"[CellxGene] ERROR querying API: {e}")
        print("[CellxGene] Proceeding with HPA-only mode.")
        return False

    for tissue_key, tissue_query in tissue_mapping.items():
        out_path = os.path.join(CELLXGENE_DIR, f"{tissue_key}.h5ad")

        if os.path.exists(out_path):
            size_mb = os.path.getsize(out_path) / (1024 * 1024)
            print(f"[CellxGene] {tissue_key}: already downloaded ({size_mb:.1f} MB), skipping.")
            success_count += 1
            total_downloaded_mb += size_mb
            continue

        print(f"[CellxGene] Searching for '{tissue_query}' datasets ...")

        # Filter datasets: human, normal tissue, matching tissue
        candidates = []
        for ds in all_datasets:
            # Check organism
            organisms = [o.get("label", "") for o in ds.get("organism", [])]
            if "Homo sapiens" not in organisms:
                continue

            # Check tissue match
            tissues = [t.get("label", "").lower() for t in ds.get("tissue", [])]
            if not any(tissue_query.lower() in t for t in tissues):
                continue

            # Prefer normal tissue (no disease)
            diseases = [d.get("label", "").lower() for d in ds.get("disease", [])]
            is_normal = any("normal" in d for d in diseases)

            # Check for scRNA-seq assay
            assays = [a.get("label", "").lower() for a in ds.get("assay", [])]
            is_scrna = any("10x" in a or "rna" in a.lower() for a in assays)

            cell_count = ds.get("cell_count", 0) or 0

            # Get h5ad download link
            assets = ds.get("assets", [])
            h5ad_url = None
            for asset in assets:
                if asset.get("filetype") == "H5AD":
                    h5ad_url = asset.get("url")
                    break

            if h5ad_url and cell_count > 0:
                candidates.append({
                    "id": ds.get("dataset_id"),
                    "title": ds.get("title", "untitled"),
                    "cell_count": cell_count,
                    "is_normal": is_normal,
                    "is_scrna": is_scrna,
                    "url": h5ad_url,
                })

        if not candidates:
            print(f"[CellxGene] {tissue_key}: no suitable datasets found, skipping.")
            continue

        # Filter to manageable size: 1K-10K cells (keeps files ~50-200 MB)
        candidates = [c for c in candidates if 1000 <= c["cell_count"] <= 10000]
        if not candidates:
            print(f"[CellxGene] {tissue_key}: no datasets in 1K-10K cell range, skipping.")
            continue

        # Sort: prefer normal + scRNA-seq + smallest viable dataset
        candidates.sort(key=lambda x: (x["is_normal"], x["is_scrna"],
                                       -x["cell_count"]),
                        reverse=True)
        best = candidates[0]
        print(f"[CellxGene] {tissue_key}: selected '{best['title'][:60]}...' "
              f"({best['cell_count']:,} cells)")

        # Download h5ad
        try:
            def _progress(block_num, block_size, total_size):
                downloaded = block_num * block_size
                if total_size > 0:
                    pct = min(100, downloaded * 100 / total_size)
                    mb = downloaded / (1024 * 1024)
                    print(f"\r[CellxGene] {tissue_key}: {mb:.1f} MB ({pct:.0f}%)",
                          end="", flush=True)

            urllib.request.urlretrieve(best["url"], out_path, reporthook=_progress)
            size_mb = os.path.getsize(out_path) / (1024 * 1024)
            print(f"\n[CellxGene] {tissue_key}: saved ({size_mb:.1f} MB)")

            # Guard: delete if file too large (>500 MB)
            if size_mb > 500:
                print(f"[CellxGene] {tissue_key}: file too large ({size_mb:.0f} MB > 500 MB), removing.")
                os.remove(out_path)
                continue

            success_count += 1
            total_downloaded_mb += size_mb
            if total_downloaded_mb >= MAX_TOTAL_MB:
                print(f"[CellxGene] Budget reached ({total_downloaded_mb:.0f} MB). Stopping.")
                break
        except Exception as e:
            print(f"\n[CellxGene] {tissue_key}: download FAILED - {e}")
            if os.path.exists(out_path):
                os.remove(out_path)
            continue

    print(f"[CellxGene] Downloaded {success_count}/{len(tissue_mapping)} tissues.")
    return success_count > 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("SINGLE-CELL HYPOXIA ATLAS -- DATA DOWNLOAD")
    print("=" * 70)
    print()

    # Step 1: HPA
    print("-" * 40)
    print("Step 1: Human Protein Atlas")
    print("-" * 40)
    hpa_path = download_hpa()
    if hpa_path:
        print(f"[HPA] SUCCESS: {hpa_path}")
    else:
        print("[HPA] FAILED: HPA data is required. Please download manually.")
        sys.exit(1)
    print()

    # Step 2: CellxGene Census
    print("-" * 40)
    print("Step 2: CellxGene Census")
    print("-" * 40)
    cellxgene_ok = download_cellxgene()
    if cellxgene_ok:
        print("[CellxGene] SUCCESS")
    else:
        print("[CellxGene] SKIPPED or FAILED -- will use HPA-only mode.")
    print()

    # Summary
    print("=" * 70)
    print("DATA DOWNLOAD COMPLETE")
    print(f"  HPA:      {'OK' if hpa_path else 'MISSING'}")
    print(f"  CellxGene: {'OK' if cellxgene_ok else 'HPA-only mode'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
