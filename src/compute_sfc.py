"""
compute_sfc.py
==============
Compute Structure-Function Coupling (SFC) for each subject and each
communication model by correlating model-simulated FC with empirical FC.

For each subject:
  1. Load empirical FC  (100x100 CSV, comma-separated, no header)
  2. Threshold negative FC values to zero
  3. Extract upper triangle (k=1)
  4. For each model output (100x100 .npy matrix):
       - Extract upper triangle
       - Compute Pearson r vs empirical FC upper triangle
  5. Write one SFC value per subject per model to results CSV

Outputs
-------
outputs/sfc/sfc_results.csv   -- one row per subject, columns per model

Usage
-----
python compute_sfc.py [--data_dir DATA_DIR] [--output_dir OUTPUT_DIR]
                      [--backbone BACKBONE_TAG]

Defaults:
  data_dir    = 1000BRAINS_Schaefer100
  output_dir  = outputs
  backbone    = fixed_41_78_95   (for Model D / subnet communicability)
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from pathlib import Path


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_fc(path):
    """Load empirical FC matrix from CSV (100x100, comma-separated, no header)."""
    return np.loadtxt(path, delimiter=",")


def threshold_fc(fc):
    """Set all negative FC values to zero (positive-FC thresholding)."""
    fc = fc.copy()
    fc[fc < 0] = 0.0
    return fc


def upper_triangle(matrix):
    """Return the upper triangle (k=1) as a 1-D array."""
    idx = np.triu_indices_from(matrix, k=1)
    return matrix[idx]


def compute_pearson(a, b):
    """Pearson r between two 1-D arrays. Returns NaN on error."""
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    r, _ = pearsonr(a, b)
    return float(r)


# ---------------------------------------------------------------------------
# model loaders
# ---------------------------------------------------------------------------

def load_model_A(outputs_dir, subject_id):
    """Model A: Weighted communicability"""
    path = os.path.join(outputs_dir, "communicability", f"{subject_id}_communicability.npy")
    return np.load(path) if os.path.exists(path) else None


def load_model_B(outputs_dir, subject_id):
    """Model B: Direct (SC with diagonal zeroed)"""
    path = os.path.join(outputs_dir, "direct_communication", f"{subject_id}_direct.npy")
    return np.load(path) if os.path.exists(path) else None


def load_model_C(outputs_dir, subject_id):
    """Model C: Shortest path"""
    path = os.path.join(outputs_dir, "shortest_path", f"{subject_id}_shortest_path.npy")
    return np.load(path) if os.path.exists(path) else None


def load_model_D(outputs_dir, subject_id, backbone):
    """Model D: Subnet communicability"""
    path = os.path.join(
        outputs_dir, "subnet_communicability",
        f"{subject_id}_{backbone}_comm.npy"
    )
    return np.load(path) if os.path.exists(path) else None


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compute SFC for all models")
    parser.add_argument("--data_dir",   default="1000BRAINS_Schaefer100")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--backbone",   default="fixed_41_78_95")
    args = parser.parse_args()

    fc_dir  = os.path.join(args.data_dir, "connectomes", "functionalConnectomes")
    sfc_dir = os.path.join(args.output_dir, "sfc")
    os.makedirs(sfc_dir, exist_ok=True)

    fc_files = sorted(Path(fc_dir).glob("*.csv"))
    if not fc_files:
        print(f"ERROR: No FC files found in {fc_dir}")
        return

    print(f"Found {len(fc_files)} FC files")

    models = {
        "model_A_communicability":          lambda sid: load_model_A(args.output_dir, sid),
        "model_B_direct":                   lambda sid: load_model_B(args.output_dir, sid),
        "model_C_shortest_path":            lambda sid: load_model_C(args.output_dir, sid),
        f"model_D_subnet_{args.backbone}":  lambda sid: load_model_D(args.output_dir, sid, args.backbone),
    }

    records = []

    for fc_path in fc_files:
        subject_id = fc_path.stem
        record = {"subject_id": subject_id}

        try:
            fc_emp = load_fc(str(fc_path))
        except Exception as e:
            print(f"  [WARN] Could not load FC for {subject_id}: {e}")
            for col in models:
                record[col] = np.nan
            records.append(record)
            continue

        fc_vec = upper_triangle(threshold_fc(fc_emp))

        missing = []
        for model_name, loader in models.items():
            sim_mat = loader(subject_id)
            if sim_mat is None:
                record[model_name] = np.nan
                missing.append(model_name)
            else:
                record[model_name] = compute_pearson(upper_triangle(sim_mat), fc_vec)

        if missing:
            print(f"  [WARN] {subject_id}: missing {missing}")

        records.append(record)

    df = pd.DataFrame(records)
    out_path = os.path.join(sfc_dir, "sfc_results.csv")
    df.to_csv(out_path, index=False, float_format="%.6f")

    print(f"\n{'='*60}")
    print(f"SFC results saved to: {out_path}")
    print(f"Subjects processed:   {len(df)}")
    print(f"\nMean SFC per model:")
    for col in models:
        if col in df.columns:
            valid = df[col].dropna()
            print(f"  {col:<45} mean r = {valid.mean():.4f}  (n={len(valid)})")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()