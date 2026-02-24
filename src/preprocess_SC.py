"""
Step 1, Part 1: Structural Connectome Preprocessing (Batch)
=============================================================
Iterates over all subject SC matrices in the structural connectomes
folder, computes node strengths, zeroes the diagonal, and produces
the degree-normalized matrix W' used for weighted communicability.

Formula: W'_ij = W_ij / (sqrt(s_i) * sqrt(s_j))
where s_i = sum of row i of W (node strength), computed AFTER
zeroing the diagonal so self-loops don't inflate strengths.

Expected input folder structure:
    1000BRAINS_Schaefer100/connectomes/structuralConnectomes/0001_1.csv
    1000BRAINS_Schaefer100/connectomes/structuralConnectomes/0002_1.csv
    ...

Outputs (written to outputs/preprocessed_SC/):
    <subject_id>_W_raw.npy          -- original W matrix (100x100)
    <subject_id>_W_normalized.npy   -- normalized W' matrix (100x100)
    <subject_id>_node_strengths.csv -- per-node strength and sqrt(strength)
    preprocessing_summary.csv       -- summary stats for all subjects

Usage:
    python src/preprocess_SC.py
    python src/preprocess_SC.py --sc_dir /custom/path --out_dir /custom/out
"""

import numpy as np
import csv
import sys
import os
import argparse
import glob


# ------------------------------------------------------------------
# CONFIG — all paths resolved relative to the project root,
# defined as the parent of the directory containing this script.
# This means the script works correctly when run as:
#     python src/preprocess_SC.py        (from project root)
#     python preprocess_SC.py            (from inside src/)
# ------------------------------------------------------------------
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

DEFAULT_SC_DIR  = os.path.join(PROJECT_ROOT, "1000BRAINS_Schaefer100", "connectomes", "structuralConnectomes")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "preprocessed_SC")


# ------------------------------------------------------------------
# CORE FUNCTIONS
# ------------------------------------------------------------------

def load_sc_matrix(filepath):
    """Load a 100x100 SC matrix from a comma-separated CSV file."""
    W = np.loadtxt(filepath, delimiter=',')
    if W.shape != (100, 100):
        raise ValueError(f"Expected 100x100 matrix, got {W.shape} in {filepath}")
    if not np.allclose(W, W.T):
        raise ValueError(f"SC matrix is not symmetric: {filepath}")
    return W


def compute_node_strengths(W):
    """
    Compute node strength s_i = sum of row i of W, with diagonal zeroed.
    Self-loops are excluded so they don't inflate inter-regional strengths.

    Returns:
        s : np.ndarray, shape (100,)
    """
    W_no_diag = W.copy()
    np.fill_diagonal(W_no_diag, 0)
    s = W_no_diag.sum(axis=1)
    return s


def normalize_sc_matrix(W, s):
    """
    Compute degree-normalized W' where:
        W'_ij = W_ij / (sqrt(s_i) * sqrt(s_j))

    Diagonal is zeroed before normalization and remains zero in output.
    Handles isolated nodes (s_i = 0) safely by leaving those entries as 0.

    Returns:
        W_norm : np.ndarray, shape (100, 100)
    """
    W_no_diag = W.copy()
    np.fill_diagonal(W_no_diag, 0)

    sqrt_s = np.sqrt(s)
    denom  = np.outer(sqrt_s, sqrt_s)  # denom[i,j] = sqrt(s_i) * sqrt(s_j)

    with np.errstate(invalid='ignore', divide='ignore'):
        W_norm = np.where(denom > 0, W_no_diag / denom, 0.0)

    return W_norm


def preprocess_subject(filepath, out_dir):
    """
    Run full preprocessing pipeline for one subject.
    Returns dict of summary stats.
    """
    subject_id = os.path.splitext(os.path.basename(filepath))[0]

    W      = load_sc_matrix(filepath)
    s      = compute_node_strengths(W)
    W_norm = normalize_sc_matrix(W, s)

    # Save .npy files for fast loading in downstream steps
    np.save(os.path.join(out_dir, f"{subject_id}_W_raw.npy"),        W)
    np.save(os.path.join(out_dir, f"{subject_id}_W_normalized.npy"), W_norm)

    # Save node strengths as CSV for inspection
    sqrt_s = np.sqrt(s)
    with open(os.path.join(out_dir, f"{subject_id}_node_strengths.csv"), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['node_id', 'strength_s_i', 'sqrt_s_i'])
        for i in range(len(s)):
            writer.writerow([i + 1, s[i], round(sqrt_s[i], 6)])

    off_diag = ~np.eye(100, dtype=bool)
    return {
        'subject_id':      subject_id,
        'min_strength':    s.min(),
        'max_strength':    s.max(),
        'mean_strength':   round(s.mean(), 2),
        'min_W_norm':      round(W_norm[off_diag].min(), 6),
        'max_W_norm':      round(W_norm[off_diag].max(), 6),
        'mean_W_norm':     round(W_norm[off_diag].mean(), 6),
        'diagonal_zeroed': np.all(W_norm.diagonal() == 0),
        'symmetric':       np.allclose(W_norm, W_norm.T),
    }


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Preprocess all SC matrices in a folder.')
    parser.add_argument('--sc_dir',  default=DEFAULT_SC_DIR,
                        help='Path to folder containing SC CSV files')
    parser.add_argument('--out_dir', default=DEFAULT_OUT_DIR,
                        help='Output directory')
    args = parser.parse_args()

    sc_dir  = args.sc_dir
    out_dir = args.out_dir

    if not os.path.isdir(sc_dir):
        print(f"ERROR: SC directory not found: {sc_dir}")
        print(f"       The script looked for this path relative to the project root: {PROJECT_ROOT}")
        print(f"       Make sure your folder structure looks like:")
        print(f"         <project_root>/1000BRAINS_Schaefer100/connectomes/structuralConnectomes/")
        sys.exit(1)

    csv_files = sorted(glob.glob(os.path.join(sc_dir, '*.csv')))
    if not csv_files:
        print(f"ERROR: No CSV files found in {sc_dir}")
        sys.exit(1)

    print(f"Found {len(csv_files)} subject(s) in: {sc_dir}")
    print(f"Output directory:                      {out_dir}\n")

    os.makedirs(out_dir, exist_ok=True)

    summary_rows = []
    failed       = []

    for i, filepath in enumerate(csv_files):
        subject_id = os.path.splitext(os.path.basename(filepath))[0]
        print(f"[{i+1}/{len(csv_files)}] {subject_id}...", end=' ', flush=True)
        try:
            stats = preprocess_subject(filepath, out_dir)
            summary_rows.append(stats)
            print(f"done  (strength: {stats['min_strength']:.0f}–{stats['max_strength']:.0f}, "
                  f"W' max: {stats['max_W_norm']:.4f})")
        except Exception as e:
            print(f"FAILED: {e}")
            failed.append((subject_id, str(e)))

    # Write summary CSV
    summary_path = os.path.join(out_dir, 'preprocessing_summary.csv')
    if summary_rows:
        with open(summary_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"\n{'='*50}")
    print(f"Completed: {len(summary_rows)}/{len(csv_files)} subjects")
    if failed:
        print(f"Failed ({len(failed)}):")
        for subj, err in failed:
            print(f"  {subj}: {err}")
    print(f"Summary:  {summary_path}")
    print(f"Outputs:  {out_dir}/")


if __name__ == '__main__':
    main()