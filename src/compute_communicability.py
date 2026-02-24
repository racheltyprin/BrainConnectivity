"""
Step 2, Model A: Weighted Communicability
==========================================
For each subject, computes the weighted communicability matrix as the
matrix exponential of the normalized SC matrix W'.

Formula:
    Comm = expm(W')
    where W'_ij = W_ij / (sqrt(s_i) * sqrt(s_j))  [produced by preprocess_SC.py]

The (i,j) entry of expm(W') sums contributions from all walks between
regions i and j, scaled by 1/k! for walks of length k — capturing
diffusive communication through all possible pathways in parallel.

The diagonal is set to zero before saving, as self-communicability
is not meaningful for structure-function coupling.

Inputs  (from outputs/preprocessed_SC/):
    <subject_id>_W_normalized.npy

Outputs (written to outputs/communicability/):
    <subject_id>_communicability.npy  -- full 100x100 communicability matrix
    communicability_summary.csv       -- summary stats across all subjects

Usage:
    python src/compute_communicability.py
    python src/compute_communicability.py --in_dir outputs/preprocessed_SC --out_dir outputs/communicability
"""

import numpy as np
from scipy.linalg import expm
import csv
import os
import sys
import argparse
import glob


# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

DEFAULT_IN_DIR  = os.path.join(PROJECT_ROOT, "outputs", "preprocessed_SC")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "communicability")


# ------------------------------------------------------------------
# CORE FUNCTION
# ------------------------------------------------------------------

def compute_communicability(W_norm):
    """
    Compute weighted communicability as the matrix exponential of W'.

    Comm_ij = [expm(W')]_ij
            = sum_{k=0}^{inf} (1/k!) * [W'^k]_ij

    The diagonal is zeroed after computation — self-communicability
    is excluded when correlating with functional connectivity.

    Parameters:
        W_norm : np.ndarray, shape (100, 100)
            Degree-normalized SC matrix with zeroed diagonal.

    Returns:
        Comm : np.ndarray, shape (100, 100)
            Communicability matrix with zeroed diagonal.
    """
    Comm = expm(W_norm)
    np.fill_diagonal(Comm, 0)
    return Comm


def process_subject(subject_id, in_dir, out_dir):
    """Load W_norm, compute communicability, save output. Returns summary stats."""
    norm_path = os.path.join(in_dir, f"{subject_id}_W_normalized.npy")
    W_norm = np.load(norm_path)

    Comm = compute_communicability(W_norm)

    np.save(os.path.join(out_dir, f"{subject_id}_communicability.npy"), Comm)

    off_diag = ~np.eye(100, dtype=bool)
    return {
        'subject_id':  subject_id,
        'min':         round(Comm[off_diag].min(), 6),
        'max':         round(Comm[off_diag].max(), 6),
        'mean':        round(Comm[off_diag].mean(), 6),
        'symmetric':   np.allclose(Comm, Comm.T),
        'diagonal_zero': np.all(Comm.diagonal() == 0),
    }


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Compute weighted communicability for all subjects.')
    parser.add_argument('--in_dir',  default=DEFAULT_IN_DIR,  help='Directory containing W_normalized.npy files')
    parser.add_argument('--out_dir', default=DEFAULT_OUT_DIR, help='Output directory')
    args = parser.parse_args()

    in_dir  = args.in_dir
    out_dir = args.out_dir

    if not os.path.isdir(in_dir):
        print(f"ERROR: Input directory not found: {in_dir}")
        print(f"       Run preprocess_SC.py first.")
        sys.exit(1)

    norm_files = sorted(glob.glob(os.path.join(in_dir, '*_W_normalized.npy')))
    if not norm_files:
        print(f"ERROR: No W_normalized.npy files found in {in_dir}")
        sys.exit(1)

    subject_ids = [os.path.basename(f).replace('_W_normalized.npy', '') for f in norm_files]

    print(f"Found {len(subject_ids)} subject(s) in: {in_dir}")
    print(f"Output directory:            {out_dir}\n")

    os.makedirs(out_dir, exist_ok=True)

    summary_rows = []
    failed       = []

    for i, subject_id in enumerate(subject_ids):
        print(f"[{i+1}/{len(subject_ids)}] {subject_id}...", end=' ', flush=True)
        try:
            stats = process_subject(subject_id, in_dir, out_dir)
            summary_rows.append(stats)
            print(f"done  (comm range: {stats['min']:.4f}–{stats['max']:.4f}, mean: {stats['mean']:.4f})")
        except Exception as e:
            print(f"FAILED: {e}")
            failed.append((subject_id, str(e)))

    # Write summary CSV
    summary_path = os.path.join(out_dir, 'communicability_summary.csv')
    if summary_rows:
        with open(summary_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"\n{'='*50}")
    print(f"Completed: {len(summary_rows)}/{len(subject_ids)} subjects")
    if failed:
        print(f"Failed ({len(failed)}):")
        for subj, err in failed:
            print(f"  {subj}: {err}")
    print(f"Summary:  {summary_path}")
    print(f"Outputs:  {out_dir}/")


if __name__ == '__main__':
    main()