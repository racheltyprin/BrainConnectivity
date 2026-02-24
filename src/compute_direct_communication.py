"""
Step 2, Model B: Direct Communication
=======================================
For each subject, the simulated functional connectivity is simply the
raw structural connectivity matrix W — no communication model applied.

This is the baseline used in the paper to confirm that communication
models add explanatory power beyond direct anatomical connections alone.

Inputs  (from outputs/preprocessed_SC/):
    <subject_id>_W_raw.npy

Outputs (written to outputs/direct_communication/):
    <subject_id>_direct.npy      -- 100x100 matrix (W with diagonal zeroed)
    direct_communication_summary.csv

Usage:
    python src/compute_direct_communication.py
"""

import numpy as np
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
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "direct_communication")


# ------------------------------------------------------------------
# CORE FUNCTION
# ------------------------------------------------------------------

def compute_direct(W):
    """
    Direct communication: simulated FC = raw SC matrix W.
    Diagonal zeroed so self-connections are excluded from SFC computation.

    Parameters:
        W : np.ndarray, shape (100, 100)  — raw SC matrix

    Returns:
        Direct : np.ndarray, shape (100, 100)
    """
    Direct = W.copy().astype(float)
    np.fill_diagonal(Direct, 0)
    return Direct


def process_subject(subject_id, in_dir, out_dir):
    """Load W_raw, compute direct communication, save output. Returns summary stats."""
    W = np.load(os.path.join(in_dir, f"{subject_id}_W_raw.npy"))

    Direct = compute_direct(W)

    np.save(os.path.join(out_dir, f"{subject_id}_direct.npy"), Direct)

    off_diag = ~np.eye(100, dtype=bool)
    n_nonzero = np.sum(Direct[off_diag] > 0)
    return {
        'subject_id':       subject_id,
        'min':              round(Direct[off_diag].min(), 2),
        'max':              round(Direct[off_diag].max(), 2),
        'mean':             round(Direct[off_diag].mean(), 2),
        'n_nonzero_edges':  int(n_nonzero),
        'sparsity':         round(1 - n_nonzero / (100 * 99), 4),
        'diagonal_zero':    np.all(Direct.diagonal() == 0),
        'symmetric':        np.allclose(Direct, Direct.T),
    }


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Compute direct communication for all subjects.')
    parser.add_argument('--in_dir',  default=DEFAULT_IN_DIR,  help='Directory containing W_raw.npy files')
    parser.add_argument('--out_dir', default=DEFAULT_OUT_DIR, help='Output directory')
    args = parser.parse_args()

    in_dir  = args.in_dir
    out_dir = args.out_dir

    if not os.path.isdir(in_dir):
        print(f"ERROR: Input directory not found: {in_dir}")
        print(f"       Run preprocess_SC.py first.")
        sys.exit(1)

    raw_files = sorted(glob.glob(os.path.join(in_dir, '*_W_raw.npy')))
    if not raw_files:
        print(f"ERROR: No W_raw.npy files found in {in_dir}")
        sys.exit(1)

    subject_ids = [os.path.basename(f).replace('_W_raw.npy', '') for f in raw_files]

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
            print(f"done  (nonzero edges: {stats['n_nonzero_edges']}/9900, "
                  f"sparsity: {stats['sparsity']:.3f})")
        except Exception as e:
            print(f"FAILED: {e}")
            failed.append((subject_id, str(e)))

    summary_path = os.path.join(out_dir, 'direct_communication_summary.csv')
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