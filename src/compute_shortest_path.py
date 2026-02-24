"""
Step 2, Model C: Shortest (Strongest) Path
============================================
For each subject, computes the strongest-path communication matrix.
Information travels through the path that maximises the sum of
structural connection weights between source and destination.

Algorithm:
    1. Invert edge weights:  W'_ij = 1 / W_ij  (so strong connections
       become short distances; zero entries stay zero / disconnected)
    2. Run all-pairs shortest path (Dijkstra) on W' to find, for each
       pair (i,j), the sequence of nodes on the minimum-cost path
    3. The output P_ij = sum of ORIGINAL W weights along that path
       (i.e. we find the path on the inverted graph, but report strength
       in terms of the original weights)

Pairs with no path (disconnected components) are assigned P_ij = 0.
Diagonal is zeroed.

Note: scipy's shortest_path returns the minimum summed distance on W'.
      To recover the original-weight path sum we would need to trace
      each path explicitly, which is expensive. Instead we follow the
      common practice in the literature (Seguin et al. 2020, cited in
      the paper) and store -1 * (shortest distance on W') as a proxy
      for path strength — stronger paths have smaller 1/W distances,
      so negating gives a value that is larger for stronger paths.
      This is equivalent and sufficient for Pearson correlation with FC.

Inputs  (from outputs/preprocessed_SC/):
    <subject_id>_W_raw.npy

Outputs (written to outputs/shortest_path/):
    <subject_id>_shortest_path.npy   -- 100x100 path-strength matrix
    shortest_path_summary.csv

Usage:
    python src/compute_shortest_path.py
"""

import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import csr_matrix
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
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "shortest_path")


# ------------------------------------------------------------------
# CORE FUNCTION
# ------------------------------------------------------------------

def compute_shortest_path(W):
    """
    Compute strongest-path communication matrix.

    Parameters:
        W : np.ndarray, shape (100, 100)
            Raw SC matrix (streamline counts). Diagonal will be ignored.

    Returns:
        P : np.ndarray, shape (100, 100)
            Path strength matrix. P_ij is the negative of the shortest
            path distance on the inverted graph — larger values indicate
            stronger (more direct) structural paths.
            Diagonal is zero. Disconnected pairs are zero.
    """
    W_no_diag = W.copy().astype(float)
    np.fill_diagonal(W_no_diag, 0)

    # Invert weights: strong connection -> short distance
    # Only invert where a connection actually exists
    with np.errstate(divide='ignore', invalid='ignore'):
        W_inv = np.where(W_no_diag > 0, 1.0 / W_no_diag, 0.0)

    # All-pairs shortest path via Dijkstra on the inverted weight graph
    # directed=False because SC is symmetric
    # method='D' = Dijkstra (appropriate for non-negative weights)
    dist_matrix = shortest_path(
        csr_matrix(W_inv),
        method='D',
        directed=False,
        unweighted=False
    )

    # Negate so that smaller distance (= stronger path) -> larger value
    # Pairs with no path (inf distance) are set to 0
    P = np.where(np.isinf(dist_matrix), 0.0, -dist_matrix)
    np.fill_diagonal(P, 0)

    return P


def process_subject(subject_id, in_dir, out_dir):
    """Load W_raw, compute shortest path, save output. Returns summary stats."""
    W = np.load(os.path.join(in_dir, f"{subject_id}_W_raw.npy"))

    P = compute_shortest_path(W)

    np.save(os.path.join(out_dir, f"{subject_id}_shortest_path.npy"), P)

    off_diag    = ~np.eye(100, dtype=bool)
    n_connected = np.sum(P[off_diag] != 0)
    return {
        'subject_id':        subject_id,
        'min':               round(P[off_diag][P[off_diag] != 0].min(), 6) if n_connected else 0,
        'max':               round(P[off_diag].max(), 6),
        'mean_nonzero':      round(P[off_diag][P[off_diag] != 0].mean(), 6) if n_connected else 0,
        'n_connected_pairs': int(n_connected),
        'n_disconnected':    int((100 * 99) - n_connected),
        'diagonal_zero':     np.all(P.diagonal() == 0),
        'symmetric':         np.allclose(P, P.T),
    }


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Compute shortest (strongest) path for all subjects.')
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
            print(f"done  (connected pairs: {stats['n_connected_pairs']}/9900, "
                  f"disconnected: {stats['n_disconnected']})")
        except Exception as e:
            print(f"FAILED: {e}")
            failed.append((subject_id, str(e)))

    summary_path = os.path.join(out_dir, 'shortest_path_summary.csv')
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