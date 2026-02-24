"""
Validation: Shortest (Strongest) Path
=======================================
Checks the outputs of compute_shortest_path.py.

Checks performed per subject:
    1.  Output file exists
    2.  Shape is (100, 100)
    3.  Matrix is symmetric
    4.  Diagonal is all zeros
    5.  All values are finite (no NaN or Inf)
    6.  All values are <= 0 (negated distances; 0 = disconnected or self)
    7.  At least one non-zero entry (graph is not fully disconnected)
    8.  Spot-check: directly connected pairs (W_ij > 0) have a
        path value corresponding to at least the direct edge
        (the direct edge is always a valid path, so |P_ij| <= 1/W_ij)
    9.  Spot-check: recompute P for 3 subjects from scratch and compare

Usage:
    python src/validate_shortest_path.py
    python src/validate_shortest_path.py --n_subjects 10
"""

import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import csr_matrix
import os
import sys
import argparse
import glob
import random


# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

DEFAULT_SP_DIR   = os.path.join(PROJECT_ROOT, "outputs", "shortest_path")
DEFAULT_PREP_DIR = os.path.join(PROJECT_ROOT, "outputs", "preprocessed_SC")


# ------------------------------------------------------------------
# CHECKS
# ------------------------------------------------------------------

def check(condition, label, errors):
    if not condition:
        errors.append(label)
    return condition


def recompute_shortest_path(W):
    W_no_diag = W.copy().astype(float)
    np.fill_diagonal(W_no_diag, 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        W_inv = np.where(W_no_diag > 0, 1.0 / W_no_diag, 0.0)
    dist_matrix = shortest_path(csr_matrix(W_inv), method='D', directed=False)
    P = np.where(np.isinf(dist_matrix), 0.0, -dist_matrix)
    np.fill_diagonal(P, 0)
    return P


def validate_subject(subject_id, sp_dir, prep_dir, spot_check=False):
    """Run all checks for one subject. Returns list of failed check labels."""
    errors = []

    sp_path  = os.path.join(sp_dir,   f"{subject_id}_shortest_path.npy")
    raw_path = os.path.join(prep_dir, f"{subject_id}_W_raw.npy")

    # --- Check 1: File exists ---
    check(os.path.exists(sp_path), f"File exists: {subject_id}_shortest_path.npy", errors)
    if errors:
        return errors

    P = np.load(sp_path)

    # --- Check 2: Shape ---
    check(P.shape == (100, 100), f"Shape is (100,100), got {P.shape}", errors)

    # --- Check 3: Symmetric ---
    check(np.allclose(P, P.T), "Matrix is symmetric", errors)

    # --- Check 4: Diagonal is zero ---
    check(np.all(P.diagonal() == 0), "Diagonal is all zeros", errors)

    # --- Check 5: No NaN or Inf ---
    check(np.all(np.isfinite(P)), "All values are finite (no NaN/Inf)", errors)

    # --- Check 6: All values <= 0 (negated distances) ---
    check(np.all(P <= 0), f"All values <= 0 (negated distances; max={P.max():.6f})", errors)

    # --- Check 7: Not fully disconnected ---
    off_diag = ~np.eye(100, dtype=bool)
    check(np.any(P[off_diag] < 0),
          "At least one non-zero path exists (graph not fully disconnected)", errors)

    # --- Checks 8-9: Spot-checks against W_raw ---
    if spot_check and os.path.exists(raw_path):
        W = np.load(raw_path)
        W_no_diag = W.copy().astype(float)
        np.fill_diagonal(W_no_diag, 0)

        # Check 8: For directly connected pairs, path distance <= direct edge distance
        # i.e. -P_ij >= -1/W_ij  =>  P_ij <= -1/W_ij  (path is at least as good as direct)
        # Equivalently: |P_ij| >= 1/W_ij? No — shortest path <= direct edge, so
        # |P_ij| (= shortest dist) <= 1/W_ij (direct dist). So P_ij >= -1/W_ij.
        connected = W_no_diag > 0
        with np.errstate(divide='ignore'):
            direct_dist = np.where(connected, 1.0 / W_no_diag, 0.0)
        if connected.any():
            # P_ij is negative: path distance (-P_ij) should be <= direct distance (1/W_ij)
            check(np.all(P[connected] >= -direct_dist[connected]),
                  "Shortest path distance <= direct edge distance for all connected pairs", errors)

        # Check 9: Full recompute and compare
        P_expected = recompute_shortest_path(W)
        check(np.allclose(P, P_expected, atol=1e-8),
              "Shortest path matrix matches independent recomputation", errors)

    return errors


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Validate shortest path outputs.')
    parser.add_argument('--sp_dir',     default=DEFAULT_SP_DIR,   help='Shortest path outputs directory')
    parser.add_argument('--prep_dir',   default=DEFAULT_PREP_DIR, help='Preprocessed SC directory')
    parser.add_argument('--n_subjects', type=int, default=None,   help='Only validate this many subjects (default: all)')
    args = parser.parse_args()

    sp_dir   = args.sp_dir
    prep_dir = args.prep_dir

    if not os.path.isdir(sp_dir):
        print(f"ERROR: Shortest path directory not found: {sp_dir}")
        print(f"       Run compute_shortest_path.py first.")
        sys.exit(1)

    sp_files = sorted(glob.glob(os.path.join(sp_dir, '*_shortest_path.npy')))
    if not sp_files:
        print(f"ERROR: No _shortest_path.npy files found in {sp_dir}")
        sys.exit(1)

    subject_ids = [os.path.basename(f).replace('_shortest_path.npy', '') for f in sp_files]
    if args.n_subjects:
        subject_ids = subject_ids[:args.n_subjects]

    spot_check_ids = set(random.sample(subject_ids, min(3, len(subject_ids))))

    print(f"Validating {len(subject_ids)} subject(s) in: {sp_dir}")
    print(f"Spot-check recompute on: {sorted(spot_check_ids)}\n")

    n_pass = 0
    n_fail = 0

    for i, subject_id in enumerate(subject_ids):
        do_spot_check = subject_id in spot_check_ids
        errors = validate_subject(subject_id, sp_dir, prep_dir, spot_check=do_spot_check)

        if errors:
            n_fail += 1
            print(f"[{i+1}/{len(subject_ids)}] {subject_id}: ✗ FAIL")
            for err in errors:
                print(f"       FAILED: {err}")
        else:
            tag = " (spot-checked)" if do_spot_check else ""
            print(f"[{i+1}/{len(subject_ids)}] {subject_id}: ✓ PASS{tag}")

    print(f"\n{'='*50}")
    print(f"Results: {n_pass + (len(subject_ids) - n_fail)}/{len(subject_ids)} subjects passed all checks")
    if n_fail:
        print(f"         {n_fail} subject(s) had failures — see above")
        sys.exit(1)
    else:
        print("All checks passed. Safe to proceed to Model D: Subnet Communicability.")


if __name__ == '__main__':
    main()