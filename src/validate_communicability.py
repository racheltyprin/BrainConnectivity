"""
Validation: Weighted Communicability
======================================
Checks the outputs of compute_communicability.py before proceeding.

Checks performed per subject:
    1.  Output file exists
    2.  Shape is (100, 100)
    3.  Matrix is symmetric
    4.  Diagonal is all zeros
    5.  All values are finite (no NaN or Inf)
    6.  All off-diagonal values are positive
       (expm of a non-negative matrix has all positive entries)
    7.  Values are strictly greater than corresponding W_norm entries
       (communicability > direct connection strength, since it sums all walks)
    8.  Spot-check: expm result matches scipy.linalg.expm independently
       recomputed on 3 random subjects

Usage:
    python src/validate_communicability.py
    python src/validate_communicability.py --n_subjects 10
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

DEFAULT_COMM_DIR = os.path.join(PROJECT_ROOT, "outputs", "communicability")
DEFAULT_PREP_DIR = os.path.join(PROJECT_ROOT, "outputs", "preprocessed_SC")


# ------------------------------------------------------------------
# CHECKS
# ------------------------------------------------------------------

def check(condition, label, errors):
    if not condition:
        errors.append(label)
    return condition


def validate_subject(subject_id, comm_dir, prep_dir, recompute=False):
    """Run all checks for one subject. Returns list of failed check labels."""
    errors = []

    comm_path = os.path.join(comm_dir, f"{subject_id}_communicability.npy")
    norm_path = os.path.join(prep_dir, f"{subject_id}_W_normalized.npy")

    # --- Check 1: File exists ---
    check(os.path.exists(comm_path), f"File exists: {subject_id}_communicability.npy", errors)
    if errors:
        return errors

    Comm = np.load(comm_path)

    # --- Check 2: Shape ---
    check(Comm.shape == (100, 100), f"Shape is (100,100), got {Comm.shape}", errors)

    # --- Check 3: Symmetric ---
    check(np.allclose(Comm, Comm.T), "Matrix is symmetric", errors)

    # --- Check 4: Diagonal is zero ---
    check(np.all(Comm.diagonal() == 0), "Diagonal is all zeros", errors)

    # --- Check 5: No NaN or Inf ---
    check(np.all(np.isfinite(Comm)), "All values are finite (no NaN/Inf)", errors)

    # --- Check 6: Off-diagonal values are positive ---
    off_diag = ~np.eye(100, dtype=bool)
    check(np.all(Comm[off_diag] > 0),
          f"All off-diagonal values are positive (min={Comm[off_diag].min():.6f})", errors)

    # --- Check 7: Communicability > normalized SC (all walks > direct only) ---
    if os.path.exists(norm_path):
        W_norm = np.load(norm_path)
        # Only compare where W_norm has an actual connection
        connected = W_norm > 0
        if connected.any():
            check(np.all(Comm[connected] > W_norm[connected]),
                  "Communicability > W_norm for all connected pairs (includes all-walks, not just direct)",
                  errors)

    # --- Check 8: Recompute from scratch and compare (optional, slower) ---
    if recompute and os.path.exists(norm_path):
        W_norm = np.load(norm_path)
        Comm_expected = expm(W_norm)
        np.fill_diagonal(Comm_expected, 0)
        check(np.allclose(Comm, Comm_expected, atol=1e-8),
              "Communicability matches expm(W_norm) recomputed independently", errors)

    return errors


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Validate communicability outputs.')
    parser.add_argument('--comm_dir',   default=DEFAULT_COMM_DIR, help='Communicability outputs directory')
    parser.add_argument('--prep_dir',   default=DEFAULT_PREP_DIR, help='Preprocessed SC directory (for cross-checks)')
    parser.add_argument('--n_subjects', type=int, default=None,   help='Only validate this many subjects (default: all)')
    parser.add_argument('--recompute',  action='store_true',       help='Recompute expm from scratch for every subject (slow but thorough)')
    args = parser.parse_args()

    comm_dir = args.comm_dir
    prep_dir = args.prep_dir

    if not os.path.isdir(comm_dir):
        print(f"ERROR: Communicability directory not found: {comm_dir}")
        print(f"       Run compute_communicability.py first.")
        sys.exit(1)

    comm_files = sorted(glob.glob(os.path.join(comm_dir, '*_communicability.npy')))
    if not comm_files:
        print(f"ERROR: No communicability files found in {comm_dir}")
        sys.exit(1)

    subject_ids = [os.path.basename(f).replace('_communicability.npy', '') for f in comm_files]
    if args.n_subjects:
        subject_ids = subject_ids[:args.n_subjects]

    # Always recompute on 3 random subjects as a spot-check, unless --recompute recomputes all
    import random
    spot_check_ids = set(random.sample(subject_ids, min(3, len(subject_ids))))

    print(f"Validating {len(subject_ids)} subject(s) in: {comm_dir}")
    print(f"Spot-check recompute on: {sorted(spot_check_ids)}\n")

    n_pass = 0
    n_fail = 0

    for i, subject_id in enumerate(subject_ids):
        do_recompute = args.recompute or (subject_id in spot_check_ids)
        errors = validate_subject(subject_id, comm_dir, prep_dir, recompute=do_recompute)

        if errors:
            n_fail += 1
            print(f"[{i+1}/{len(subject_ids)}] {subject_id}: ✗ FAIL")
            for err in errors:
                print(f"       FAILED: {err}")
        else:
            recompute_tag = " (recomputed)" if do_recompute else ""
            print(f"[{i+1}/{len(subject_ids)}] {subject_id}: ✓ PASS{recompute_tag}")

    print(f"\n{'='*50}")
    print(f"Results: {n_pass + (len(subject_ids) - n_fail)}/{len(subject_ids)} subjects passed all checks")
    if n_fail:
        print(f"         {n_fail} subject(s) had failures — see above")
        sys.exit(1)
    else:
        print("All checks passed. Safe to proceed to the next model.")


if __name__ == '__main__':
    main()