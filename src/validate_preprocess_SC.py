"""
Validation: Structural Connectome Preprocessing
=================================================
Runs a suite of checks on the outputs of preprocess_SC.py to confirm
correctness before moving to any downstream steps.

Checks performed per subject:
    1.  Files exist and load without error
    2.  W_raw is 100x100
    3.  W_normalized is 100x100
    4.  Node strengths CSV has 100 rows
    5.  W_raw is symmetric
    6.  W_normalized is symmetric
    7.  Diagonal of W_normalized is all zeros
    8.  All W_normalized values >= 0
    9.  All W_normalized values <= 1
    10. No NaN values in W_normalized
    11. No Inf values in W_normalized
    12. W_normalized matches formula recomputed from W_raw
    13. Node strengths in CSV match values recomputed from W_raw

Usage:
    python src/validate_preprocess_SC.py
    python src/validate_preprocess_SC.py --out_dir /custom/path --n_subjects 5
"""

import numpy as np
import csv
import os
import sys
import argparse
import glob


# ------------------------------------------------------------------
# CONFIG — resolved relative to project root (parent of src/)
# ------------------------------------------------------------------
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "preprocessed_SC")


# ------------------------------------------------------------------
# CHECKS
# ------------------------------------------------------------------

def check(condition, label, errors):
    if not condition:
        errors.append(label)
    return condition


def validate_subject(subject_id, out_dir):
    """Run all checks for one subject. Returns list of failed check labels."""
    errors = []

    raw_path  = os.path.join(out_dir, f"{subject_id}_W_raw.npy")
    norm_path = os.path.join(out_dir, f"{subject_id}_W_normalized.npy")
    str_path  = os.path.join(out_dir, f"{subject_id}_node_strengths.csv")

    # --- Checks 1-3: Files exist ---
    check(os.path.exists(raw_path),  f"File exists: {subject_id}_W_raw.npy",        errors)
    check(os.path.exists(norm_path), f"File exists: {subject_id}_W_normalized.npy", errors)
    check(os.path.exists(str_path),  f"File exists: {subject_id}_node_strengths.csv", errors)

    if errors:
        return errors  # can't continue if files are missing

    # --- Load ---
    W      = np.load(raw_path)
    W_norm = np.load(norm_path)

    strengths = {}
    with open(str_path, newline='') as f:
        for row in csv.DictReader(f):
            strengths[int(row['node_id'])] = float(row['strength_s_i'])

    # --- Checks 4-6: Shapes ---
    check(W.shape      == (100, 100), f"W_raw shape is (100,100), got {W.shape}",        errors)
    check(W_norm.shape == (100, 100), f"W_norm shape is (100,100), got {W_norm.shape}",  errors)
    check(len(strengths) == 100,      f"Node strengths has 100 rows, got {len(strengths)}", errors)

    # --- Checks 7-8: Symmetry ---
    check(np.allclose(W,      W.T),      "W_raw is symmetric",        errors)
    check(np.allclose(W_norm, W_norm.T), "W_normalized is symmetric", errors)

    # --- Check 9: Diagonal is zero ---
    check(np.all(W_norm.diagonal() == 0), "W_normalized diagonal is all zeros", errors)

    # --- Checks 10-11: Value range ---
    check(W_norm.min() >= 0.0, f"W_normalized min >= 0 (got {W_norm.min():.6f})", errors)
    check(W_norm.max() <= 1.0, f"W_normalized max <= 1 (got {W_norm.max():.6f})", errors)

    # --- Checks 12-13: No NaN/Inf ---
    check(not np.any(np.isnan(W_norm)), "W_normalized has no NaN values", errors)
    check(not np.any(np.isinf(W_norm)), "W_normalized has no Inf values", errors)

    # --- Check 14: Formula verification ---
    W_no_diag = W.copy()
    np.fill_diagonal(W_no_diag, 0)
    s      = W_no_diag.sum(axis=1)
    sqrt_s = np.sqrt(s)
    denom  = np.outer(sqrt_s, sqrt_s)
    with np.errstate(invalid='ignore', divide='ignore'):
        W_norm_expected = np.where(denom > 0, W_no_diag / denom, 0.0)
    check(np.allclose(W_norm, W_norm_expected, atol=1e-8),
          "W_normalized matches formula W'_ij = W_ij / (sqrt(s_i) * sqrt(s_j))", errors)

    # --- Check 15: Node strengths CSV matches recomputed values ---
    csv_strengths = np.array([strengths[i + 1] for i in range(100)])
    check(np.allclose(csv_strengths, s, atol=1e-3),
          "Node strengths in CSV match values recomputed from W_raw", errors)

    return errors


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Validate preprocessed SC outputs.')
    parser.add_argument('--out_dir',    default=DEFAULT_OUT_DIR,
                        help='Directory containing preprocessed outputs')
    parser.add_argument('--n_subjects', type=int, default=None,
                        help='Only validate this many subjects (default: all)')
    args = parser.parse_args()

    out_dir = args.out_dir

    if not os.path.isdir(out_dir):
        print(f"ERROR: Output directory not found: {out_dir}")
        print(f"       The script looked relative to project root: {PROJECT_ROOT}")
        print(f"       Make sure preprocess_SC.py has been run first.")
        sys.exit(1)

    raw_files = sorted(glob.glob(os.path.join(out_dir, '*_W_raw.npy')))
    if not raw_files:
        print(f"ERROR: No processed files found in {out_dir}")
        print(f"       Make sure preprocess_SC.py has been run first.")
        sys.exit(1)

    subject_ids = [os.path.basename(f).replace('_W_raw.npy', '') for f in raw_files]
    if args.n_subjects:
        subject_ids = subject_ids[:args.n_subjects]

    print(f"Validating {len(subject_ids)} subject(s) in: {out_dir}\n")

    n_pass = 0
    n_fail = 0

    for i, subject_id in enumerate(subject_ids):
        errors = validate_subject(subject_id, out_dir)
        if errors:
            n_fail += 1
            print(f"[{i+1}/{len(subject_ids)}] {subject_id}: ✗ FAIL")
            for err in errors:
                print(f"       FAILED: {err}")
        else:
            n_pass += 1
            print(f"[{i+1}/{len(subject_ids)}] {subject_id}: ✓ PASS")

    print(f"\n{'='*50}")
    print(f"Results: {n_pass}/{len(subject_ids)} subjects passed all checks")
    if n_fail:
        print(f"         {n_fail} subject(s) had failures — see above")
        sys.exit(1)
    else:
        print("All checks passed. Safe to proceed to Step 2.")


if __name__ == '__main__':
    main()