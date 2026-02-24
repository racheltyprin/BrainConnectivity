"""
Validation: Direct Communication
==================================
Checks the outputs of compute_direct_communication.py.

Checks performed per subject:
    1.  Output file exists
    2.  Shape is (100, 100)
    3.  Matrix is symmetric
    4.  Diagonal is all zeros
    5.  All values are finite (no NaN or Inf)
    6.  All values are non-negative (streamline counts can't be negative)
    7.  At least one non-zero off-diagonal entry (not a completely empty matrix)
    8.  Values exactly match W_raw (with diagonal zeroed) — spot-checked on 3 subjects

Usage:
    python src/validate_direct_communication.py
    python src/validate_direct_communication.py --n_subjects 10
"""

import numpy as np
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

DEFAULT_DIRECT_DIR = os.path.join(PROJECT_ROOT, "outputs", "direct_communication")
DEFAULT_PREP_DIR   = os.path.join(PROJECT_ROOT, "outputs", "preprocessed_SC")


# ------------------------------------------------------------------
# CHECKS
# ------------------------------------------------------------------

def check(condition, label, errors):
    if not condition:
        errors.append(label)
    return condition


def validate_subject(subject_id, direct_dir, prep_dir, spot_check=False):
    """Run all checks for one subject. Returns list of failed check labels."""
    errors = []

    direct_path = os.path.join(direct_dir, f"{subject_id}_direct.npy")
    raw_path    = os.path.join(prep_dir,   f"{subject_id}_W_raw.npy")

    # --- Check 1: File exists ---
    check(os.path.exists(direct_path), f"File exists: {subject_id}_direct.npy", errors)
    if errors:
        return errors

    Direct = np.load(direct_path)

    # --- Check 2: Shape ---
    check(Direct.shape == (100, 100), f"Shape is (100,100), got {Direct.shape}", errors)

    # --- Check 3: Symmetric ---
    check(np.allclose(Direct, Direct.T), "Matrix is symmetric", errors)

    # --- Check 4: Diagonal is zero ---
    check(np.all(Direct.diagonal() == 0), "Diagonal is all zeros", errors)

    # --- Check 5: No NaN or Inf ---
    check(np.all(np.isfinite(Direct)), "All values are finite (no NaN/Inf)", errors)

    # --- Check 6: Non-negative ---
    check(np.all(Direct >= 0), f"All values are non-negative (min={Direct.min():.2f})", errors)

    # --- Check 7: Not empty ---
    off_diag = ~np.eye(100, dtype=bool)
    check(np.any(Direct[off_diag] > 0), "At least one non-zero off-diagonal entry", errors)

    # --- Check 8: Matches W_raw with diagonal zeroed (spot-check) ---
    if spot_check and os.path.exists(raw_path):
        W_raw = np.load(raw_path)
        W_expected = W_raw.copy().astype(float)
        np.fill_diagonal(W_expected, 0)
        check(np.allclose(Direct, W_expected),
              "Direct matrix exactly matches W_raw with diagonal zeroed", errors)

    return errors


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Validate direct communication outputs.')
    parser.add_argument('--direct_dir', default=DEFAULT_DIRECT_DIR, help='Direct communication outputs directory')
    parser.add_argument('--prep_dir',   default=DEFAULT_PREP_DIR,   help='Preprocessed SC directory (for cross-checks)')
    parser.add_argument('--n_subjects', type=int, default=None,     help='Only validate this many subjects (default: all)')
    args = parser.parse_args()

    direct_dir = args.direct_dir
    prep_dir   = args.prep_dir

    if not os.path.isdir(direct_dir):
        print(f"ERROR: Direct communication directory not found: {direct_dir}")
        print(f"       Run compute_direct_communication.py first.")
        sys.exit(1)

    direct_files = sorted(glob.glob(os.path.join(direct_dir, '*_direct.npy')))
    if not direct_files:
        print(f"ERROR: No _direct.npy files found in {direct_dir}")
        sys.exit(1)

    subject_ids = [os.path.basename(f).replace('_direct.npy', '') for f in direct_files]
    if args.n_subjects:
        subject_ids = subject_ids[:args.n_subjects]

    spot_check_ids = set(random.sample(subject_ids, min(3, len(subject_ids))))

    print(f"Validating {len(subject_ids)} subject(s) in: {direct_dir}")
    print(f"Spot-check against W_raw on: {sorted(spot_check_ids)}\n")

    n_pass = 0
    n_fail = 0

    for i, subject_id in enumerate(subject_ids):
        do_spot_check = subject_id in spot_check_ids
        errors = validate_subject(subject_id, direct_dir, prep_dir, spot_check=do_spot_check)

        if errors:
            n_fail += 1
            print(f"[{i+1}/{len(subject_ids)}] {subject_id}: ✗ FAIL")
            for err in errors:
                print(f"       FAILED: {err}")
        else:
            tag = " (spot-checked vs W_raw)" if do_spot_check else ""
            print(f"[{i+1}/{len(subject_ids)}] {subject_id}: ✓ PASS{tag}")

    print(f"\n{'='*50}")
    print(f"Results: {n_pass + (len(subject_ids) - n_fail)}/{len(subject_ids)} subjects passed all checks")
    if n_fail:
        print(f"         {n_fail} subject(s) had failures — see above")
        sys.exit(1)
    else:
        print("All checks passed. Safe to proceed to Model C: Shortest Path.")


if __name__ == '__main__':
    main()