"""
Validation: Subnet Communicability
=====================================
Checks the outputs of compute_subnet_communicability.py for a given backbone.

Usage:
    python src/validate_subnet_communicability.py --backbone_tag fixed_41_78_95
    python src/validate_subnet_communicability.py --backbone_tag fixed_41_78_95 --nodes 41 95 78 --n_subjects 5
"""

import numpy as np
from scipy.linalg import expm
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

DEFAULT_SUBNET_DIR = os.path.join(PROJECT_ROOT, "outputs", "subnet_communicability")
DEFAULT_COMM_DIR   = os.path.join(PROJECT_ROOT, "outputs", "communicability")
DEFAULT_PREP_DIR   = os.path.join(PROJECT_ROOT, "outputs", "preprocessed_SC")


def check(condition, label, errors):
    if not condition:
        errors.append(label)


def recompute_pair(W_norm, H_indices, i, j):
    node_set = list(dict.fromkeys(list(H_indices) + [i, j]))
    idx      = np.array(node_set)
    W_H      = W_norm[np.ix_(idx, idx)]
    Comm_H   = expm(W_H)
    return Comm_H[node_set.index(i), node_set.index(j)]


def validate_subject(subject_id, backbone_tag, H_indices, subnet_dir, comm_dir, prep_dir, spot_check=False):
    errors = []

    subnet_path = os.path.join(subnet_dir, f"{subject_id}_{backbone_tag}_comm.npy")
    comm_path   = os.path.join(comm_dir,   f"{subject_id}_communicability.npy")
    norm_path   = os.path.join(prep_dir,   f"{subject_id}_W_normalized.npy")

    check(os.path.exists(subnet_path),
          f"File exists: {subject_id}_{backbone_tag}_comm.npy", errors)
    if errors:
        return errors

    SC = np.load(subnet_path)
    off_diag = ~np.eye(100, dtype=bool)

    check(SC.shape == (100, 100),    f"Shape is (100,100), got {SC.shape}",          errors)
    check(np.allclose(SC, SC.T),     "Matrix is symmetric",                          errors)
    check(np.all(SC.diagonal() == 0),"Diagonal is all zeros",                        errors)
    check(np.all(np.isfinite(SC)),   "All values are finite (no NaN/Inf)",            errors)
    check(np.all(SC[off_diag] >= 0), "All values non-negative (zeros valid for disconnected pairs)", errors)

    if os.path.exists(comm_path):
        Comm = np.load(comm_path)
        check(np.all(SC[off_diag] <= Comm[off_diag] + 1e-8),
              "All subnet comm values <= full communicability", errors)

    if spot_check and H_indices and os.path.exists(norm_path):
        W_norm = np.load(norm_path)
        pairs  = [(i, j) for i in range(100) for j in range(i+1, 100)]
        for (i, j) in random.sample(pairs, 5):
            expected = recompute_pair(W_norm, H_indices, i, j)
            check(np.isclose(SC[i, j], expected, atol=1e-8),
                  f"Pair ({i},{j}): saved={SC[i,j]:.8f}, recomputed={expected:.8f}", errors)

    return errors


def main():
    parser = argparse.ArgumentParser(description='Validate subnet communicability outputs.')
    parser.add_argument('--backbone_tag', required=True,
                        help='Backbone tag used in output filenames, e.g. fixed_41_78_95')
    parser.add_argument('--nodes',        type=int, nargs='*', default=None,
                        help='0-based backbone indices — required for spot-check recomputation')
    parser.add_argument('--subnet_dir',   default=DEFAULT_SUBNET_DIR)
    parser.add_argument('--comm_dir',     default=DEFAULT_COMM_DIR)
    parser.add_argument('--prep_dir',     default=DEFAULT_PREP_DIR)
    parser.add_argument('--n_subjects',   type=int, default=None)
    args = parser.parse_args()

    backbone_tag = args.backbone_tag
    H_indices    = args.nodes
    subnet_dir   = args.subnet_dir

    if not os.path.isdir(subnet_dir):
        print(f"ERROR: Directory not found: {subnet_dir}")
        sys.exit(1)

    subnet_files = sorted(glob.glob(os.path.join(subnet_dir, f'*_{backbone_tag}_comm.npy')))
    if not subnet_files:
        print(f"ERROR: No files matching *_{backbone_tag}_comm.npy in {subnet_dir}")
        sys.exit(1)

    subject_ids = [os.path.basename(f).replace(f'_{backbone_tag}_comm.npy', '') for f in subnet_files]
    if args.n_subjects:
        subject_ids = subject_ids[:args.n_subjects]

    spot_check_ids = set(random.sample(subject_ids, min(3, len(subject_ids))))

    print(f"Validating {len(subject_ids)} subject(s) — backbone: {backbone_tag}")
    if H_indices:
        print(f"Spot-check recompute on: {sorted(spot_check_ids)}")
    else:
        print(f"Note: --nodes not provided, spot-check recomputation skipped")
    print()

    n_fail = 0
    for i, subject_id in enumerate(subject_ids):
        do_spot = subject_id in spot_check_ids
        errors  = validate_subject(subject_id, backbone_tag, H_indices,
                                   subnet_dir, args.comm_dir, args.prep_dir,
                                   spot_check=do_spot)
        if errors:
            n_fail += 1
            print(f"[{i+1}/{len(subject_ids)}] {subject_id}: ✗ FAIL")
            for err in errors:
                print(f"       FAILED: {err}")
        else:
            tag = " (spot-checked)" if do_spot and H_indices else ""
            print(f"[{i+1}/{len(subject_ids)}] {subject_id}: ✓ PASS{tag}")

    n_pass = len(subject_ids) - n_fail
    print(f"\n{'='*50}")
    print(f"Results: {n_pass}/{len(subject_ids)} subjects passed all checks")
    if n_fail:
        sys.exit(1)
    else:
        print("All checks passed.")


if __name__ == '__main__':
    main()