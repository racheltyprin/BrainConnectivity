# Limit BLAS/OpenMP threads to 1 BEFORE numpy is imported.
import os
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["NUMEXPR_NUM_THREADS"]    = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"   # macOS Accelerate BLAS

"""
discover_backbone_GD.py
========================
Discrete Gradient Descent (coordinate ascent) backbone discovery.

In continuous optimisation, gradient descent takes a small step in the
direction of steepest ascent.  In the discrete backbone space there is no
derivative, so we do the direct analogue:

  At each step, evaluate ALL k*(N-k) = 3*97 = 291 single-node-swap
  neighbours, then move to whichever gives the largest improvement.
  This IS gradient descent — the exhaustive neighbourhood search replaces
  the analytic gradient.

Because this always moves to the local maximum, it is deterministic given
a starting point and typically converges in a small number of steps (< 20).
Multiple random restarts are used to escape different local optima.

Objective: maximise mean SFC across all subjects (global, not per-subject).

Usage
-----
  # Paper-scale (all 349 subjects, 3 restarts)
  python src/discover_backbone_GD.py

  # Fast test
  python src/discover_backbone_GD.py --n_restarts 1 --max_steps 2 --n_subjects_opt 5
"""

import sys
import argparse
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backbone_opt_utils import (
    N_NODES,
    load_and_stack_data,
    eval_backbone,
    compute_group_mean_adj,
    passes_constraint,
    sample_valid_backbone,
    get_all_neighbors,
    subsample_subjects,
    write_summary,
    write_convergence_csv,
)
from discover_backbone import load_subjects

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

DEFAULT_PREPROC_DIR = os.path.join(PROJECT_ROOT, "outputs", "preprocessed_SC")
DEFAULT_SC_DIR      = os.path.join(
    PROJECT_ROOT, "1000BRAINS_Schaefer100", "connectomes", "structuralConnectomes"
)
DEFAULT_FC_DIR      = os.path.join(
    PROJECT_ROOT, "1000BRAINS_Schaefer100", "connectomes", "functionalConnectomes"
)
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "backbone_discovery")

DEFAULT_N_RESTARTS     = 3
DEFAULT_MAX_STEPS      = 10
DEFAULT_N_SUBJECTS_OPT = 20


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def run_GD(W_all, FC_all, W_adj_bin, k, n_restarts, max_steps, seed):
    """
    Discrete Gradient Descent with multiple random restarts.

    Each restart:
      1. Initialise from a random valid backbone.
      2. Evaluate all k*(N-k) single-node-swap neighbours.
      3. Move to the best valid neighbour that improves the score.
      4. Repeat until no improvement is found (local optimum).

    Returns
    -------
    H_best       : sorted tuple — globally best backbone found
    score_best   : float        — its mean SFC across the optimisation subjects
    convergence  : list of dict — one row per step across all restarts
    """
    rng = np.random.default_rng(seed)

    H_best     = None
    score_best = -np.inf
    convergence = []

    for restart in range(n_restarts):
        H_curr     = sample_valid_backbone(rng, W_adj_bin, k)
        score_curr = eval_backbone(H_curr, W_all, FC_all)

        print(f"\n  Restart {restart + 1}/{n_restarts} — init {list(H_curr)}  "
              f"score={score_curr:.4f}")

        for step in range(max_steps):
            neighbors = get_all_neighbors(H_curr, k)

            best_nbr   = None
            best_score = -np.inf

            for H_new in neighbors:
                if not passes_constraint(W_adj_bin, H_new):
                    continue
                s = eval_backbone(H_new, W_all, FC_all)
                if not np.isnan(s) and s > best_score:
                    best_score = s
                    best_nbr   = H_new

            converged = best_nbr is None or best_score <= score_curr

            convergence.append({
                "restart":         restart,
                "step":            step,
                "backbone":        "_".join(map(str, H_curr)),
                "score":           round(score_curr, 6),
                "best_nbr_score":  round(best_score, 6) if best_nbr else float("nan"),
                "is_local_optimum": converged,
            })

            if converged:
                print(f"    step {step}: local optimum  score={score_curr:.4f}  "
                      f"nodes={list(H_curr)}")
                break

            H_curr     = best_nbr
            score_curr = best_score
            print(f"    step {step+1}: improved → {list(H_curr)}  "
                  f"score={score_curr:.4f}")

        if score_curr > score_best:
            score_best = score_curr
            H_best     = H_curr

    return H_best, score_best, convergence


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Discover backbone via Discrete Gradient Descent "
                    "(exhaustive single-node-swap coordinate ascent).",
    )
    parser.add_argument("--k",              type=int,   default=3)
    parser.add_argument("--n_restarts",     type=int,   default=DEFAULT_N_RESTARTS,
                        help="Number of random restarts (default: 3)")
    parser.add_argument("--max_steps",      type=int,   default=DEFAULT_MAX_STEPS,
                        help="Max coordinate-ascent steps per restart (default: 10)")
    parser.add_argument("--n_subjects_opt", type=int,   default=DEFAULT_N_SUBJECTS_OPT,
                        help="Subjects used during optimisation; all used for "
                             "final evaluation (default: 20)")
    parser.add_argument("--seed",           type=int,   default=42)
    parser.add_argument("--preproc_dir",    default=DEFAULT_PREPROC_DIR)
    parser.add_argument("--sc_dir",         default=DEFAULT_SC_DIR)
    parser.add_argument("--fc_dir",         default=DEFAULT_FC_DIR)
    parser.add_argument("--out_dir",        default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    # ---- Load data --------------------------------------------------------
    print("\nDiscrete Gradient Descent — backbone discovery")
    print("Loading subject data...", flush=True)
    sid_list, W_adj_list, W_norm_list, fc_list, n_total = load_subjects(
        args.preproc_dir, args.sc_dir, args.fc_dir
    )
    W_all, FC_all   = load_and_stack_data(W_norm_list, fc_list)
    W_adj_bin       = compute_group_mean_adj(W_adj_list)

    n_subj_opt = min(args.n_subjects_opt, n_total) if args.n_subjects_opt else n_total
    print(f"\n  Backbone size k       : {args.k}")
    print(f"  Restarts              : {args.n_restarts}")
    print(f"  Max steps / restart   : {args.max_steps}")
    print(f"  Subjects (opt / total): {n_subj_opt} / {n_total}")
    print(f"  Seed                  : {args.seed}")
    print(f"\nOptimising...", flush=True)

    # Subset for optimisation speed
    rng_main   = np.random.default_rng(args.seed)
    W_opt, FC_opt = subsample_subjects(W_all, FC_all, n_subj_opt, rng_main)

    # ---- Run GD -----------------------------------------------------------
    t0 = time.time()
    H_best, opt_score, convergence = run_GD(
        W_opt, FC_opt, W_adj_bin,
        k          = args.k,
        n_restarts = args.n_restarts,
        max_steps  = args.max_steps,
        seed       = args.seed,
    )
    elapsed = time.time() - t0

    # ---- Final evaluation on ALL subjects ---------------------------------
    print(f"\nEvaluating best backbone on all {n_total} subjects...", flush=True)
    final_score = eval_backbone(H_best, W_all, FC_all)

    # ---- Save outputs -----------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    params = {
        "n_restarts":     args.n_restarts,
        "max_steps":      args.max_steps,
        "seed":           args.seed,
    }
    backbone_tag = write_summary(
        os.path.join(args.out_dir, "backbone_summary_GD.txt"),
        "GD", H_best, opt_score, final_score, n_subj_opt, n_total, elapsed, params
    )
    write_convergence_csv(
        os.path.join(args.out_dir, "convergence_GD.csv"),
        ["restart", "step", "backbone", "score", "best_nbr_score", "is_local_optimum"],
        convergence,
    )

    # ---- Console summary --------------------------------------------------
    nodes_sorted = sorted(H_best)
    print(f"\n{'='*60}")
    print(f"DISCRETE GD — DISCOVERED BACKBONE:")
    print(f"  Nodes:          {nodes_sorted}")
    print(f"  Backbone tag:   {backbone_tag}")
    print(f"  Opt. score  ({n_subj_opt} subj): {opt_score:.4f}")
    print(f"  Final score ({n_total} subj): {final_score:.4f}")
    print(f"  Elapsed:        {elapsed/60:.1f} min")
    print(f"\nNext step:")
    print(f"  python src/compute_subnet_communicability.py "
          f"--method fixed --nodes {' '.join(map(str, nodes_sorted))}")
    print(f"\nResults saved to: {args.out_dir}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
