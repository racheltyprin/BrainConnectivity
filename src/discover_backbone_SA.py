# Limit BLAS/OpenMP threads to 1 BEFORE numpy is imported.
import os
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["NUMEXPR_NUM_THREADS"]    = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"   # macOS Accelerate BLAS

"""
discover_backbone_SA.py
========================
Simulated Annealing backbone discovery.

Simulated Annealing is a stochastic local search that can escape local
optima by occasionally accepting worse solutions early in the run, with
the probability of accepting a worse solution decreasing over time as the
"temperature" cools.

  Move        : swap 1 backbone node with 1 random non-backbone node
  Accept      : always if better; worse moves accepted with
                probability exp(Δ / T) where Δ < 0 (Metropolis criterion)
  Schedule    : geometric cooling  T_k = T_start × α^k
                α is chosen so T reaches T_end after exactly n_iter steps

Temperature defaults are calibrated to the empirical SFC scale (~0.34–0.38):
  T_start = 0.00721  → P(accept −0.005 move) ≈ 0.50 at the start
  T_end   = 2.2e-5   → P(accept −0.001 move) ≈ 0.01 at the end

Objective: maximise mean SFC across all subjects (global, not per-subject).

Usage
-----
  # Paper-scale
  python src/discover_backbone_SA.py

  # Fast test
  python src/discover_backbone_SA.py --n_iter 50 --n_subjects_opt 5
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
    sample_valid_backbone,
    random_neighbor,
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

DEFAULT_N_ITER         = 2000
DEFAULT_T_START        = 0.00721   # P(accept −0.005 move) = 0.5
DEFAULT_T_END          = 2.2e-5    # near-zero acceptance at end
DEFAULT_N_SUBJECTS_OPT = 50


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def run_SA(W_all, FC_all, W_adj_bin, k, n_iter, T_start, T_end, seed):
    """
    Simulated Annealing with geometric cooling schedule.

    Parameters
    ----------
    W_all, FC_all : stacked subject data from load_and_stack_data()
    W_adj_bin     : group-mean binary adjacency for constraint checking
    k             : backbone size (default 3)
    n_iter        : total number of SA iterations
    T_start       : initial temperature
    T_end         : final temperature (must be > 0)
    seed          : random seed

    Returns
    -------
    H_best      : sorted tuple — best backbone found
    score_best  : float        — its mean SFC across optimisation subjects
    convergence : list of dict — one row per iteration
    """
    rng   = np.random.default_rng(seed)
    T_end = max(T_end, 1e-10)   # guard against exact zero
    alpha = (T_end / T_start) ** (1.0 / max(n_iter - 1, 1))

    H_curr     = sample_valid_backbone(rng, W_adj_bin, k)
    score_curr = eval_backbone(H_curr, W_all, FC_all)

    H_best     = H_curr
    score_best = score_curr

    convergence = []
    T           = T_start
    n_accepted  = 0

    print(f"  Init backbone {list(H_curr)}  score={score_curr:.4f}  T={T:.5f}")

    for it in range(n_iter):
        H_new = random_neighbor(rng, H_curr, W_adj_bin)
        if H_new is None:
            # Extremely rare: no valid neighbour found; skip iteration
            T *= alpha
            continue

        score_new = eval_backbone(H_new, W_all, FC_all)
        delta     = score_new - score_curr

        # Metropolis acceptance
        if not np.isnan(score_new) and (
            delta > 0 or rng.random() < np.exp(delta / max(T, 1e-10))
        ):
            H_curr     = H_new
            score_curr = score_new
            n_accepted += 1
            accepted   = True
        else:
            accepted = False

        if not np.isnan(score_curr) and score_curr > score_best:
            H_best     = H_curr
            score_best = score_curr

        convergence.append({
            "iteration":     it,
            "temperature":   round(T, 8),
            "current_score": round(score_curr, 6),
            "best_score":    round(score_best, 6),
            "accepted":      int(accepted),
        })

        T *= alpha

        if (it + 1) % 200 == 0 or it == 0:
            accept_rate = n_accepted / (it + 1)
            print(f"  [{it+1:5d}/{n_iter}]  T={T:.5f}  "
                  f"curr={score_curr:.4f}  best={score_best:.4f}  "
                  f"accept={accept_rate:.2f}  nodes={list(H_best)}")

    return H_best, score_best, convergence


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Discover backbone via Simulated Annealing.",
    )
    parser.add_argument("--k",              type=int,   default=3)
    parser.add_argument("--n_iter",         type=int,   default=DEFAULT_N_ITER,
                        help="Total SA iterations (default: 2000)")
    parser.add_argument("--T_start",        type=float, default=DEFAULT_T_START,
                        help="Initial temperature (default: 0.00721)")
    parser.add_argument("--T_end",          type=float, default=DEFAULT_T_END,
                        help="Final temperature (default: 2.2e-5)")
    parser.add_argument("--n_subjects_opt", type=int,   default=DEFAULT_N_SUBJECTS_OPT,
                        help="Subjects used during optimisation; all used for "
                             "final evaluation (default: 50)")
    parser.add_argument("--seed",           type=int,   default=42)
    parser.add_argument("--preproc_dir",    default=DEFAULT_PREPROC_DIR)
    parser.add_argument("--sc_dir",         default=DEFAULT_SC_DIR)
    parser.add_argument("--fc_dir",         default=DEFAULT_FC_DIR)
    parser.add_argument("--out_dir",        default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    # ---- Load data --------------------------------------------------------
    print("\nSimulated Annealing — backbone discovery")
    print("Loading subject data...", flush=True)
    sid_list, W_adj_list, W_norm_list, fc_list, n_total = load_subjects(
        args.preproc_dir, args.sc_dir, args.fc_dir
    )
    W_all, FC_all = load_and_stack_data(W_norm_list, fc_list)
    W_adj_bin     = compute_group_mean_adj(W_adj_list)

    n_subj_opt = min(args.n_subjects_opt, n_total) if args.n_subjects_opt else n_total
    print(f"\n  Backbone size k       : {args.k}")
    print(f"  n_iter                : {args.n_iter}")
    print(f"  T_start / T_end       : {args.T_start} / {args.T_end}")
    print(f"  Subjects (opt / total): {n_subj_opt} / {n_total}")
    print(f"  Seed                  : {args.seed}")
    print(f"\nOptimising...", flush=True)

    rng_main      = np.random.default_rng(args.seed)
    W_opt, FC_opt = subsample_subjects(W_all, FC_all, n_subj_opt, rng_main)

    # ---- Run SA -----------------------------------------------------------
    t0 = time.time()
    H_best, opt_score, convergence = run_SA(
        W_opt, FC_opt, W_adj_bin,
        k       = args.k,
        n_iter  = args.n_iter,
        T_start = args.T_start,
        T_end   = args.T_end,
        seed    = args.seed,
    )
    elapsed = time.time() - t0

    # ---- Final evaluation on ALL subjects ---------------------------------
    print(f"\nEvaluating best backbone on all {n_total} subjects...", flush=True)
    final_score = eval_backbone(H_best, W_all, FC_all)

    # ---- Save outputs -----------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    params = {
        "n_iter":   args.n_iter,
        "T_start":  args.T_start,
        "T_end":    args.T_end,
        "seed":     args.seed,
    }
    backbone_tag = write_summary(
        os.path.join(args.out_dir, "backbone_summary_SA.txt"),
        "SA", H_best, opt_score, final_score, n_subj_opt, n_total, elapsed, params
    )
    write_convergence_csv(
        os.path.join(args.out_dir, "convergence_SA.csv"),
        ["iteration", "temperature", "current_score", "best_score", "accepted"],
        convergence,
    )

    # ---- Console summary --------------------------------------------------
    nodes_sorted = sorted(H_best)
    print(f"\n{'='*60}")
    print(f"SIMULATED ANNEALING — DISCOVERED BACKBONE:")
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
