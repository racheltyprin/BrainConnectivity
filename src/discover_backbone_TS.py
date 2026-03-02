# Limit BLAS/OpenMP threads to 1 BEFORE numpy is imported.
import os
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["NUMEXPR_NUM_THREADS"]    = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"   # macOS Accelerate BLAS

"""
discover_backbone_TS.py
========================
Tabu Search backbone discovery.

Tabu Search is a memory-guided local search that escapes local optima by
prohibiting recently visited moves.  Unlike Discrete GD which stops at the
first local optimum, Tabu Search continues past it by forbidding the reverse
move (preventing immediately cycling back) and instead taking the best
available non-tabu step — even if it is temporarily downhill.

  Move        : single-node swap (same neighbourhood as GD)
  Tabu list   : a sliding window of the last `tabu_size` (removed, added)
                move pairs — these swaps are forbidden
  Aspiration  : a tabu move is still allowed if it produces a new all-time
                best (the aspiration criterion)
  Memory      : the tabu list is a deque(maxlen=tabu_size) for O(1) eviction,
                with a shadow set for O(1) membership testing

Objective: maximise mean SFC across all subjects (global, not per-subject).

Usage
-----
  # Paper-scale
  python src/discover_backbone_TS.py

  # Fast test
  python src/discover_backbone_TS.py --n_iter 5 --n_subjects_opt 5
"""

import sys
import argparse
import time
import collections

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

DEFAULT_N_ITER         = 50
DEFAULT_TABU_SIZE      = 15
DEFAULT_N_SUBJECTS_OPT = 20


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def run_TS(W_all, FC_all, W_adj_bin, k, n_iter, tabu_size, seed):
    """
    Tabu Search backbone optimisation.

    Parameters
    ----------
    W_all, FC_all : stacked subject data
    W_adj_bin     : group-mean binary adjacency for constraint checking
    k             : backbone size
    n_iter        : number of search iterations
    tabu_size     : length of the tabu list (number of forbidden move pairs)
    seed          : random seed

    Returns
    -------
    H_best      : sorted tuple — best backbone found
    score_best  : float        — its mean SFC
    convergence : list of dict — one row per iteration
    """
    rng = np.random.default_rng(seed)

    # Tabu list: deque auto-evicts oldest entry; shadow set for O(1) lookup
    tabu_deque = collections.deque(maxlen=tabu_size)
    tabu_set   = set()

    H_curr     = sample_valid_backbone(rng, W_adj_bin, k)
    score_curr = eval_backbone(H_curr, W_all, FC_all)
    H_best     = H_curr
    score_best = score_curr

    convergence = []

    print(f"  Init backbone {list(H_curr)}  score={score_curr:.4f}")

    for it in range(n_iter):
        neighbors = get_all_neighbors(H_curr, k)

        best_non_tabu_score    = -np.inf
        best_non_tabu_neighbor = None
        best_tabu_score        = -np.inf
        best_tabu_neighbor     = None
        best_tabu_move         = None

        for H_new in neighbors:
            if not passes_constraint(W_adj_bin, H_new):
                continue

            removed = (set(H_curr) - set(H_new)).pop()
            added   = (set(H_new)  - set(H_curr)).pop()
            move    = (removed, added)

            s = eval_backbone(H_new, W_all, FC_all)
            if np.isnan(s):
                continue

            # Aspiration criterion: override tabu if new all-time best
            is_tabu = (move in tabu_set) and (s <= score_best)

            if not is_tabu:
                if s > best_non_tabu_score:
                    best_non_tabu_score    = s
                    best_non_tabu_neighbor = H_new
            else:
                if s > best_tabu_score:
                    best_tabu_score    = s
                    best_tabu_neighbor = H_new
                    best_tabu_move     = move

        # Choose move: prefer best non-tabu; fall back to best tabu if needed
        if best_non_tabu_neighbor is not None:
            chosen       = best_non_tabu_neighbor
            chosen_score = best_non_tabu_score
            used_tabu    = False
        elif best_tabu_neighbor is not None:
            chosen       = best_tabu_neighbor
            chosen_score = best_tabu_score
            used_tabu    = True
        else:
            # No valid neighbours at all — stay put this iteration
            convergence.append({
                "iteration":      it,
                "current_score":  round(score_curr, 6),
                "best_score":     round(score_best, 6),
                "tabu_list_size": len(tabu_deque),
                "used_tabu_move": False,
                "no_valid_nbr":   True,
            })
            continue

        # Compute the move taken and update tabu list
        removed = (set(H_curr) - set(chosen)).pop()
        added   = (set(chosen)  - set(H_curr)).pop()
        move    = (removed, added)

        # Evict oldest entry from shadow set if deque is full
        if len(tabu_deque) == tabu_size:
            evicted = tabu_deque[0]
            tabu_set.discard(evicted)
        tabu_deque.append(move)
        tabu_set.add(move)

        H_curr     = chosen
        score_curr = chosen_score

        if score_curr > score_best:
            H_best     = H_curr
            score_best = score_curr

        convergence.append({
            "iteration":      it,
            "current_score":  round(score_curr, 6),
            "best_score":     round(score_best, 6),
            "tabu_list_size": len(tabu_deque),
            "used_tabu_move": used_tabu,
            "no_valid_nbr":   False,
        })

        if (it + 1) % 10 == 0 or it == 0:
            print(f"  [{it+1:4d}/{n_iter}]  curr={score_curr:.4f}  "
                  f"best={score_best:.4f}  tabu={len(tabu_deque)}  "
                  f"nodes={list(H_best)}")

    return H_best, score_best, convergence


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Discover backbone via Tabu Search.",
    )
    parser.add_argument("--k",              type=int,   default=3)
    parser.add_argument("--n_iter",         type=int,   default=DEFAULT_N_ITER,
                        help="Number of search iterations (default: 50)")
    parser.add_argument("--tabu_size",      type=int,   default=DEFAULT_TABU_SIZE,
                        help="Tabu list length (default: 15)")
    parser.add_argument("--n_subjects_opt", type=int,   default=DEFAULT_N_SUBJECTS_OPT,
                        help="Subjects used during optimisation (default: 20)")
    parser.add_argument("--seed",           type=int,   default=42)
    parser.add_argument("--preproc_dir",    default=DEFAULT_PREPROC_DIR)
    parser.add_argument("--sc_dir",         default=DEFAULT_SC_DIR)
    parser.add_argument("--fc_dir",         default=DEFAULT_FC_DIR)
    parser.add_argument("--out_dir",        default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    # ---- Load data --------------------------------------------------------
    print("\nTabu Search — backbone discovery")
    print("Loading subject data...", flush=True)
    sid_list, W_adj_list, W_norm_list, fc_list, n_total = load_subjects(
        args.preproc_dir, args.sc_dir, args.fc_dir
    )
    W_all, FC_all = load_and_stack_data(W_norm_list, fc_list)
    W_adj_bin     = compute_group_mean_adj(W_adj_list)

    n_subj_opt = min(args.n_subjects_opt, n_total) if args.n_subjects_opt else n_total
    print(f"\n  Backbone size k       : {args.k}")
    print(f"  n_iter                : {args.n_iter}")
    print(f"  tabu_size             : {args.tabu_size}")
    print(f"  Subjects (opt / total): {n_subj_opt} / {n_total}")
    print(f"  Seed                  : {args.seed}")
    print(f"\nOptimising...", flush=True)

    rng_main      = np.random.default_rng(args.seed)
    W_opt, FC_opt = subsample_subjects(W_all, FC_all, n_subj_opt, rng_main)

    # ---- Run TS -----------------------------------------------------------
    t0 = time.time()
    H_best, opt_score, convergence = run_TS(
        W_opt, FC_opt, W_adj_bin,
        k         = args.k,
        n_iter    = args.n_iter,
        tabu_size = args.tabu_size,
        seed      = args.seed,
    )
    elapsed = time.time() - t0

    # ---- Final evaluation on ALL subjects ---------------------------------
    print(f"\nEvaluating best backbone on all {n_total} subjects...", flush=True)
    final_score = eval_backbone(H_best, W_all, FC_all)

    # ---- Save outputs -----------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    params = {
        "n_iter":    args.n_iter,
        "tabu_size": args.tabu_size,
        "seed":      args.seed,
    }
    backbone_tag = write_summary(
        os.path.join(args.out_dir, "backbone_summary_TS.txt"),
        "TS", H_best, opt_score, final_score, n_subj_opt, n_total, elapsed, params
    )
    write_convergence_csv(
        os.path.join(args.out_dir, "convergence_TS.csv"),
        ["iteration", "current_score", "best_score",
         "tabu_list_size", "used_tabu_move", "no_valid_nbr"],
        convergence,
    )

    # ---- Console summary --------------------------------------------------
    nodes_sorted = sorted(H_best)
    print(f"\n{'='*60}")
    print(f"TABU SEARCH — DISCOVERED BACKBONE:")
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
