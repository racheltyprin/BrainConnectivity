# Limit BLAS/OpenMP threads to 1 BEFORE numpy is imported.
import os
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["NUMEXPR_NUM_THREADS"]    = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"   # macOS Accelerate BLAS

"""
discover_backbone_GA.py
========================
Genetic Algorithm backbone discovery.

Genetic Algorithms are population-based optimisers inspired by biological
evolution.  A pool of candidate backbones (the "population") is evolved
over many generations using selection, crossover, and mutation.

  Representation : each individual is a sorted k-tuple of node indices
  Selection      : binary tournament (pick 2 at random, keep the better)
  Crossover      : take the union of two parents (2k nodes), randomly
                   sample k from the union → offspring inherits good
                   nodes from both parents
  Mutation       : swap one node with a random non-backbone node (rate 0.2)
  Elitism        : carry the top elite_k individuals unchanged each generation
  Diversity      : if > 70% of individuals are identical, inject fresh
                   random backbones (prevents premature convergence)

Objective: maximise mean SFC across all subjects (global, not per-subject).

Usage
-----
  # Paper-scale
  python src/discover_backbone_GA.py

  # Fast test
  python src/discover_backbone_GA.py --pop_size 5 --n_gen 3 --n_subjects_opt 5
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

DEFAULT_POP_SIZE       = 20
DEFAULT_N_GEN          = 40
DEFAULT_MUT_RATE       = 0.2
DEFAULT_ELITE_K        = 1
DEFAULT_TOURNAMENT     = 2
DEFAULT_N_SUBJECTS_OPT = 50


# ---------------------------------------------------------------------------
# GA operators
# ---------------------------------------------------------------------------

def _tournament_select(population, scores, t_size, rng):
    """Binary tournament selection — pick t_size individuals, return the best."""
    idx    = rng.choice(len(population), t_size, replace=False)
    winner = idx[int(np.nanargmax(scores[idx]))]
    return population[winner]


def _crossover(parent_A, parent_B, k, rng):
    """
    Union crossover: take the union of the two parent genomes (up to 2k nodes),
    then randomly sample k from the union.  This preserves good nodes from
    both parents while maintaining the fixed backbone size.
    """
    union = list(set(parent_A) | set(parent_B))
    if len(union) < k:
        return parent_A   # fallback (parents identical)
    chosen = rng.choice(union, k, replace=False)
    return tuple(sorted(int(x) for x in chosen))


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def run_GA(W_all, FC_all, W_adj_bin, k, pop_size, n_gen, mut_rate,
           elite_k, t_size, seed):
    """
    Genetic Algorithm backbone optimisation.

    Parameters
    ----------
    W_all, FC_all : stacked subject data
    W_adj_bin     : group-mean binary adjacency for constraint checking
    k             : backbone size
    pop_size      : number of individuals in the population
    n_gen         : number of generations
    mut_rate      : probability that an offspring is mutated
    elite_k       : number of top individuals carried unchanged
    t_size        : tournament selection size
    seed          : random seed

    Returns
    -------
    H_best      : sorted tuple — best backbone found
    score_best  : float        — its mean SFC
    convergence : list of dict — one row per generation
    """
    rng = np.random.default_rng(seed)

    # ---- Initialise population ------------------------------------------
    print("  Initialising population...", flush=True)
    population = []
    while len(population) < pop_size:
        H = sample_valid_backbone(rng, W_adj_bin, k)
        population.append(H)

    scores = np.array([eval_backbone(H, W_all, FC_all) for H in population])

    best_idx   = int(np.nanargmax(scores))
    H_best     = population[best_idx]
    score_best = float(scores[best_idx])

    convergence = []

    print(f"  Gen 0 init: best={score_best:.4f}  mean={float(np.nanmean(scores)):.4f}  "
          f"nodes={list(H_best)}")

    # ---- Evolve ---------------------------------------------------------
    for gen in range(n_gen):
        elite_order = np.argsort(
            np.where(np.isnan(scores), -np.inf, scores)
        )[::-1]

        new_population = []
        new_scores     = []

        # Elitism: keep top elite_k unchanged
        for i in range(min(elite_k, pop_size)):
            new_population.append(population[elite_order[i]])
            new_scores.append(float(scores[elite_order[i]]))

        # Fill rest via selection + crossover + mutation
        attempts = 0
        while len(new_population) < pop_size:
            attempts += 1
            if attempts > pop_size * 20:
                # Safety: fill with fresh random if stuck
                H_fresh = sample_valid_backbone(rng, W_adj_bin, k)
                new_population.append(H_fresh)
                new_scores.append(eval_backbone(H_fresh, W_all, FC_all))
                continue

            parent_A = _tournament_select(population, scores, t_size, rng)
            parent_B = _tournament_select(population, scores, t_size, rng)
            offspring = _crossover(parent_A, parent_B, k, rng)

            # Mutation
            if rng.random() < mut_rate:
                mutated = random_neighbor(rng, offspring, W_adj_bin=None)
                if mutated is not None:
                    offspring = mutated

            # Constraint check
            if not passes_constraint(W_adj_bin, offspring):
                continue   # reject; try again

            new_population.append(offspring)
            new_scores.append(eval_backbone(offspring, W_all, FC_all))

        population = new_population
        scores     = np.array(new_scores)

        # Track all-time best
        valid_mask = ~np.isnan(scores)
        if valid_mask.any():
            gen_best_idx = int(np.where(valid_mask, scores, -np.inf).argmax())
            if scores[gen_best_idx] > score_best:
                score_best = float(scores[gen_best_idx])
                H_best     = population[gen_best_idx]

        # Diversity: fraction of unique individuals
        diversity = len(set(population)) / pop_size

        convergence.append({
            "generation": gen + 1,
            "best_score": round(score_best, 6),
            "mean_score": round(float(np.nanmean(scores)), 6),
            "diversity":  round(diversity, 4),
        })

        print(f"  [gen {gen+1:3d}/{n_gen}]  best={score_best:.4f}  "
              f"mean={float(np.nanmean(scores)):.4f}  "
              f"diversity={diversity:.2f}  nodes={list(H_best)}")

        # Diversity injection: prevent premature convergence
        if diversity < 0.3:
            n_inject = max(1, pop_size // 4)
            for i in range(n_inject):
                H_fresh = sample_valid_backbone(rng, W_adj_bin, k)
                population[-(i + 1)] = H_fresh
                scores[-(i + 1)]     = eval_backbone(H_fresh, W_all, FC_all)

    return H_best, score_best, convergence


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Discover backbone via Genetic Algorithm.",
    )
    parser.add_argument("--k",              type=int,   default=3)
    parser.add_argument("--pop_size",       type=int,   default=DEFAULT_POP_SIZE,
                        help="Population size (default: 20)")
    parser.add_argument("--n_gen",          type=int,   default=DEFAULT_N_GEN,
                        help="Number of generations (default: 40)")
    parser.add_argument("--mut_rate",       type=float, default=DEFAULT_MUT_RATE,
                        help="Mutation probability per offspring (default: 0.2)")
    parser.add_argument("--elite_k",        type=int,   default=DEFAULT_ELITE_K,
                        help="Elites kept unchanged per generation (default: 1)")
    parser.add_argument("--tournament",     type=int,   default=DEFAULT_TOURNAMENT,
                        help="Tournament selection size (default: 2)")
    parser.add_argument("--n_subjects_opt", type=int,   default=DEFAULT_N_SUBJECTS_OPT,
                        help="Subjects used during optimisation (default: 50)")
    parser.add_argument("--seed",           type=int,   default=42)
    parser.add_argument("--preproc_dir",    default=DEFAULT_PREPROC_DIR)
    parser.add_argument("--sc_dir",         default=DEFAULT_SC_DIR)
    parser.add_argument("--fc_dir",         default=DEFAULT_FC_DIR)
    parser.add_argument("--out_dir",        default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    # ---- Load data --------------------------------------------------------
    print("\nGenetic Algorithm — backbone discovery")
    print("Loading subject data...", flush=True)
    sid_list, W_adj_list, W_norm_list, fc_list, n_total = load_subjects(
        args.preproc_dir, args.sc_dir, args.fc_dir
    )
    W_all, FC_all = load_and_stack_data(W_norm_list, fc_list)
    W_adj_bin     = compute_group_mean_adj(W_adj_list)

    n_subj_opt = min(args.n_subjects_opt, n_total) if args.n_subjects_opt else n_total
    print(f"\n  Backbone size k       : {args.k}")
    print(f"  Population size       : {args.pop_size}")
    print(f"  Generations           : {args.n_gen}")
    print(f"  Mutation rate         : {args.mut_rate}")
    print(f"  Elites per gen        : {args.elite_k}")
    print(f"  Tournament size       : {args.tournament}")
    print(f"  Subjects (opt / total): {n_subj_opt} / {n_total}")
    print(f"  Seed                  : {args.seed}")
    print(f"\nOptimising...", flush=True)

    rng_main      = np.random.default_rng(args.seed)
    W_opt, FC_opt = subsample_subjects(W_all, FC_all, n_subj_opt, rng_main)

    # ---- Run GA -----------------------------------------------------------
    t0 = time.time()
    H_best, opt_score, convergence = run_GA(
        W_opt, FC_opt, W_adj_bin,
        k        = args.k,
        pop_size = args.pop_size,
        n_gen    = args.n_gen,
        mut_rate = args.mut_rate,
        elite_k  = args.elite_k,
        t_size   = args.tournament,
        seed     = args.seed,
    )
    elapsed = time.time() - t0

    # ---- Final evaluation on ALL subjects ---------------------------------
    print(f"\nEvaluating best backbone on all {n_total} subjects...", flush=True)
    final_score = eval_backbone(H_best, W_all, FC_all)

    # ---- Save outputs -----------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    params = {
        "pop_size":  args.pop_size,
        "n_gen":     args.n_gen,
        "mut_rate":  args.mut_rate,
        "elite_k":   args.elite_k,
        "seed":      args.seed,
    }
    backbone_tag = write_summary(
        os.path.join(args.out_dir, "backbone_summary_GA.txt"),
        "GA", H_best, opt_score, final_score, n_subj_opt, n_total, elapsed, params
    )
    write_convergence_csv(
        os.path.join(args.out_dir, "convergence_GA.csv"),
        ["generation", "best_score", "mean_score", "diversity"],
        convergence,
    )

    # ---- Console summary --------------------------------------------------
    nodes_sorted = sorted(H_best)
    print(f"\n{'='*60}")
    print(f"GENETIC ALGORITHM — DISCOVERED BACKBONE:")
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
