# Limit BLAS/OpenMP threads to 1 BEFORE numpy is imported.
import os
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["NUMEXPR_NUM_THREADS"]    = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"   # macOS Accelerate BLAS

"""
backbone_opt_utils.py
=====================
Shared utilities for alternative backbone discovery algorithms
(SA, GD, GA, Tabu Search).

Core design
-----------
All four algorithms optimise the same global objective:
    maximise  mean_subjects( Pearson_r( subnet_communicability(H), FC ) )

The key bottleneck in the paper's random-sampling approach is computing SFC
one subject at a time.  Here we vectorise across all subjects simultaneously,
cutting per-backbone evaluation time from ~seconds to ~milliseconds.

eval_backbone(H, W_all, FC_all)
    The central function.  Stacks subjects along axis 0 so the three
    matrix-exponent paths (5×5, 4×4, 3×3) run as single batched
    np.linalg.eigh calls, then computes Pearson r with pure numpy.
"""

import csv
import collections
import numpy as np

# ---------------------------------------------------------------------------
# Constants (mirror discover_backbone.py exactly)
# ---------------------------------------------------------------------------
N_NODES = 100
_TRIU_I, _TRIU_J = np.triu_indices(N_NODES, k=1)
N_PAIRS = len(_TRIU_I)   # 4950


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def load_and_stack_data(W_norm_list, fc_list):
    """
    Stack per-subject lists into contiguous (n_subj, ...) arrays.
    Call once after load_subjects(); pass the stacked arrays to eval_backbone.

    Returns
    -------
    W_all  : (n_subj, 100, 100) float64 — normalised SC matrices
    FC_all : (n_subj, 4950)     float64 — upper-triangle FC vectors
    """
    W_all  = np.stack(W_norm_list, axis=0)
    FC_all = np.stack(fc_list,     axis=0)
    return W_all, FC_all


def subsample_subjects(W_all, FC_all, n, rng):
    """
    Draw a fixed random subset of n subjects for use during optimisation.
    The final backbone is always re-evaluated on all subjects.

    If n is None or >= n_total, return the full arrays unchanged.
    """
    n_total = W_all.shape[0]
    if n is None or n >= n_total:
        return W_all, FC_all
    idx = rng.choice(n_total, int(n), replace=False)
    return W_all[idx], FC_all[idx]


# ---------------------------------------------------------------------------
# Connectivity constraint
# ---------------------------------------------------------------------------

def compute_group_mean_adj(W_adj_list):
    """
    Group-mean binary adjacency matrix.  An edge is present if >50% of
    subjects have it — identical to the group_mean mode in discover_backbone.py.

    Used as the single constraint matrix for global optimisation algorithms
    instead of per-subject checks.

    Returns
    -------
    (100, 100) int8 binary adjacency
    """
    return (np.mean(np.stack(W_adj_list, axis=0), axis=0) > 0.5).astype(np.int8)


def passes_constraint(W_adj_bin, H_indices):
    """
    Paper's connectivity constraint: every node must have ≥1 direct structural
    connection to at least one backbone node.

    Identical logic to _passes_constraint in discover_backbone.py.

    Parameters
    ----------
    W_adj_bin  : (100, 100) int8 binary adjacency
    H_indices  : sequence of int (0-based node indices)
    """
    H_arr = np.array(list(H_indices), dtype=int)
    return bool(W_adj_bin[:, H_arr].any(axis=1).all())


# ---------------------------------------------------------------------------
# Neighbourhood / initialisation helpers
# ---------------------------------------------------------------------------

def sample_valid_backbone(rng, W_adj_bin, k=3, max_attempts=10_000):
    """
    Rejection-sample a random valid k-node backbone.

    Returns sorted tuple of node indices, or raises RuntimeError if
    max_attempts is exhausted (extremely unlikely for the default data).
    """
    for _ in range(max_attempts):
        H = tuple(sorted(int(x) for x in rng.choice(N_NODES, k, replace=False)))
        if passes_constraint(W_adj_bin, H):
            return H
    raise RuntimeError(
        f"Could not sample a valid backbone in {max_attempts} attempts. "
        "Check that the connectivity constraint is satisfiable."
    )


def get_all_neighbors(H_indices, k=3):
    """
    Enumerate every single-node-swap neighbour of backbone H.

    For k=3, N_NODES=100: returns exactly 3 × 97 = 291 sorted tuples.
    All neighbours are distinct and differ from H by exactly one node.

    Note: neighbours are NOT filtered by the connectivity constraint here.
    Callers that need valid-only neighbours should filter with passes_constraint.
    """
    H_list = sorted(int(h) for h in H_indices)
    H_set  = set(H_list)
    non_H  = [x for x in range(N_NODES) if x not in H_set]
    neighbors = []
    for pos in range(len(H_list)):
        for x in non_H:
            candidate    = H_list[:]
            candidate[pos] = x
            neighbors.append(tuple(sorted(candidate)))
    return neighbors


def random_neighbor(rng, H_indices, W_adj_bin=None, max_attempts=200):
    """
    Pick one random single-node-swap neighbour.

    If W_adj_bin is provided, reject neighbours that fail the connectivity
    constraint (up to max_attempts tries).

    Returns sorted tuple, or None if no valid neighbour found within
    max_attempts (extremely rare; caller should handle gracefully).
    """
    H_list = sorted(int(h) for h in H_indices)
    H_set  = set(H_list)
    non_H  = [x for x in range(N_NODES) if x not in H_set]

    for _ in range(max_attempts):
        pos       = int(rng.integers(0, len(H_list)))
        x         = int(rng.choice(non_H))
        candidate = H_list[:]
        candidate[pos] = x
        H_new = tuple(sorted(candidate))
        if W_adj_bin is None or passes_constraint(W_adj_bin, H_new):
            return H_new
    return None


# ---------------------------------------------------------------------------
# Vectorised objective function
# ---------------------------------------------------------------------------

def eval_backbone(H_indices, W_all, FC_all, chunk_size=500):
    """
    Compute mean Pearson r (SFC) across all subjects for backbone H.

    Fully vectorised across subjects — avoids per-subject Python loop by
    stacking subjects along axis 0 and running a single batched eigh call
    for each subgraph-size path.

    Three matrix-size paths (mirrors _fast_sfc in discover_backbone.py):
      5×5 path : pairs where neither node is in H  (~4,656 pairs for k=3)
      4×4 path : pairs where exactly one node is in H  (~291 pairs for k=3)
      3×3 path : pairs where both nodes are in H  (C(k,2) = 3 pairs for k=3)

    Parameters
    ----------
    H_indices  : array-like of int, length k
    W_all      : (n_subj, 100, 100) float64 — stacked normalised SC matrices
    FC_all     : (n_subj, 4950)     float64 — stacked upper-triangle FC
    chunk_size : int — 5×5 pairs per batch; 500 → ~35 MB peak tensor

    Returns
    -------
    float : nanmean of per-subject Pearson r values, or np.nan if degenerate
    """
    H      = np.asarray(sorted(int(h) for h in H_indices), dtype=int)
    k      = len(H)
    n_subj = W_all.shape[0]

    in_i      = np.isin(_TRIU_I, H)
    in_j      = np.isin(_TRIU_J, H)
    mask_fast = ~in_i & ~in_j   # 5×5 path
    mask_4x4  =  in_i ^  in_j   # 4×4 path (exactly one node in H)
    mask_3x3  =  in_i &  in_j   # 3×3 path (both nodes in H)

    sim = np.zeros((n_subj, N_PAIRS))

    # Shared: H×H subgraph for all subjects — reused in all three paths
    W_HH_all = W_all[:, H[:, None], H[None, :]]   # (n_subj, k, k)

    # ---- 3×3 path -------------------------------------------------------
    idx_3x3 = np.where(mask_3x3)[0]
    if len(idx_3x3) > 0:
        pi_arr = np.searchsorted(H, _TRIU_I[mask_3x3])
        pj_arr = np.searchsorted(H, _TRIU_J[mask_3x3])
        vals3, vecs3 = np.linalg.eigh(W_HH_all)        # (n_subj, k, k)
        expm_HH = (vecs3 * np.exp(vals3)[:, np.newaxis, :]) @ np.swapaxes(vecs3, -2, -1)
        sim[:, idx_3x3] = expm_HH[:, pi_arr, pj_arr]   # (n_subj, n_3x3)

    # ---- 4×4 path -------------------------------------------------------
    ni_4x4  = _TRIU_I[mask_4x4]
    nj_4x4  = _TRIU_J[mask_4x4]
    idx_4x4 = np.where(mask_4x4)[0]
    n_4x4   = len(ni_4x4)

    if n_4x4 > 0:
        in_i_4    = np.isin(ni_4x4, H)
        H_node    = np.where(in_i_4, ni_4x4, nj_4x4)   # the backbone node
        extra     = np.where(in_i_4, nj_4x4, ni_4x4)   # the non-backbone node

        # W from each H node to each extra node → (n_subj, n_4x4, k)
        W_H_extra = W_all[:, H, :][:, :, extra].transpose(0, 2, 1)

        B4 = np.zeros((n_subj, n_4x4, k + 1, k + 1))
        B4[:, :, :k, :k] = W_HH_all[:, np.newaxis, :, :]  # broadcast over n_4x4
        B4[:, :, :k,  k] = W_H_extra
        B4[:, :,  k, :k] = W_H_extra   # symmetric

        vals4, vecs4 = np.linalg.eigh(B4.reshape(-1, k + 1, k + 1))
        expm4 = ((vecs4 * np.exp(vals4)[:, np.newaxis, :])
                 @ np.swapaxes(vecs4, -2, -1)).reshape(n_subj, n_4x4, k + 1, k + 1)

        H_pos_arr = np.searchsorted(H, H_node)   # position of H_node in H (0..k-1)
        # By symmetry of expm, expm4[s,p, H_pos, k] == expm4[s,p, k, H_pos]
        sim[:, idx_4x4] = expm4[:, np.arange(n_4x4), H_pos_arr, k]

    # ---- 5×5 path (chunked to cap memory) --------------------------------
    ni_fast  = _TRIU_I[mask_fast]
    nj_fast  = _TRIU_J[mask_fast]
    idx_fast = np.where(mask_fast)[0]
    sz       = k + 2   # subgraph size: k backbone + 2 non-backbone nodes

    for start in range(0, len(ni_fast), chunk_size):
        end  = min(start + chunk_size, len(ni_fast))
        ni_c = ni_fast[start:end]
        nj_c = nj_fast[start:end]
        n_c  = len(ni_c)

        # W from H nodes to ni and nj:  (n_subj, k, n_c) → (n_subj, n_c, k)
        W_H_ni = W_all[:, H, :][:, :, ni_c].transpose(0, 2, 1)
        W_H_nj = W_all[:, H, :][:, :, nj_c].transpose(0, 2, 1)

        B = np.zeros((n_subj, n_c, sz, sz))
        B[:, :,  :k,  :k]  = W_HH_all[:, np.newaxis, :, :]
        B[:, :,  :k,   k]  = W_H_ni
        B[:, :,   k,  :k]  = W_H_ni   # symmetric
        B[:, :,  :k, k+1]  = W_H_nj
        B[:, :, k+1,  :k]  = W_H_nj   # symmetric
        B[:, :,   k, k+1]  = W_all[:, ni_c, nj_c]   # (n_subj, n_c) ✓
        B[:, :, k+1,   k]  = W_all[:, nj_c, ni_c]   # symmetric

        vals5, vecs5 = np.linalg.eigh(B.reshape(-1, sz, sz))
        expm5 = (vecs5 * np.exp(vals5)[:, np.newaxis, :]) @ np.swapaxes(vecs5, -2, -1)
        sim[:, idx_fast[start:end]] = expm5[:, k, k+1].reshape(n_subj, n_c)

    # ---- Vectorised Pearson r -------------------------------------------
    sim_c  = sim    - sim.mean(axis=1, keepdims=True)
    fc_c   = FC_all - FC_all.mean(axis=1, keepdims=True)
    num    = (sim_c * fc_c).sum(axis=1)
    denom  = np.sqrt((sim_c ** 2).sum(axis=1) * (fc_c ** 2).sum(axis=1))
    r_vals = np.where(denom > 0, num / denom, np.nan)
    return float(np.nanmean(r_vals))


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_summary(path, algo_name, best_H, opt_score, final_score,
                  n_subjects_opt, n_subjects_total, elapsed_sec, params_dict):
    """
    Write backbone_summary_{algo}.txt matching the format of backbone_summary.txt
    produced by discover_backbone.py.
    """
    nodes_sorted = sorted(best_H)
    backbone_tag = f"{algo_name.lower()}_{('_').join(map(str, nodes_sorted))}"
    with open(path, "w") as f:
        f.write(f"Backbone Discovery Results — {algo_name}\n")
        f.write("=" * 50 + "\n")
        f.write(f"Algorithm:              {algo_name}\n")
        for k_name, v in params_dict.items():
            f.write(f"  {k_name:<22}{v}\n")
        f.write(f"  n_subjects_opt        {n_subjects_opt}  "
                f"(of {n_subjects_total} total)\n")
        f.write(f"  elapsed_min           {elapsed_sec/60:.1f}\n\n")
        f.write(f"Discovered backbone nodes: {nodes_sorted}\n")
        f.write(f"Backbone tag:              {backbone_tag}\n\n")
        f.write(f"Optimisation score ({n_subjects_opt} subj):  {opt_score:.6f}\n")
        f.write(f"Final score       ({n_subjects_total} subj):  {final_score:.6f}\n\n")
        f.write("Recommended next command:\n")
        f.write(f"  python src/compute_subnet_communicability.py "
                f"--method fixed --nodes {' '.join(map(str, nodes_sorted))}\n")
    return backbone_tag


def write_convergence_csv(path, fieldnames, rows):
    """Write convergence_{algo}.csv with algorithm-specific columns."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("backbone_opt_utils self-test")
    print("Generating synthetic data (10 subjects, 100 nodes)...")
    rng  = np.random.default_rng(0)
    n_s  = 10
    W_raw = np.abs(rng.standard_normal((n_s, N_NODES, N_NODES)))
    for s in range(n_s):
        W_raw[s] = (W_raw[s] + W_raw[s].T) / 2
        np.fill_diagonal(W_raw[s], 0)
    # Normalise like preprocess_SC.py: divide by max off-diagonal
    W_norms = []
    for s in range(n_s):
        mx = W_raw[s].max()
        W_norms.append(W_raw[s] / mx if mx > 0 else W_raw[s])
    FC_raw = rng.standard_normal((n_s, N_PAIRS))
    FC_raw[FC_raw < 0] = 0.0

    W_all, FC_all = load_and_stack_data(W_norms, [FC_raw[s] for s in range(n_s)])

    H_test = (5, 8, 57)
    r = eval_backbone(H_test, W_all, FC_all)
    print(f"  eval_backbone({H_test}) = {r:.6f}  (should be a valid float)")
    assert not np.isnan(r), "eval_backbone returned nan on synthetic data"

    # Verify get_all_neighbors
    nbrs = get_all_neighbors(H_test)
    assert len(nbrs) == 291, f"Expected 291 neighbours, got {len(nbrs)}"
    assert all(len(set(n) & set(H_test)) == 2 for n in nbrs), \
        "Each neighbour should share exactly 2 nodes with H"

    print(f"  get_all_neighbors: {len(nbrs)} neighbours — OK")
    print("Self-test passed.")
