# Limit BLAS/OpenMP threads to 1 per process BEFORE numpy is imported.
# Required for correct multiprocessing behaviour on macOS: without this,
# each worker spawns its own BLAS thread pool, creating N_workers × N_threads
# threads on N_cores cores and causing severe contention / 100× slowdown.
import os
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["NUMEXPR_NUM_THREADS"]    = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"   # macOS Accelerate BLAS

"""
discover_backbone.py
====================
Implements the paper's backbone discovery methodology (Section 2.4,
Seguin et al. 2023) EXACTLY:

  For each individual subject:
    1. Randomly sample subnetworks of size k (default k=3)
       WITH CONNECTIVITY CONSTRAINT: every node in the full graph must
       have at least one direct structural connection to a backbone node.
       (This biases sampling toward hub nodes like MPC and OFC.)
    2. Compute SFC (Pearson r, subnet communicability vs FC) for each
       valid subnetwork on that subject's own data.
    3. Record the SINGLE highest-SFC subnetwork for that subject.

  Across all subjects:
    4. Count how often each node appears in subjects' personal-best subnetworks.
    5. Backbone H* = the k nodes with the highest occurrence count.

This per-subject approach — finding the node that is reliably the best
hub for each individual — is why the paper identifies structural hubs
(bilateral MPC and right OFC) rather than arbitrary regions.

Usage:
  # Paper-faithful: all subjects, 10,000 samples each, 8 workers (~2 hours)
  python src/discover_backbone.py --n_workers 8

  # Smaller sample for faster testing
  python src/discover_backbone.py --n_samples 1000 --n_workers 8

  # Fast group-mean approximation (minutes, not paper-faithful)
  python src/discover_backbone.py --mode group_mean --n_samples 1000
"""

import sys
import argparse
import csv
import time
import multiprocessing as mp

import numpy as np
import scipy.linalg
from scipy.stats import pearsonr
from pathlib import Path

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

N_NODES = 100
_TRIU_I, _TRIU_J = np.triu_indices(N_NODES, k=1)

# ---------------------------------------------------------------------------
# Worker-process globals
# ---------------------------------------------------------------------------
_W_adj_list  = None
_W_norm_list = None
_fc_list     = None


def _worker_init(W_adj_list, W_norm_list, fc_list):
    global _W_adj_list, _W_norm_list, _fc_list
    _W_adj_list  = W_adj_list
    _W_norm_list = W_norm_list
    _fc_list     = fc_list


# ---------------------------------------------------------------------------
# Fast SFC via batched eigendecomposition
# ---------------------------------------------------------------------------

def _fast_sfc(W_norm, fc_vec, H_indices):
    """
    Compute SFC (Pearson r) for one (W_norm, fc_vec, backbone H) triple.

    Fast path: pairs where neither node is in H → 5-node subgraph.
      All (N_batch, 5, 5) subgraph matrices built at once via numpy indexing.
      Batched np.linalg.eigh (exact for symmetric SC matrices).
      expm reconstructed as V diag(e^λ) V^T; result is the [3,4] element.

    Slow path: ~600 pairs with at least one node in H → 3×3 or 4×4.
      Sequential scipy.linalg.expm.
    """
    H   = sorted(int(h) for h in H_indices)
    H_s = set(H)
    H_a = np.array(H, dtype=int)

    sim = np.zeros(len(_TRIU_I))

    in_i       = np.isin(_TRIU_I, H_a)
    in_j       = np.isin(_TRIU_J, H_a)
    mask_batch = ~in_i & ~in_j
    mask_slow  =  in_i |  in_j

    W_HH = W_norm[np.ix_(H_a, H_a)]
    W_rH = W_norm[H_a, :]
    W_cH = W_norm[:, H_a]

    ni = _TRIU_I[mask_batch].astype(int)
    nj = _TRIU_J[mask_batch].astype(int)
    nb = len(ni)

    if nb > 0:
        B = np.zeros((nb, 5, 5))
        B[:, :3, :3] = W_HH
        B[:, :3,  3] = W_rH[:, ni].T
        B[:,  3, :3] = W_cH[ni, :]
        B[:, :3,  4] = W_rH[:, nj].T
        B[:,  4, :3] = W_cH[nj, :]
        B[:,  3,  4] = W_norm[ni, nj]
        B[:,  4,  3] = W_norm[nj, ni]

        vals, vecs = np.linalg.eigh(B)
        expm_B = (vecs * np.exp(vals)[:, np.newaxis, :]) @ np.swapaxes(vecs, -2, -1)
        sim[mask_batch] = expm_B[:, 3, 4]

    for k_idx in np.where(mask_slow)[0]:
        i, j = int(_TRIU_I[k_idx]), int(_TRIU_J[k_idx])
        node_set = H[:]
        if i not in H_s:
            node_set.append(i)
        if j not in H_s:
            node_set.append(j)
        idx   = np.array(node_set, dtype=int)
        W_sub = W_norm[np.ix_(idx, idx)]
        C_sub = scipy.linalg.expm(W_sub)
        sim[k_idx] = C_sub[node_set.index(i), node_set.index(j)]

    std_sim = np.std(sim)
    std_fc  = np.std(fc_vec)
    if std_sim == 0 or std_fc == 0:
        return float('nan')
    r, _ = pearsonr(sim, fc_vec)
    return float(r)


# ---------------------------------------------------------------------------
# Connectivity constraint (paper Section 2.4)
# ---------------------------------------------------------------------------

def _passes_constraint(W_adj, H_indices):
    """
    Paper's connectivity constraint:
      Every node in the full graph must have at least one direct structural
      connection to at least one backbone node in H.

    W_adj : (100, 100) binary int8 array
    H_indices : sequence of int (0-based node indices)
    """
    H_arr = np.array(list(H_indices), dtype=int)
    return bool(W_adj[:, H_arr].any(axis=1).all())


# ---------------------------------------------------------------------------
# Per-subject worker (paper's exact algorithm)
# ---------------------------------------------------------------------------

def _worker_one_subject(args):
    """
    For one subject:
      1. Rejection-sample until n_samples VALID backbones found
         (valid = passes connectivity constraint on this subject's SC).
      2. Compute SFC for each valid backbone on this subject's data.
      3. Return the backbone with the single highest SFC.
    """
    subject_idx, k, n_samples, seed_base = args

    W_adj  = _W_adj_list[subject_idx]
    W_norm = _W_norm_list[subject_idx]
    fc_vec = _fc_list[subject_idx]

    rng = np.random.default_rng(seed_base + subject_idx)

    best_r      = -np.inf
    best_bb     = None
    valid_count = 0
    attempts    = 0
    max_attempts = n_samples * 50

    while valid_count < n_samples and attempts < max_attempts:
        H = tuple(sorted(int(x) for x in rng.choice(N_NODES, k, replace=False)))
        attempts += 1

        if not _passes_constraint(W_adj, H):
            continue

        valid_count += 1
        r = _fast_sfc(W_norm, fc_vec, H)

        if not np.isnan(r) and r > best_r:
            best_r  = r
            best_bb = H

    return (subject_idx, best_bb, best_r, valid_count, attempts)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_subjects(preproc_dir, sc_dir, fc_dir, n_subjects_sample=None, rng=None):
    preproc_dir = Path(preproc_dir)
    fc_dir      = Path(fc_dir)

    w_files = sorted(preproc_dir.glob("*_W_normalized.npy"))
    if not w_files:
        raise FileNotFoundError(f"No *_W_normalized.npy files in {preproc_dir}")

    matched = []
    for wf in w_files:
        sid     = wf.stem.replace("_W_normalized", "")
        raw_path = preproc_dir / f"{sid}_W_raw.npy"
        fc_path  = fc_dir / f"{sid}.csv"
        if raw_path.exists() and fc_path.exists():
            matched.append((sid, wf, raw_path, fc_path))

    n_total = len(matched)
    print(f"  {n_total} matched subjects found")

    if n_subjects_sample and n_subjects_sample < n_total:
        idxs    = rng.choice(n_total, n_subjects_sample, replace=False)
        matched = [matched[i] for i in sorted(idxs)]
        print(f"  Down-sampled to {len(matched)} subjects")

    triu = (_TRIU_I, _TRIU_J)
    sid_list, W_adj_list, W_norm_list, fc_list = [], [], [], []

    for sid, wf, rf, ff in matched:
        W_raw = np.load(rf)
        np.fill_diagonal(W_raw, 0)
        W_adj_list.append((W_raw > 0).astype(np.int8))
        W_norm_list.append(np.load(wf))
        fc = np.loadtxt(ff, delimiter=",")
        fc[fc < 0] = 0.0
        fc_list.append(fc[triu])
        sid_list.append(sid)

    return sid_list, W_adj_list, W_norm_list, fc_list, n_total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def discover_backbone(mode, preproc_dir, sc_dir, fc_dir, out_dir,
                      k=3, n_samples=10000, n_subjects_sample=None,
                      seed=42, n_workers=1):

    global _W_adj_list, _W_norm_list, _fc_list  # set for single-process paths

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    print(f"\nBackbone discovery — mode: {mode}")
    print(f"Loading subject data...", flush=True)

    sid_list, W_adj_list, W_norm_list, fc_list, n_total = load_subjects(
        preproc_dir, sc_dir, fc_dir, n_subjects_sample, rng
    )
    n_subjects = len(sid_list)

    print(f"\n  Backbone size k         : {k}")
    print(f"  Samples per subject     : {n_samples}  (valid backbones, after constraint)")
    print(f"  N subjects              : {n_subjects}  (of {n_total} total)")
    print(f"  N workers               : {n_workers}")
    print(f"  Connectivity constraint : every node must connect to ≥1 backbone node")
    print(f"\nScoring...\n", flush=True)

    t0 = time.time()

    # ----------------------------------------------------------------
    # PER-SUBJECT mode — paper's exact methodology
    # ----------------------------------------------------------------
    if mode == "per_subject":

        task_args = [(idx, k, n_samples, seed) for idx in range(n_subjects)]
        subject_results = []

        if n_workers == 1:
            _W_adj_list  = W_adj_list
            _W_norm_list = W_norm_list
            _fc_list     = fc_list

            for i, arg in enumerate(task_args):
                result = _worker_one_subject(arg)
                subject_results.append(result)
                if (i + 1) % 10 == 0 or i == 0:
                    elapsed = time.time() - t0
                    rate    = (i + 1) / elapsed if elapsed > 0 else 0
                    eta     = (n_subjects - i - 1) / rate if rate > 0 else 0
                    print(f"  [{i+1:4d}/{n_subjects}]  elapsed {elapsed/60:.1f} min  "
                          f"ETA {eta/60:.1f} min", flush=True)
        else:
            with mp.Pool(
                processes   = n_workers,
                initializer = _worker_init,
                initargs    = (W_adj_list, W_norm_list, fc_list),
            ) as pool:
                for i, result in enumerate(
                    pool.imap_unordered(_worker_one_subject, task_args, chunksize=1)
                ):
                    subject_results.append(result)
                    if (i + 1) % 10 == 0 or i == 0:
                        elapsed = time.time() - t0
                        rate    = (i + 1) / elapsed if elapsed > 0 else 0
                        eta     = (n_subjects - i - 1) / rate if rate > 0 else 0
                        print(f"  [{i+1:4d}/{n_subjects}]  elapsed {elapsed/60:.1f} min  "
                              f"ETA {eta/60:.1f} min", flush=True)

        elapsed_total = time.time() - t0
        print(f"\nScoring complete in {elapsed_total/60:.1f} min")

        # Aggregate: count node frequencies across subjects' personal-best backbones
        freq        = np.zeros(N_NODES, dtype=int)
        n_succeeded = 0
        for (idx, best_bb, best_r, valid_count, attempts) in subject_results:
            if best_bb is not None:
                for node in best_bb:
                    freq[node] += 1
                n_succeeded += 1

        print(f"Subjects with valid result: {n_succeeded}/{n_subjects}")

        # Save per-subject details
        subj_path = os.path.join(out_dir, "subject_best_backbones.csv")
        with open(subj_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["subject_id", "best_backbone", "best_sfc",
                             "n_valid_samples", "n_attempts"])
            for (idx, best_bb, best_r, valid_count, attempts) in sorted(subject_results):
                bb_str = "_".join(map(str, best_bb)) if best_bb else ""
                writer.writerow([sid_list[idx], bb_str, f"{best_r:.6f}",
                                 valid_count, attempts])

    # ----------------------------------------------------------------
    # GROUP_MEAN mode — fast approximation
    # ----------------------------------------------------------------
    else:
        mean_W_adj_bin = (np.mean(W_adj_list, axis=0) > 0.5).astype(np.int8)
        mean_W_norm    = np.mean(W_norm_list, axis=0)
        mean_fc_vec    = np.mean(fc_list, axis=0)

        _W_adj_list  = [mean_W_adj_bin]
        _W_norm_list = [mean_W_norm]
        _fc_list     = [mean_fc_vec]

        rng_gm      = np.random.default_rng(seed)
        results_gm  = []
        seen_gm     = set()
        valid_count = 0
        attempts    = 0

        while valid_count < n_samples and attempts < n_samples * 20:
            H = tuple(sorted(int(x) for x in rng_gm.choice(N_NODES, k, replace=False)))
            attempts += 1
            if H in seen_gm:
                continue
            if not _passes_constraint(mean_W_adj_bin, H):
                continue
            seen_gm.add(H)
            valid_count += 1

            if valid_count % 100 == 0 or valid_count == 1:
                elapsed = time.time() - t0
                rate    = valid_count / elapsed if elapsed > 0 else 0
                eta     = (n_samples - valid_count) / rate if rate > 0 else 0
                print(f"  [{valid_count:5d}/{n_samples}]  elapsed {elapsed/60:.2f} min  "
                      f"ETA {eta/60:.1f} min", flush=True)

            r = _fast_sfc(mean_W_norm, mean_fc_vec, H)
            results_gm.append((H, r))

        elapsed_total = time.time() - t0
        print(f"\nScoring complete in {elapsed_total/60:.1f} min")

        sfc_vals  = np.array([r for _, r in results_gm])
        valid_m   = ~np.isnan(sfc_vals)
        threshold = np.percentile(sfc_vals[valid_m], 95)
        top_gm    = [(H, r) for H, r in results_gm if not np.isnan(r) and r >= threshold]

        freq = np.zeros(N_NODES, dtype=int)
        for H, _ in top_gm:
            for node in H:
                freq[node] += 1
        n_succeeded = len(top_gm)

        results_path = os.path.join(out_dir, "discovery_results.csv")
        with open(results_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["backbone_nodes", "mean_sfc"])
            for H, r in results_gm:
                writer.writerow(["_".join(map(str, H)), f"{r:.6f}"])

    # ----------------------------------------------------------------
    # Save and report
    # ----------------------------------------------------------------
    rank_order       = np.argsort(freq)[::-1]
    top_nodes        = [int(rank_order[i]) for i in range(k)]
    top_nodes_sorted = sorted(top_nodes)
    backbone_tag     = "fixed_" + "_".join(map(str, top_nodes_sorted))

    freq_path = os.path.join(out_dir, "node_frequencies.csv")
    with open(freq_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_index", "frequency", "rank"])
        for rank, node in enumerate(rank_order):
            writer.writerow([int(node), int(freq[node]), rank + 1])

    summary_path = os.path.join(out_dir, "backbone_summary.txt")
    with open(summary_path, "w") as f:
        f.write("Backbone Discovery Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Mode:                   {mode}\n")
        f.write(f"Backbone size k:        {k}\n")
        f.write(f"Samples per subject:    {n_samples}\n")
        f.write(f"N subjects:             {n_subjects}  (of {n_total} total)\n")
        f.write(f"Connectivity constraint: YES\n\n")
        f.write(f"Discovered backbone nodes: {top_nodes_sorted}\n")
        f.write(f"Backbone tag:              {backbone_tag}\n\n")
        f.write(f"Node frequencies (in {n_succeeded} subjects' best backbone):\n")
        for node in top_nodes:
            f.write(f"  Node {node:3d}: {freq[node]}\n")
        f.write(f"\nAll node frequencies (top 20):\n")
        for rank in range(min(20, N_NODES)):
            node = int(rank_order[rank])
            f.write(f"  Rank {rank+1:2d}  Node {node:3d}: {freq[node]}\n")
        f.write(f"\nRecommended next command:\n")
        f.write(f"  python src/compute_subnet_communicability.py "
                f"--method fixed --nodes {' '.join(map(str, top_nodes_sorted))}\n")

    print(f"\n{'='*60}")
    print(f"DISCOVERED BACKBONE (top {k} nodes by subject frequency):")
    print(f"  Nodes:        {top_nodes_sorted}")
    print(f"  Backbone tag: {backbone_tag}")
    print(f"\nNode frequencies (out of {n_succeeded} subjects):")
    for node in top_nodes:
        print(f"  Node {node:3d}: {freq[node]} subjects")
    print(f"\nTop 10 nodes overall:")
    for rank in range(min(10, N_NODES)):
        node = int(rank_order[rank])
        print(f"  Rank {rank+1:2d}  Node {node:3d}: {freq[node]}")
    print(f"\nNext step:")
    print(f"  python src/compute_subnet_communicability.py "
          f"--method fixed --nodes {' '.join(map(str, top_nodes_sorted))}")
    print(f"\nResults saved to: {out_dir}/")
    print(f"{'='*60}\n")

    return top_nodes_sorted


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Discover backbone nodes via per-subject random subnetwork sampling.",
    )
    parser.add_argument("--mode", choices=["per_subject", "group_mean"],
                        default="per_subject")
    parser.add_argument("--k",          type=int, default=3)
    parser.add_argument("--n_samples",  type=int, default=10000,
                        help="Valid backbones per subject (default: 10000)")
    parser.add_argument("--n_subjects", type=int, default=None)
    parser.add_argument("--n_workers",  type=int, default=1)
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--preproc_dir", default=DEFAULT_PREPROC_DIR)
    parser.add_argument("--sc_dir",      default=DEFAULT_SC_DIR)
    parser.add_argument("--fc_dir",      default=DEFAULT_FC_DIR)
    parser.add_argument("--out_dir",     default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    discover_backbone(
        mode              = args.mode,
        preproc_dir       = args.preproc_dir,
        sc_dir            = args.sc_dir,
        fc_dir            = args.fc_dir,
        out_dir           = args.out_dir,
        k                 = args.k,
        n_samples         = args.n_samples,
        n_subjects_sample = args.n_subjects,
        seed              = args.seed,
        n_workers         = args.n_workers,
    )


if __name__ == "__main__":
    main()
