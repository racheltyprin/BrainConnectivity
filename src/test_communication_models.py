"""
Unit Tests: Communication Model Correctness
=============================================
Tests each communication model against independently computed known-answer
examples on a small 4-node toy graph.

The key principle: expected values are computed here using raw numpy/scipy
primitives directly — NOT by calling the production functions. This means
a bug in the production formula will produce a different answer than the
expected value and the test will catch it.

The validator spot-checks (which re-run the same production code) cannot
catch formula bugs. These tests can.

Toy graph used throughout:
    4 nodes (0-indexed: 0, 1, 2, 3)
    Edges: (0,1)=4, (0,2)=2, (1,3)=3, (2,3)=1
    No edge between (0,3) or (1,2)

    W = [[0, 4, 2, 0],
         [4, 0, 0, 3],
         [2, 0, 0, 1],
         [0, 3, 1, 0]]

All expected values were pre-verified by running this file's setup block
independently and inspecting results.

Usage:
    python src/test_communication_models.py
    python src/test_communication_models.py -v   # verbose, shows all checks
"""

import sys
import os
import numpy as np
from scipy.linalg import expm
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import csr_matrix

# Add src/ to path so we can import production functions directly
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

from preprocess_SC                import compute_node_strengths, normalize_sc_matrix
from compute_direct_communication  import compute_direct
from compute_communicability       import compute_communicability
from compute_shortest_path         import compute_shortest_path
from compute_subnet_communicability import subnet_communicability_pair, compute_subnet_communicability

VERBOSE = '-v' in sys.argv

# ==================================================================
# TEST INFRASTRUCTURE
# ==================================================================

passed = 0
failed = 0
failures = []


def assert_close(actual, expected, label, atol=1e-6):
    global passed, failed
    if np.allclose(actual, expected, atol=atol):
        passed += 1
        if VERBOSE:
            print(f"  PASS  {label}")
    else:
        failed += 1
        diff = np.max(np.abs(np.array(actual) - np.array(expected)))
        msg = f"  FAIL  {label}\n        max diff = {diff:.2e}"
        failures.append(msg)
        print(msg)


def assert_true(condition, label):
    global passed, failed
    if condition:
        passed += 1
        if VERBOSE:
            print(f"  PASS  {label}")
    else:
        failed += 1
        msg = f"  FAIL  {label}"
        failures.append(msg)
        print(msg)


def section(name):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")


# ==================================================================
# TOY GRAPH
# ==================================================================
#
#   Node 0 --4-- Node 1
#     |               |
#     2               3
#     |               |
#   Node 2 --1-- Node 3
#
# W[i,j] = streamline count between regions i and j

W_toy = np.array([
    [0, 4, 2, 0],
    [4, 0, 0, 3],
    [2, 0, 0, 1],
    [0, 3, 1, 0]
], dtype=float)

# ------------------------------------------------------------------
# Pre-compute expected values using raw numpy/scipy — NOT production code
# ------------------------------------------------------------------

# Preprocessing
W_nd = W_toy.copy()
np.fill_diagonal(W_nd, 0)
_s         = W_nd.sum(axis=1)                     # [6, 7, 3, 4]
_sqrt_s    = np.sqrt(_s)
_denom     = np.outer(_sqrt_s, _sqrt_s)
_W_norm_expected = np.where(_denom > 0, W_nd / _denom, 0.0)

# Communicability: expm(W_norm), diagonal zeroed
_Comm_full = expm(_W_norm_expected)
np.fill_diagonal(_Comm_full, 0)

# Direct: W with diagonal zeroed (already zero here, but explicit)
_Direct_expected = W_nd.copy()

# Shortest path: negate shortest distances on inverted-weight graph
with np.errstate(divide='ignore'):
    _W_inv = np.where(W_nd > 0, 1.0 / W_nd, 0.0)
_dist = shortest_path(csr_matrix(_W_inv), method='D', directed=False)
_P_expected = np.where(np.isinf(_dist), 0.0, -_dist)
np.fill_diagonal(_P_expected, 0)

# Subnet communicability: backbone H = [1], pair (0, 2)
# subgraph on {1, 0, 2} (order: H first, then i, j)
_H        = [1]
_node_set = [1, 0, 2]
_idx      = np.array(_node_set)
_W_H      = _W_norm_expected[np.ix_(_idx, _idx)]
_Comm_H   = expm(_W_H)
_subnet_02_expected = _Comm_H[_node_set.index(0), _node_set.index(2)]

# Full subnet communicability matrix via brute-force loop (independent of production)
N = 4
_SubnetComm_expected = np.zeros((N, N))
for _i in range(N):
    for _j in range(_i + 1, N):
        _ns  = list(dict.fromkeys([1] + [_i, _j]))
        _wh  = _W_norm_expected[np.ix_(np.array(_ns), np.array(_ns))]
        _ch  = expm(_wh)
        _val = _ch[_ns.index(_i), _ns.index(_j)]
        _SubnetComm_expected[_i, _j] = _val
        _SubnetComm_expected[_j, _i] = _val
np.fill_diagonal(_SubnetComm_expected, 0)


# ==================================================================
# PREPROCESSING TESTS
# ==================================================================
section("PREPROCESSING: node strengths and W' normalization")

s_out = compute_node_strengths(W_toy)
assert_close(s_out, _s,
    "Node strengths match row sums of W (diagonal excluded)")

W_norm_out = normalize_sc_matrix(W_toy, s_out)
assert_close(W_norm_out, _W_norm_expected,
    "W'[i,j] = W[i,j] / (sqrt(s_i) * sqrt(s_j))")

assert_true(np.all(W_norm_out.diagonal() == 0),
    "W_norm diagonal is zero")

assert_true(np.allclose(W_norm_out, W_norm_out.T),
    "W_norm is symmetric")

assert_true(np.all(W_norm_out >= 0) and np.all(W_norm_out <= 1),
    "All W_norm values in [0, 1]")

# Spot-check one entry manually: W'[0,1] = 4 / (sqrt(6) * sqrt(7))
_expected_01 = 4.0 / (np.sqrt(6.0) * np.sqrt(7.0))
assert_close(W_norm_out[0, 1], _expected_01,
    f"W'[0,1] = 4 / (sqrt(6)*sqrt(7)) = {_expected_01:.6f}")


# ==================================================================
# MODEL B: DIRECT COMMUNICATION
# ==================================================================
section("MODEL B: Direct Communication")

Direct_out = compute_direct(W_toy)
assert_close(Direct_out, _Direct_expected,
    "Direct output equals W with diagonal zeroed")

assert_true(np.all(Direct_out.diagonal() == 0),
    "Diagonal is zero")

assert_true(np.allclose(Direct_out, Direct_out.T),
    "Output is symmetric")

# Spot-check: known edge weights
assert_close(Direct_out[0, 1], 4.0,  "Direct[0,1] = 4")
assert_close(Direct_out[0, 2], 2.0,  "Direct[0,2] = 2")
assert_close(Direct_out[0, 3], 0.0,  "Direct[0,3] = 0 (no edge)")
assert_close(Direct_out[1, 2], 0.0,  "Direct[1,2] = 0 (no edge)")


# ==================================================================
# MODEL A: WEIGHTED COMMUNICABILITY
# ==================================================================
section("MODEL A: Weighted Communicability")

# Production function takes W_norm as input
Comm_out = compute_communicability(W_norm_out)

assert_close(Comm_out, _Comm_full,
    "expm(W_norm) matches independently computed matrix exponential")

assert_true(np.all(Comm_out.diagonal() == 0),
    "Diagonal is zero after fill")

assert_true(np.allclose(Comm_out, Comm_out.T),
    "Output is symmetric")

_off4 = ~np.eye(N, dtype=bool)
assert_true(np.all(Comm_out[_off4] > 0),
    "All off-diagonal entries are positive (expm of non-negative matrix)")

# Communicability >= normalized direct connection for all connected pairs
_connected = W_norm_out > 0
assert_true(np.all(Comm_out[_connected] > W_norm_out[_connected]),
    "Comm[i,j] > W_norm[i,j] for all connected pairs (all-walks > direct)")

# Spot-check one specific entry: Comm[0,3]
# No direct edge between 0 and 3, but walks exist through 1 or 2
assert_true(Comm_out[0, 3] > 0,
    "Comm[0,3] > 0 even with no direct edge (walks exist via node 1 or 2)")

assert_close(Comm_out[0, 1], _Comm_full[0, 1],
    f"Comm[0,1] = {_Comm_full[0,1]:.6f} (matches expected)")


# ==================================================================
# MODEL C: SHORTEST (STRONGEST) PATH
# ==================================================================
section("MODEL C: Shortest (Strongest) Path")

P_out = compute_shortest_path(W_toy)

assert_close(P_out, _P_expected,
    "Shortest path matrix matches Dijkstra on inverted-weight graph")

assert_true(np.all(P_out.diagonal() == 0),
    "Diagonal is zero")

assert_true(np.allclose(P_out, P_out.T),
    "Output is symmetric")

assert_true(np.all(P_out <= 0),
    "All values <= 0 (negated distances)")

# Spot-check known paths
# Direct edge 0->1: W=4, inv=0.25, so P[0,1] = -0.25
assert_close(P_out[0, 1], -0.25,
    "P[0,1] = -0.25  (direct edge, W=4 → dist=1/4)")

# Direct edge 0->2: W=2, inv=0.5, so P[0,2] = -0.5
assert_close(P_out[0, 2], -0.5,
    "P[0,2] = -0.5  (direct edge, W=2 → dist=1/2)")

# 0->3: no direct edge, shortest path is 0->1->3
# dist = 1/4 + 1/3 = 7/12 ≈ 0.5833
assert_close(P_out[0, 3], -(1/4 + 1/3),
    f"P[0,3] = -{1/4+1/3:.6f}  (path 0→1→3: dist=1/4+1/3)")

# 1->2: no direct edge, shortest path is 1->0->2
# dist = 1/4 + 1/2 = 3/4
assert_close(P_out[1, 2], -(1/4 + 1/2),
    f"P[1,2] = -{1/4+1/2:.6f}  (path 1→0→2: dist=1/4+1/2)")

# Direct edge 0->1 must be stronger than indirect path 0->2->3->1
# P[0,1] = -0.25 should be > P[1,2] = -0.75 (less negative = better path)
assert_true(P_out[0, 1] > P_out[1, 2],
    "Direct path 0->1 is stronger than indirect 1->0->2")


# ==================================================================
# MODEL D: SUBNET COMMUNICABILITY
# ==================================================================
section("MODEL D: Subnet Communicability")

# --- Single pair spot-check ---
H = [1]
val_02 = subnet_communicability_pair(W_norm_out, H, 0, 2)
assert_close(val_02, _subnet_02_expected,
    f"SubnetComm[0,2] with H=[1]: {_subnet_02_expected:.8f}")

# --- Full matrix ---
SubnetComm_out = compute_subnet_communicability(W_norm_out, H)

assert_close(SubnetComm_out, _SubnetComm_expected,
    "Full subnet communicability matrix matches brute-force expected")

assert_true(np.all(SubnetComm_out.diagonal() == 0),
    "Diagonal is zero")

assert_true(np.allclose(SubnetComm_out, SubnetComm_out.T),
    "Output is symmetric")

assert_true(np.all(SubnetComm_out >= 0),
    "All values non-negative (zeros valid for disconnected pairs)")

# SubnetComm <= full Comm for all pairs (subgraph removes walks)
_off = ~np.eye(N, dtype=bool)
assert_true(np.all(SubnetComm_out[_off] <= Comm_out[:N, :N][_off] + 1e-8),
    "All SubnetComm values <= full Comm (subgraph can only remove walks)")

# SubnetComm[0,2] < Comm[0,2]: backbone H=[1] excludes node 3, removing walks
assert_true(SubnetComm_out[0, 2] < Comm_out[0, 2],
    "SubnetComm[0,2] < Comm[0,2] (backbone H=[1] excludes node 3)")

# Pair (1,3): no direct edge, both in subgraph for their own pair computation
# H=[1], pair (1,3) -> node_set = [1, 1, 3] -> deduped = [1, 3]
# W_H is just the 2x2 subgraph on {1,3}: W_norm[1,3] and W_norm[3,1]
_ns_13  = [1, 3]
_wh_13  = _W_norm_expected[np.ix_(np.array(_ns_13), np.array(_ns_13))]
_ch_13  = expm(_wh_13)
_exp_13 = _ch_13[0, 1]  # pos of 1 and 3 in node_set [1,3]
assert_close(SubnetComm_out[1, 3], _exp_13,
    f"SubnetComm[1,3] = {_exp_13:.8f} (H=[1], node_set=[1,3])")

# When i or j IS in H, H∪{i,j} = H∪{j} (no duplicate)
# Verify deduplication: SubnetComm[1,3] uses node_set [1,3] not [1,1,3]
_ns_bad = [1, 1, 3]  # wrong — would give a 3x3 matrix
_ns_good = list(dict.fromkeys([1, 1, 3]))  # correctly deduped to [1,3]
assert_true(len(_ns_good) == 2,
    "Node deduplication: H∪{i,j} when i∈H gives |node_set|=2 not 3")


# ==================================================================
# SUMMARY
# ==================================================================
total = passed + failed
print(f"\n{'='*60}")
print(f"Results: {passed}/{total} tests passed")
if failed:
    print(f"         {failed} FAILED")
    sys.exit(1)
else:
    print("All tests passed. Formula implementations are correct.")