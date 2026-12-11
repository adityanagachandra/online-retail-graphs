"""Hand-checkable toy examples for the helpers in src/common.py.

Each expected value is computed by hand in the comment next to it.
"""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common as c  # noqa: E402


def adj(n, edges):
    """Symmetric 0/1 adjacency matrix on n nodes from an edge list."""
    rows, cols = zip(*edges)
    A = sp.coo_matrix((np.ones(len(edges)), (rows, cols)), shape=(n, n))
    return (A + A.T).tocsr()


def test_newman_two_triangles():
    # Triangles {0,1,2} and {3,4,5} joined by edge 2-3: m = 7.
    # Each triangle: L = 3, d = 7  ->  Q = 2 (3/7 - (7/14)^2) = 5/14.
    A = adj(6, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)])
    Q = c.newman_modularity(A, [0, 0, 0, 1, 1, 1])
    assert np.isclose(Q, 5 / 14)


def test_barber_bipartite_toy():
    # Customers c1..c4 (rows), products p1..p4 (cols); m = 9 edges.
    # Community 1 = {c1,c2,p1,p2}: e = 4, K^U = 2+3 = 5, K^V = 2+2 = 4.
    # Community 2 = {c3,c4,p3,p4}: e = 4, K^U = 2+2 = 4, K^V = 3+2 = 5.
    # Q_B = (4+4)/9 - (20+20)/81 = 72/81 - 40/81 = 32/81.
    edges = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3), (1, 2)]
    r, k = zip(*edges)
    B = sp.csr_matrix((np.ones(9), (r, k)), shape=(4, 4))
    Q = c.barber_modularity(B, [0, 0, 1, 1], [0, 0, 1, 1])
    assert np.isclose(Q, 32 / 81)


def test_barber_matches_formula_bruteforce():
    # Q_B against the double sum written out literally, on a random graph.
    rng = np.random.default_rng(0)
    B = (rng.random((6, 5)) < 0.5).astype(float)
    B[0, 0] = 1
    cu, cv = rng.integers(0, 2, 6), rng.integers(0, 2, 5)
    ku, kv, m = B.sum(1), B.sum(0), B.sum()
    brute = sum((B[u, v] - ku[u] * kv[v] / m) * (cu[u] == cv[v])
                for u in range(6) for v in range(5)) / m
    assert np.isclose(c.barber_modularity(sp.csr_matrix(B), cu, cv), brute)


def test_ari_nmi_four_nodes():
    C = [0, 0, 1, 1]          # {1,2 | 3,4}
    R1 = [0, 0, 1, 1]         # same partition
    R2 = [0, 1, 0, 1]         # {1,3 | 2,4}
    assert np.isclose(adjusted_rand_score(C, R1), 1)
    assert np.isclose(normalized_mutual_info_score(C, R1), 1)
    assert np.isclose(adjusted_rand_score(C, R2), -0.5)
    assert np.isclose(normalized_mutual_info_score(C, R2), 0)


def test_random_walk_three_steps():
    # Graph: u-p1, u-p2, w-p2, w-p3. Nodes: u=0, w=1, p1=2, p2=3, p3=4.
    # Start at u. Step 1: p1 = p2 = 1/2. Step 2: u = 3/4, w = 1/4.
    # Step 3: p1 = 3/8, p2 = 3/8 + 1/8 = 1/2, p3 = 1/8.
    A = adj(5, [(0, 2), (0, 3), (1, 3), (1, 4)])
    P = c.transition_matrix(A)
    x = np.array([1.0, 0, 0, 0, 0])
    for _ in range(3):
        x = c.walk_step(P, x)
    assert np.allclose(x, [0, 0, 3 / 8, 1 / 2, 1 / 8])


def test_ppr_is_distribution_and_fixed_point():
    A = adj(5, [(0, 2), (0, 3), (1, 3), (1, 4)])
    e = np.eye(5)[:, [0, 1]]           # two walkers at once (columns)
    pi = c.pagerank(A, alpha=0.85, restart=e)
    assert np.allclose(pi.sum(axis=0), 1)
    P = c.transition_matrix(A)
    assert np.allclose(pi, 0.15 * e + 0.85 * (P.T @ pi), atol=1e-7)


def test_projection_edges():
    # A product bought by k customers adds k(k-1)/2 customer-customer edges.
    k = 881
    assert k * (k - 1) // 2 == 387_640


def test_recall_and_ndcg():
    ranked = list("abcdefghij")            # 10 recommendations
    truth = ["c", "x", "y", "z"]           # 4 truth items, 1 hit ("c")
    assert Fraction(c.recall_at_k(ranked, truth, 10)).limit_denominator() == Fraction(1, 4)
    # NDCG@10: hit at rank 3 -> 1/log2(4) = 1/2; ideal = 1 + 1/log2 3 + 1/2 + 1/log2 5.
    ideal = 1 + 1 / np.log2(3) + 1 / 2 + 1 / np.log2(5)
    assert np.isclose(c.ndcg_at_k(ranked, truth, 10), 0.5 / ideal)


def test_cliffs_delta_and_cramers_v():
    assert np.isclose(c.cliffs_delta([3, 4], [1, 2]), 1)      # all pairs x > y
    assert np.isclose(c.cliffs_delta([1, 2], [1, 2]), 0)
    assert np.isclose(c.cramers_v([[10, 0], [0, 10]]), 1)     # perfect association


def test_barber_minus_newman_identity():
    # On a bipartite graph, Q_B - Q = sum_c (K_c^U - K_c^V)^2 / (4 m^2) >= 0,
    # because Newman's null model k_i k_j / 2m also places expected edges
    # between two customers (or two products), which can never be edges.
    rng = np.random.default_rng(1)
    B = (rng.random((8, 6)) < 0.4).astype(float)
    B[:, 0] = 1
    cu, cv = rng.integers(0, 3, 8), rng.integers(0, 3, 6)
    Bs = sp.csr_matrix(B)
    A = c.full_adjacency(Bs)
    QB = c.barber_modularity(Bs, cu, cv)
    QN = c.newman_modularity(A, np.concatenate([cu, cv]))
    m = B.sum()
    gap = sum((B.sum(1)[cu == g].sum() - B.sum(0)[cv == g].sum()) ** 2
              for g in range(3)) / (4 * m ** 2)
    assert np.isclose(QB - QN, gap)
