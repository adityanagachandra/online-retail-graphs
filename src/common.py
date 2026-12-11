"""Shared helpers: graph building, modularity, (personalized) PageRank,
ranking metrics, bootstrap intervals and effect sizes.

Notation (used in the paper too):
  B   |U| x |V| biadjacency matrix, B[u, v] = 1 if customer u bought product v
  A   full adjacency matrix [[0, B], [B^T, 0]], n = |U| + |V| nodes
  k   node degrees, m = |E| number of edges

Reads data/<name> (cleaned purchase lines); writes results/results.json and
the figure files in results/figures/.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "results.json"
FIGS = ROOT / "results" / "figures"
SEED = 168  # one fixed seed for every random step


# ---------------------------------------------------------------- data / io

def load_clean(name="clean.csv.gz"):
    """Read a cleaned purchase table from data/ (codes kept as strings)."""
    df = pd.read_csv(ROOT / "data" / name, dtype={"InvoiceNo": str, "StockCode": str},
                     parse_dates=["InvoiceDate"])
    return df


def save_results(section, values):
    """Merge one section of numbers into results/results.json."""
    RESULTS.parent.mkdir(exist_ok=True)
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res[section] = values
    RESULTS.write_text(json.dumps(res, indent=2, default=float))


def load_results():
    """Read the whole results/results.json."""
    return json.loads(RESULTS.read_text())


# ------------------------------------------------------------------- graphs

def biadjacency(df):
    """Build the 0/1 matrix B from purchase lines.

    Returns B (csr), the customer ids (row order) and stock codes (column order).
    """
    # One edge per (customer, product) pair: B is 0/1, repeat purchases count once.
    edges = df[["CustomerID", "StockCode"]].drop_duplicates()
    customers = np.sort(edges["CustomerID"].unique())
    products = np.sort(edges["StockCode"].unique())
    # Map ids to matrix positions: row u for customer, column v for product.
    rows = np.searchsorted(customers, edges["CustomerID"].to_numpy())
    cols = np.searchsorted(products, edges["StockCode"].to_numpy())
    # B[u, v] = 1 for each edge; sparse, since density is under 2%.
    B = sp.csr_matrix((np.ones(len(edges)), (rows, cols)),
                      shape=(len(customers), len(products)))
    return B, customers, products


def full_adjacency(B):
    """A = [[0, B], [B^T, 0]]: customers are nodes 0..|U|-1, products follow."""
    # None blocks are zeros: no customer-customer or product-product edges.
    return sp.bmat([[None, B], [B.T, None]], format="csr")


# --------------------------------------------------------------- modularity

def newman_modularity(A, labels):
    """Newman modularity Q = sum_c [ L_c/m - (d_c / 2m)^2 ].

    L_c = edges inside community c, d_c = total degree of community c.
    A is a symmetric 0/1 sparse matrix, labels[i] = community of node i.
    """
    A = sp.csr_matrix(A)
    labels = np.asarray(labels)
    k = np.asarray(A.sum(axis=1)).ravel()
    m = k.sum() / 2
    Q = 0.0
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        # L_c: each internal edge appears twice in the symmetric A, so halve.
        L_c = A[idx][:, idx].sum() / 2
        d_c = k[idx].sum()
        # observed fraction of edges inside c minus expected fraction (d_c / 2m)^2
        Q += L_c / m - (d_c / (2 * m)) ** 2
    return Q


def barber_modularity(B, cu, cv):
    """Barber's bipartite modularity.

    Q_B = (1/m) sum_u sum_v (B_uv - k_u k_v / m) delta(c_u, c_v),
    with u over customers, v over products, m = number of edges.
    cu[u] = community of customer u, cv[v] = community of product v.
    Per community c this is  e_c/m - (K_c^U K_c^V)/m^2,  where e_c = edges
    inside c and K_c^U, K_c^V = summed degrees of its customers / products.
    """
    B = sp.csr_matrix(B)
    cu, cv = np.asarray(cu), np.asarray(cv)
    ku = np.asarray(B.sum(axis=1)).ravel()
    kv = np.asarray(B.sum(axis=0)).ravel()
    m = B.sum()
    Q = 0.0
    for c in np.union1d(cu, cv):
        iu, iv = np.flatnonzero(cu == c), np.flatnonzero(cv == c)
        # e_c = sum of B_uv over customers u and products v both in c (observed)
        e_c = B[iu][:, iv].sum()
        # observed e_c/m minus expected K_c^U K_c^V / m^2 (the k_u k_v / m null model, summed over c)
        Q += e_c / m - ku[iu].sum() * kv[iv].sum() / m ** 2
    return Q


# ----------------------------------------------------------------- PageRank

def transition_matrix(A):
    """P = D^{-1} A, the random-walk matrix (row i = where a walker at i goes)."""
    k = np.asarray(A.sum(axis=1)).ravel()
    # P_ij = A_ij / k_i: from i, step to each neighbour with probability 1/k_i.
    return sp.diags(1.0 / k) @ A


def walk_step(P, x):
    """One random-walk step: x_{t+1} = P^T x_t (x is a probability vector)."""
    return P.T @ x


def pagerank(A, alpha=0.85, restart=None, tol=1e-8, max_iter=1000):
    """(Personalized) PageRank by power iteration.

    Solves pi = (1 - alpha) * s + alpha * P^T pi, with P = D^{-1} A.
    restart s: None gives the uniform vector (global PageRank); a vector,
    or an n x b matrix (one column per walker), gives personalized PageRank.
    Stops when the L1 change of every column is below tol.
    """
    n = A.shape[0]
    # Store P^T once, since the update multiplies by P^T every iteration.
    PT = transition_matrix(A).T.tocsr()
    # Restart vector s: uniform 1/n for global PageRank, e_u for personalized.
    s = np.full(n, 1.0 / n) if restart is None else np.asarray(restart, dtype=float)
    pi = s.copy()
    for _ in range(max_iter):
        # pi <- (1 - alpha) s + alpha P^T pi: restart with prob 1 - alpha, else take one walk step
        new = (1 - alpha) * s + alpha * (PT @ pi)
        # converged when the L1 change ||pi_new - pi||_1 < tol for every walker (column)
        if np.abs(new - pi).sum(axis=0).max() < tol:
            return new
        pi = new
    return pi


# ------------------------------------------------------------------ metrics

def recall_at_k(ranked, truth, k):
    """Recall@K = |top-K ∩ truth| / |truth|."""
    truth = set(truth)
    # hits in the top K, divided by the number of true new products
    return len(set(ranked[:k]) & truth) / len(truth)


def ndcg_at_k(ranked, truth, k):
    """NDCG@K with binary relevance: DCG = sum_{hits at rank r} 1/log2(r+1),
    divided by the best possible DCG with min(|truth|, K) hits."""
    truth = set(truth)
    # DCG: a hit at 0-based position r is worth 1 / log2(r + 2), so rank 1 counts 1
    dcg = sum(1 / np.log2(r + 2) for r, item in enumerate(ranked[:k]) if item in truth)
    # IDCG: the DCG if every top slot were a hit (best case), so NDCG is in [0, 1]
    idcg = sum(1 / np.log2(r + 2) for r in range(min(len(truth), k)))
    return dcg / idcg


def bootstrap_ci(values, n_boot=1000, seed=SEED, level=0.95):
    """Percentile bootstrap CI of the mean, resampling customers with replacement."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    # n_boot resamples of the customers, drawn with replacement
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    # 95% interval = 2.5th and 97.5th percentiles of the resampled means
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(values.mean()), float(lo), float(hi)


# ------------------------------------------------------------- effect sizes

def cliffs_delta(x, y):
    """Cliff's delta = P(X > Y) - P(X < Y), from the Mann-Whitney U statistic:
    delta = 2 U / (n_x n_y) - 1, where U counts pairs with x > y (ties 1/2)."""
    from scipy.stats import mannwhitneyu
    U = mannwhitneyu(x, y, alternative="two-sided").statistic
    # U / (n_x n_y) = P(X > Y) + P(X = Y)/2, so delta = 2 U/(n_x n_y) - 1 is in [-1, 1]
    return 2 * U / (len(x) * len(y)) - 1


def cramers_v(table):
    """Cramér's V = sqrt( chi2 / (n (min(r, c) - 1)) ) for an r x c table."""
    from scipy.stats import chi2_contingency
    table = np.asarray(table)
    # chi2 = sum over cells (observed - expected)^2 / expected, expected = row total x col total / n
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.sum()
    # divide by its maximum n (min(r, c) - 1) so V is in [0, 1]
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


# ------------------------------------------------------------------ figures

def style(slide=False):
    """Matplotlib settings: small fonts for the paper, large for slides.

    Slide figures are 13.33 x 7.5 in (a 16:9 slide), so 24 pt text is 24 pt
    when shown full-screen.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    base = 24 if slide else 8
    plt.rcParams.update({
        "font.size": base, "axes.titlesize": base + (4 if slide else 1),
        "axes.labelsize": base, "xtick.labelsize": base - (2 if slide else 1),
        "ytick.labelsize": base - (2 if slide else 1), "legend.fontsize": base - (2 if slide else 1),
        "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "DejaVu Sans", "svg.hashsalt": "x",
    })
    return plt


def savefig(fig, name, slide=False):
    """Paper figures -> results/figures/<name>.pdf and .png;
    slide figures -> results/figures/slides/<name>.png."""
    out = FIGS / "slides" if slide else FIGS
    out.mkdir(parents=True, exist_ok=True)
    meta_png = {"Software": None}
    if slide:
        fig.savefig(out / f"{name}.png", dpi=150, metadata=meta_png)
    else:
        fig.savefig(out / f"{name}.pdf", metadata={"Creator": None, "Producer": None})
        fig.savefig(out / f"{name}.png", dpi=200, metadata=meta_png)


BLUE, GREY, ORANGE = "#1f5fe0", "#8a8580", "#d9822b"
