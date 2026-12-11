"""Q1: communities of the bipartite graph versus RFM customer segments.

1. RFM: recency (days since last purchase, snapshot = day after the last
   transaction), frequency (distinct invoices), monetary (sum of
   Quantity x UnitPrice). log1p, standardize, k-means with k = 4.
2. Communities: Louvain (Blondel et al. 2008) on the bipartite graph.
   Louvain maximizes Newman modularity of the graph as a plain graph; we
   then compute Barber's bipartite modularity Q_B of the partition it finds
   exactly by its formula, and report Q_B.
3. Compare the two customer partitions with ARI and NMI.

Reads data/clean.csv.gz. Writes the "q1" section of results/results.json,
results/customer_labels.csv and product_labels.csv (used by 04), and
fig_communities_rfm.
"""
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import common as c

# numpy's Apple Accelerate backend emits spurious matmul RuntimeWarnings
# inside scikit-learn; the results are unaffected, so silence them.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

K_RFM = 4
LOUVAIN_SEEDS = [168, 1, 2, 3, 4]   # the first one is the reported partition


def rfm_table(df, snapshot=None):
    """One row per customer: recency, frequency, monetary."""
    if snapshot is None:
        snapshot = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    g = df.assign(amount=df["Quantity"] * df["UnitPrice"]).groupby("CustomerID")
    return pd.DataFrame({
        # R = days from last purchase to snapshot, F = distinct invoices, M = sum of Quantity x UnitPrice
        "recency": (snapshot - g["InvoiceDate"].max()).dt.days,
        "frequency": g["InvoiceNo"].nunique(),
        "monetary": g["amount"].sum(),
    })


def rfm_segments(rfm, k=K_RFM):
    """k-means on standardized log1p(R, F, M). Segments are renumbered
    0..k-1 by increasing median monetary value so labels are stable."""
    # log1p tames the long tails of F and M; standardizing gives each of R, F, M equal weight in distance
    X = StandardScaler().fit_transform(np.log1p(rfm[["recency", "frequency", "monetary"]]))
    # k-means minimizes the within-cluster sum of squared distances to the centroids
    km = KMeans(n_clusters=k, n_init=10, random_state=c.SEED).fit(X)
    order = rfm.groupby(km.labels_)["monetary"].median().sort_values().index
    relabel = {old: new for new, old in enumerate(order)}
    return np.array([relabel[l] for l in km.labels_]), X


def louvain_partition(B, seed):
    """Louvain on the bipartite graph. Returns community labels for
    customers (rows of B) and products (columns of B)."""
    nU, nV = B.shape
    A = c.full_adjacency(B)
    G = nx.from_scipy_sparse_array(A)
    # Louvain greedily moves nodes, then merges communities, to raise Newman Q; randomized by seed
    comms = nx.algorithms.community.louvain_communities(G, seed=seed)
    labels = np.empty(nU + nV, dtype=int)
    # number communities by decreasing number of customers
    comms = sorted(comms, key=lambda s: -sum(1 for i in s if i < nU))
    for j, s in enumerate(comms):
        labels[list(s)] = j
    return labels[:nU], labels[nU:], A, labels


def plot_heatmap(seg, com, n_com, slide):
    """Heatmap of the share of each RFM segment falling in each community."""
    plt = c.style(slide)
    # Communities with < 1% of customers are pooled into one "small" column.
    sizes = np.bincount(com)
    big = np.flatnonzero(sizes >= 0.01 * len(com))
    com = np.where(np.isin(com, big), com, -1)
    tab = pd.crosstab(pd.Series(seg, name="seg"), pd.Series(com, name="com"))
    tab = tab[[j for j in tab.columns if j >= 0] + ([-1] if (com == -1).any() else [])]
    share = tab.div(tab.sum(axis=1), axis=0)   # row shares: each segment sums to 1
    fig, ax = plt.subplots(figsize=(13.33, 7.5) if slide else (3.4, 2.3),
                           constrained_layout=True)
    im = ax.imshow(share.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(share.shape[1]),
                  [f"C{j+1}" if j >= 0 else "small" for j in share.columns])
    ax.set_yticks(range(share.shape[0]), [f"S{i+1}" for i in share.index])
    ax.set_xlabel("graph community")
    ax.set_ylabel("RFM segment (S1 = lowest spend)")
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v > 0.5 else "#1f1e1d",
                    fontsize=20 if slide else 6)
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    cb.set_label("share of segment")
    if slide:
        ax.set_title("Every RFM segment spreads across all communities")
    c.savefig(fig, "fig_communities_rfm", slide)
    plt.close(fig)


def main():
    """Run Q1: RFM segments, Louvain communities, their agreement, outputs."""
    df = c.load_clean()
    B, customers, products = c.biadjacency(df)

    # --- RFM segments; silhouette for k = 2..8 to justify k
    rfm = rfm_table(df).loc[customers]
    seg, X = rfm_segments(rfm)
    # silhouette s = (b - a) / max(a, b): a = mean distance within own cluster, b = to nearest other cluster
    sil = {k: float(silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=c.SEED)
                                     .fit_predict(X), random_state=c.SEED))
           for k in range(2, 9)}
    # robustness: agreement with communities for every k, not only k = 4
    seg_by_k = {k: rfm_segments(rfm, k)[0] for k in range(2, 9)}
    seg_profile = rfm.groupby(seg).median().round(1)
    seg_profile["size"] = np.bincount(seg)

    # --- Louvain communities, Q_B of the partition, stability over seeds
    runs = []
    for s in LOUVAIN_SEEDS:
        cu, cv, A, lab = louvain_partition(B, s)
        runs.append({"seed": s, "n": int(len(np.unique(lab))),
                     # score the same partition two ways: Barber Q_B (reported) and Newman Q (what Louvain optimized)
                     "Q_B": float(c.barber_modularity(B, cu, cv)),
                     "Q_newman": float(c.newman_modularity(A, lab)),
                     "cu": cu, "cv": cv})
    best = runs[0]
    cu, cv = best["cu"], best["cv"]
    # stability: how well each other seed's customer partition agrees with the reported one
    ari_seeds = [adjusted_rand_score(cu, r["cu"]) for r in runs[1:]]

    # --- describe each community: size, share of UK customers, top products
    country = df.groupby("CustomerID")["Country"].agg(lambda x: x.mode()[0]).loc[customers]
    desc = df.groupby("StockCode")["Description"].agg(lambda x: x.mode()[0]).loc[products]
    kv = np.asarray(B.sum(axis=0)).ravel()
    com_profile = []
    for j in range(best["n"]):
        iv = np.flatnonzero(cv == j)
        top = iv[np.argsort(-kv[iv])[:3]]
        com_profile.append({
            "community": j + 1, "customers": int((cu == j).sum()), "products": int(len(iv)),
            "uk_share": float((country[cu == j] == "United Kingdom").mean()) if (cu == j).any() else None,
            "top_countries": country[cu == j].value_counts().head(3).to_dict(),
            "top_products": [str(d).strip() for d in desc.iloc[top]],
        })

    # --- comparison: ARI / NMI between RFM segments and communities
    out = {
        "k_rfm": K_RFM, "silhouette": sil,
        "segment_profile": seg_profile.reset_index(names="segment").to_dict(orient="records"),
        "n_communities": best["n"], "Q_B": best["Q_B"], "Q_newman": best["Q_newman"],
        "Q_B_over_seeds": [r["Q_B"] for r in runs],
        "n_communities_over_seeds": [r["n"] for r in runs],
        "ari_between_seeds_min": float(min(ari_seeds)),
        # ARI = (RI - E[RI]) / (max RI - E[RI]): pair agreement corrected for chance; 1 identical, ~0 unrelated
        "ari_rfm": float(adjusted_rand_score(seg, cu)),
        # NMI = I(seg; com) / mean(H(seg), H(com)): shared information, 0 = independent, 1 = identical
        "nmi_rfm": float(normalized_mutual_info_score(seg, cu)),
        "community_profile": com_profile,
        "small_communities": int((np.bincount(cu) < 0.01 * len(cu)).sum()),
        "customers_in_large_communities": float(np.isin(cu, np.flatnonzero(np.bincount(cu) >= 0.01 * len(cu))).mean()),
        "ari_rfm_by_k": {k: float(adjusted_rand_score(s_, cu)) for k, s_ in seg_by_k.items()},
        "nmi_rfm_by_k": {k: float(normalized_mutual_info_score(s_, cu)) for k, s_ in seg_by_k.items()},
    }
    # --- write results, label files and figures
    c.save_results("q1", out)
    pd.DataFrame({"CustomerID": customers, "rfm_segment": seg, "community": cu}) \
        .to_csv(c.ROOT / "results" / "customer_labels.csv", index=False)
    pd.DataFrame({"StockCode": products, "community": cv}) \
        .to_csv(c.ROOT / "results" / "product_labels.csv", index=False)
    for slide in (False, True):
        plot_heatmap(seg, cu, best["n"], slide)

    print(f"Q1: {best['n']} communities, Q_B = {best['Q_B']:.4f} (Newman Q = {best['Q_newman']:.4f}); "
          f"vs RFM: ARI = {out['ari_rfm']:.3f}, NMI = {out['nmi_rfm']:.3f}")
    print(f"Q1: Q_B over seeds {np.round(out['Q_B_over_seeds'], 3)}; silhouette {sil}")


if __name__ == "__main__":
    main()
