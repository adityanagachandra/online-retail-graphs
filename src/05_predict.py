"""Q3: predict each customer's next new products with personalized PageRank.

For each cutoff date: the training graph uses all purchases before the
cutoff, the test window is the next two months. A customer's truth set is
the products they bought in the test window, that exist in the training
graph, and that they had NOT bought before the cutoff. Customers with an
empty truth set are not evaluated.

Methods (each ranks only products the customer has not bought in training):
  ppr        personalized PageRank with restart at the customer (alpha = 0.85)
  popularity training degree of the product
  rfm        popularity within the customer's RFM segment (k-means, k = 4,
             computed on training data only), ties broken by global popularity
Metrics: Recall@K and NDCG@K, K in {5, 10, 20}, with 95% bootstrap intervals
over customers (1000 resamples).

Reads data/clean.csv.gz. Writes the "q3" section of results/results.json
and fig_prediction.
"""
import warnings

import numpy as np
import pandas as pd

import common as c
from importlib import import_module

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
rfm_mod = import_module("03_rfm_communities")   # reuse rfm_table / rfm_segments

CUTOFFS = ["2011-09-01", "2011-10-01", "2011-11-01"]
MAIN_CUTOFF = "2011-10-01"        # train through September, as in the proposal
ALPHA = 0.85
ALPHA_SENSITIVITY = 0.5           # extra run at MAIN_CUTOFF
KS = [5, 10, 20]
CHUNK = 400                       # customers per batched PPR solve


def split(df, cutoff):
    """Training lines before the cutoff, and test lines in the next two months."""
    t0 = pd.Timestamp(cutoff)
    # train = [start, t0), test = [t0, t0 + 2 months): the model never sees the future
    t1 = t0 + pd.DateOffset(months=2)
    return df[df["InvoiceDate"] < t0], df[(df["InvoiceDate"] >= t0) & (df["InvoiceDate"] < t1)]


def ppr_scores(A, nU, rows, alpha):
    """Personalized PageRank for customers `rows`; returns product scores
    (len(rows) x |V|). One column of the restart matrix per customer."""
    n = A.shape[0]
    out = []
    for i in range(0, len(rows), CHUNK):
        r = rows[i:i + CHUNK]
        E = np.zeros((n, len(r)))
        E[r, np.arange(len(r))] = 1.0           # e_u, restart at customer u
        # solves pi_u = (1 - alpha) e_u + alpha P^T pi_u for every customer column at once
        pi = c.pagerank(A, alpha=alpha, restart=E, tol=1e-8)
        out.append(pi[nU:].T)                   # keep product nodes only
    return np.vstack(out)


def top_k(scores, bought_row, k):
    """Indices of the k highest scores, skipping products already bought."""
    s = scores.astype(float).copy()
    s[bought_row] = -np.inf
    return np.argsort(-s, kind="stable")[:k]


def evaluate(df, cutoff, alpha=ALPHA, with_baselines=True):
    """Train on one cutoff, rank products for each customer and score
    Recall@K and NDCG@K for PPR (and the two baselines) with bootstrap CIs."""
    train, test = split(df, cutoff)
    B, customers, products = c.biadjacency(train)
    nU, nV = B.shape
    A = c.full_adjacency(B)
    kv = np.asarray(B.sum(axis=0)).ravel()

    # truth sets: new products in the test window, restricted to training catalog
    pidx = {p: j for j, p in enumerate(products)}
    cidx = {u: i for i, u in enumerate(customers)}
    test = test[test["CustomerID"].isin(cidx) & test["StockCode"].isin(pidx)]
    truth = {}
    for u, items in test.groupby("CustomerID")["StockCode"]:
        i = cidx[u]
        # truth = test-window products minus products already bought in training
        new = {pidx[p] for p in items} - set(B[i].indices)
        if new:
            truth[i] = new
    rows = np.array(sorted(truth))

    # RFM segment popularity: count of segment members who bought each product
    if with_baselines:
        rfm = rfm_mod.rfm_table(train, snapshot=pd.Timestamp(cutoff)).loc[customers]
        seg, _ = rfm_mod.rfm_segments(rfm)
        # seg_pop[s, v] = number of customers in segment s who bought v (column sums of B over s)
        seg_pop = np.vstack([np.asarray(B[seg == s].sum(axis=0)).ravel() for s in range(4)])
        seg_pop = seg_pop + kv / (kv.max() + 1)   # tie-break by global popularity (< 1)

    # --- per-customer rankings and metrics
    ppr = ppr_scores(A, nU, rows, alpha)
    kmax = max(KS)
    per = {m: {f"recall@{k}": [] for k in KS} | {f"ndcg@{k}": [] for k in KS}
           for m in (["ppr", "popularity", "rfm"] if with_baselines else ["ppr"])}
    for j, i in enumerate(rows):
        bought = B[i].indices
        ranked = {"ppr": top_k(ppr[j], bought, kmax)}
        if with_baselines:
            # popularity baseline: rank products by training degree k_v
            ranked["popularity"] = top_k(kv, bought, kmax)
            ranked["rfm"] = top_k(seg_pop[seg[i]], bought, kmax)
        for m, r in ranked.items():
            for k in KS:
                per[m][f"recall@{k}"].append(c.recall_at_k(list(r), truth[i], k))
                per[m][f"ndcg@{k}"].append(c.ndcg_at_k(list(r), truth[i], k))

    # --- summarize: mean and 95% bootstrap interval per method and metric
    res = {"cutoff": cutoff, "alpha": alpha, "train_customers": nU, "train_products": nV,
           "train_edges": int(B.sum()), "eval_customers": len(rows),
           "truth_median_size": float(np.median([len(truth[i]) for i in rows])),
           "metrics": {}}
    for m, d in per.items():
        res["metrics"][m] = {name: dict(zip(["mean", "lo", "hi"], c.bootstrap_ci(v)))
                             for name, v in d.items()}
    if with_baselines:
        # paired bootstrap of the difference PPR - popularity in Recall@10
        # paired: both methods are scored on the same customers, so resample the per-customer differences
        diff = np.array(per["ppr"]["recall@10"]) - np.array(per["popularity"]["recall@10"])
        res["diff_ppr_pop_recall@10"] = dict(zip(["mean", "lo", "hi"], c.bootstrap_ci(diff)))
        diff = np.array(per["ppr"]["recall@10"]) - np.array(per["rfm"]["recall@10"])
        res["diff_ppr_rfm_recall@10"] = dict(zip(["mean", "lo", "hi"], c.bootstrap_ci(diff)))
    return res


def plot(results, slide):
    """Bar chart of Recall@10 with bootstrap intervals, per test window."""
    plt = c.style(slide)
    fig, ax = plt.subplots(figsize=(13.33, 7.5) if slide else (3.4, 2.4),
                           constrained_layout=True)
    methods = [("ppr", "personalized PageRank", c.BLUE),
               ("popularity", "popularity", c.GREY),
               ("rfm", "RFM-segment popularity", c.ORANGE)]
    w = 0.27
    names = {"2011-09-01": "Sep-Oct", "2011-10-01": "Oct-Nov", "2011-11-01": "Nov-Dec"}
    for j, (m, lab, col) in enumerate(methods):
        x = np.arange(len(results)) + (j - 1) * w
        mean = [r["metrics"][m]["recall@10"]["mean"] for r in results]
        lo = [r["metrics"][m]["recall@10"]["lo"] for r in results]
        hi = [r["metrics"][m]["recall@10"]["hi"] for r in results]
        ax.bar(x, mean, w, color=col, label=lab,
               yerr=[np.subtract(mean, lo), np.subtract(hi, mean)],
               capsize=6 if slide else 2, error_kw={"lw": 2 if slide else 0.8})
    ax.set_xticks(range(len(results)), [names[r["cutoff"]] for r in results])
    ax.set_xlabel("test window (trained on all earlier months)")
    ax.set_ylabel("Recall@10")
    # legend in one row above the bars, with head-room so nothing overlaps
    ax.set_ylim(0, 1.3 * max(r["metrics"]["ppr"]["recall@10"]["hi"] for r in results))
    ax.legend(frameon=False, loc="upper center", ncol=3 if slide else 2,
              fontsize=20 if slide else 6)
    if slide:
        ax.set_title("Personalized PageRank beats both popularity baselines")
    c.savefig(fig, "fig_prediction", slide)
    plt.close(fig)


def main():
    """Run Q3 for each cutoff, plus the alpha = 0.5 sensitivity run."""
    df = c.load_clean()
    results = [evaluate(df, cut) for cut in CUTOFFS]
    sens = evaluate(df, MAIN_CUTOFF, alpha=ALPHA_SENSITIVITY, with_baselines=False)
    c.save_results("q3", {"cutoffs": results, "alpha_sensitivity": sens,
                          "main_cutoff": MAIN_CUTOFF, "alpha": ALPHA})
    for slide in (False, True):
        plot(results, slide)
    for r in results:
        m = r["metrics"]
        print(f"Q3 {r['cutoff']}: n = {r['eval_customers']}, Recall@10 PPR "
              f"{m['ppr']['recall@10']['mean']:.3f}, popularity {m['popularity']['recall@10']['mean']:.3f}, "
              f"RFM {m['rfm']['recall@10']['mean']:.3f}")
    print(f"Q3 alpha = {ALPHA_SENSITIVITY}: Recall@10 {sens['metrics']['ppr']['recall@10']['mean']:.3f}")


if __name__ == "__main__":
    main()
