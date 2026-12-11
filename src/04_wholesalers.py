"""Q2: are wholesale buyers structurally different from other customers?

Assumption: a customer is a wholesaler if their mean units per order line
is in the top 10% of customers (robustness: top 5% and top 20%).
Compares degree and global PageRank (Mann-Whitney U, Cliff's delta) and
community membership (chi-square, Cramér's V).

Reads data/clean.csv.gz and results/customer_labels.csv (run 03 first).
Writes the "q2" section of results/results.json and fig_wholesalers.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr

import common as c

MAIN_TOP = 0.10
ROBUST_TOPS = [0.05, 0.20]


def compare(is_w, deg, pr, com):
    """All Q2 tests for one wholesaler definition (boolean mask is_w)."""
    out = {"n_wholesale": int(is_w.sum()), "n_other": int((~is_w).sum())}
    for name, x in [("degree", deg), ("pagerank", pr)]:
        a, b = x[is_w], x[~is_w]
        out[f"{name}_median_wholesale"] = float(np.median(a))
        out[f"{name}_median_other"] = float(np.median(b))
        # Mann-Whitney U: rank-based test of whether one group tends to be larger; no normality assumed
        out[f"{name}_p"] = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
        out[f"{name}_cliffs_delta"] = float(c.cliffs_delta(a, b))
    # chi-square over the large communities only (pooled "small" group has
    # too few customers for the chi-square approximation)
    keep = com > 0
    table = pd.crosstab(is_w[keep], com[keep])
    # chi-square test of independence: wholesaler flag (2 rows) vs community (columns)
    chi2, p, dof, _ = chi2_contingency(table.values, correction=False)
    out.update({"community_chi2": float(chi2), "community_dof": int(dof),
                "community_p": float(p), "community_cramers_v": c.cramers_v(table.values)})
    # share of each group in each community (columns = communities)
    out["community_share_wholesale"] = (table.loc[True] / table.loc[True].sum()).round(4).to_dict()
    out["community_share_other"] = (table.loc[False] / table.loc[False].sum()).round(4).to_dict()
    return out


def plot(is_w, deg, pr, slide):
    """Boxplots of degree and PageRank, wholesalers vs other customers."""
    plt = c.style(slide)
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5) if slide else (3.4, 2.4),
                             constrained_layout=True)
    for ax, x, lab in [(axes[0], deg, "degree (distinct products)"),
                       (axes[1], pr * len(pr), "PageRank $\\times$ |U|")]:
        bp = ax.boxplot([x[is_w], x[~is_w]], widths=0.55, patch_artist=True,
                        showfliers=False, medianprops={"color": "#1f1e1d", "lw": 3 if slide else 1})
        for patch, col in zip(bp["boxes"], [c.ORANGE, c.BLUE]):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        ax.set_xticks([1, 2], ["wholesale", "other"])
        ax.set_yscale("log")
        # plain-number tick labels (1, 3, 10, ...) instead of powers of ten
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
        ax.yaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylabel(lab)
    if slide:
        fig.suptitle("Wholesalers buy fewer distinct products and rank lower",
                     fontsize=28)
    c.savefig(fig, "fig_wholesalers", slide)
    plt.close(fig)


def main():
    """Run Q2: flag wholesalers, test degree, PageRank and community differences."""
    df = c.load_clean()
    B, customers, products = c.biadjacency(df)
    nU = B.shape[0]
    deg = np.asarray(B.sum(axis=1)).ravel()

    # Global PageRank on the bipartite graph (damping 0.85, uniform restart).
    pr_all = c.pagerank(c.full_adjacency(B), alpha=0.85)
    # Undirected graph: stationary pi_i = k_i / 2m (alpha -> 1), so PageRank should track degree
    pr = pr_all[:nU] / pr_all[:nU].sum()   # renormalize over customers only

    # --- wholesaler flag and community labels
    # wholesale signal: mean units per order line for each customer
    units = df.groupby("CustomerID")["Quantity"].mean().loc[customers].to_numpy()
    labels = pd.read_csv(c.ROOT / "results" / "customer_labels.csv").set_index("CustomerID")
    com = labels.loc[customers, "community"].to_numpy()
    # pool communities with < 1% of customers so chi-square counts are not tiny
    sizes = np.bincount(com)
    com = np.where(sizes[com] >= 0.01 * nU, com + 1, 0)   # 0 = "small", else C1.. labels

    # --- tests for the main (top 10%) and robustness cutoffs
    out = {"definition": "mean units per line in top 10% of customers",
           # Spearman rho = Pearson correlation of the ranks; checks PageRank against degree
           "spearman_degree_pagerank": float(spearmanr(deg, pr).statistic)}
    for top in [MAIN_TOP] + ROBUST_TOPS:
        # threshold = (1 - top) quantile, e.g. the 90th percentile for the top 10%
        cut = np.quantile(units, 1 - top)
        is_w = units >= cut
        res = compare(is_w, deg, pr, com)
        res["units_cutoff"] = float(cut)
        out[f"top{int(top * 100)}"] = res
    c.save_results("q2", out)
    is_w = units >= out["top10"]["units_cutoff"]
    for slide in (False, True):
        plot(is_w, deg, pr, slide)

    r = out["top10"]
    print(f"Q2: {r['n_wholesale']} wholesalers (>= {r['units_cutoff']:.1f} units/line); "
          f"median degree {r['degree_median_wholesale']:.0f} vs {r['degree_median_other']:.0f} "
          f"(delta = {r['degree_cliffs_delta']:.2f}, p = {r['degree_p']:.1e})")
    print(f"Q2: PageRank delta = {r['pagerank_cliffs_delta']:.2f}; community Cramér's V = "
          f"{r['community_cramers_v']:.2f} (p = {r['community_p']:.1e})")


if __name__ == "__main__":
    main()
