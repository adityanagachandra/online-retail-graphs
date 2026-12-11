"""Build the customer-product bipartite graph and its descriptive statistics.

Computes the statistics of the progress update on the matched data (and |E|
on the unmatched data, to show what cancellation matching changed), and
draws the degree distributions on log-log axes.

Reads data/clean.csv.gz and data/clean_unmatched.csv.gz. Writes the "graph"
section of results/results.json and fig_degrees (paper and slide versions).
"""
import numpy as np
from scipy.sparse.csgraph import connected_components

import common as c


def graph_stats(df):
    """Sizes, density, degree summaries and concentration of the bipartite graph.
    Returns the statistics dict and the customer and product degree vectors."""
    B, customers, products = c.biadjacency(df)
    nU, nV = B.shape
    # m = |E| = sum of B_uv
    m = int(B.sum())
    # k_u = sum_v B_uv (row sums), k_v = sum_u B_uv (column sums)
    ku = np.asarray(B.sum(axis=1)).ravel()   # customer degrees
    kv = np.asarray(B.sum(axis=0)).ravel()   # product degrees
    # components of the full graph A (customers and products together)
    n_comp = connected_components(c.full_adjacency(B), directed=False)[0]
    top = int(np.ceil(0.10 * nV))            # top 10% of products by degree
    return {
        "customers": nU, "products": nV, "edges": m,
        # density = m / (|U| |V|): share of possible customer-product pairs that happened
        "density": m / (nU * nV), "components": int(n_comp),
        "invoices": int(df["InvoiceNo"].nunique()),
        "countries": int(df["Country"].nunique()),
        "uk_line_share": float((df["Country"] == "United Kingdom").mean()),
        "cust_deg_median": float(np.median(ku)), "cust_deg_max": int(ku.max()),
        "cust_deg_mean": float(ku.mean()),
        "prod_deg_median": float(np.median(kv)), "prod_deg_max": int(kv.max()),
        "orders_per_customer_median": float(df.groupby("CustomerID")["InvoiceNo"].nunique().median()),
        "units_per_line_median": float(df["Quantity"].median()),
        # share of all edges that touch the 10% most-bought products
        "top10pct_product_edge_share": float(np.sort(kv)[::-1][:top].sum() / m),
        # edges a unipartite customer projection would get from the top product
        # a product with k buyers links every pair of them in a projection: k (k - 1) / 2 edges
        "projection_edges_top_product": int(kv.max() * (kv.max() - 1) // 2),
        "lines": len(df),
    }, ku, kv


def ccdf(k):
    """Fraction of nodes with degree >= x, for each distinct degree x."""
    x = np.sort(np.unique(k))
    # CCDF P(K >= x); a straight line on log-log axes means a heavy tail
    return x, np.array([(k >= v).mean() for v in x])


def plot_degrees(ku, kv, slide):
    """Log-log degree CCDF for customers and products."""
    plt = c.style(slide)
    fig, ax = plt.subplots(figsize=(13.33, 7.5) if slide else (3.4, 2.5),
                           constrained_layout=True)
    for k, lab, col in [(ku, "customers", c.BLUE), (kv, "products", c.ORANGE)]:
        x, y = ccdf(k)
        ax.loglog(x, y, ".", ms=8 if slide else 2.5, color=col, label=lab)
    ax.set_xlabel("degree $k$")
    ax.set_ylabel("fraction of nodes with degree $\\geq k$")
    ax.legend(frameon=False)
    if slide:
        ax.set_title("Degrees are heavy-tailed: a few hubs, many light buyers")
    c.savefig(fig, "fig_degrees", slide)
    plt.close(fig)


def main():
    """Compute statistics on matched and unmatched data, save them, draw the figure."""
    stats, ku, kv = graph_stats(c.load_clean())
    unmatched, _, _ = graph_stats(c.load_clean("clean_unmatched.csv.gz"))
    stats["unmatched"] = unmatched           # every statistic before matching
    stats["edges_unmatched"] = unmatched["edges"]
    stats["customers_unmatched"] = unmatched["customers"]
    stats["products_unmatched"] = unmatched["products"]
    stats["prod_deg_max_unmatched"] = unmatched["prod_deg_max"]
    stats["projection_edges_top_product_unmatched"] = unmatched["projection_edges_top_product"]
    stats["edges_lost_by_matching"] = unmatched["edges"] - stats["edges"]
    c.save_results("graph", stats)
    for slide in (False, True):
        plot_degrees(ku, kv, slide)
    print(f"|U|={stats['customers']} |V|={stats['products']} |E|={stats['edges']} "
          f"(unmatched |E|={unmatched['edges']}); density={stats['density']:.4f}")
    print(f"customer degree median {stats['cust_deg_median']:.0f}, "
          f"product degree median {stats['prod_deg_median']:.0f}")


if __name__ == "__main__":
    main()
