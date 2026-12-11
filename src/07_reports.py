"""Write the text outputs that quote numbers, all filled from results.json:
  docs/index.html          GitHub Pages front page
  README.md                repository front page with the results table
  results/slides_inputs.md numbers and method notes for the slide deck
Nothing here is typed by hand: every number is read from results/results.json.
"""
import common as c

REPO = "https://github.com/adityanagachandra/online-retail-graphs"
PAGES = "https://adityanagachandra.github.io/online-retail-graphs/"
PAPER = PAGES + "paper.pdf"
SLIDES = "https://claude.ai/artifact/GDnru12WrSEETQaawGLtda"

r = c.load_results()
g, cl, mt, q1, q2, q3 = r["graph"], r["cleaning"], r["matching"], r["q1"], r["q2"], r["q3"]
w = q2["top10"]
cuts = {x["cutoff"]: x for x in q3["cutoffs"]}
main = cuts[q3["main_cutoff"]]
NAMES = {"2011-09-01": "train to Aug, test Sep-Oct", "2011-10-01": "train to Sep, test Oct-Nov",
         "2011-11-01": "train to Oct, test Nov-9 Dec"}


def n(x):
    """Integer with thousands separators."""
    return f"{int(round(x)):,}"


def ci(d, k=3):
    """Format {mean, lo, hi} as 'mean [lo, hi]'."""
    return f"{d['mean']:.{k}f} [{d['lo']:.{k}f}, {d['hi']:.{k}f}]"


def lift(res):
    """Relative Recall@10 gain of PPR over popularity for one cutoff."""
    m = res["metrics"]
    return m["ppr"]["recall@10"]["mean"] / m["popularity"]["recall@10"]["mean"] - 1


lifts = [lift(x) for x in q3["cutoffs"]]
lift_txt = f"{100 * min(lifts):.0f}-{100 * max(lifts):.0f}%"
pm = main["metrics"]

# ------------------------------------------------------------------ site
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Uncovering graph structures on online retail data</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500&family=Geist:wght@400;600&display=swap" rel="stylesheet">
<style>
  body {{ background: #faf9f5; color: #1f1e1d; margin: 0;
         font: 17px/1.65 Geist, system-ui, -apple-system, "Segoe UI", sans-serif; }}
  main {{ max-width: 760px; margin: 0 auto; padding: 64px 24px 96px; }}
  h1, h2 {{ font-family: Newsreader, Georgia, "Times New Roman", serif; font-weight: 500; line-height: 1.2; }}
  h1 {{ font-size: 2.4rem; margin: 0 0 12px; }}
  h2 {{ font-size: 1.5rem; margin: 56px 0 12px; }}
  .authors {{ color: #5e5d59; margin: 0 0 40px; }}
  a {{ color: #1f5fe0; }}
  .links a {{ margin-right: 24px; font-weight: 600; }}
  .result {{ border-left: 3px solid #1f5fe0; padding: 4px 0 4px 18px; margin: 24px 0; }}
  .result b {{ display: block; }}
  figure {{ margin: 32px 0; }}
  figure img {{ width: 100%; height: auto; }}
  figcaption {{ color: #5e5d59; font-size: 0.92rem; margin-top: 8px; }}
</style>
</head>
<body>
<main>
<h1>Uncovering graph structures on online retail data</h1>
<p class="authors">Aditya Nagachandra, Marcela Valdiva, Sabreen Shrestha, Yiwei Yin<br>
Department of Mathematics, UCLA &middot; MATH 168, Fall 2026</p>
<p class="links"><a href="paper.pdf">Paper (PDF)</a><a href="{REPO}">Code</a><a href="{SLIDES}">Slides</a></p>

<h2>Abstract</h2>
<p>We model one year of sales from a UK online gift retailer as a bipartite network of
{n(g['customers'])} customers and {n(g['products'])} products joined by {n(g['edges'])} purchase edges.
Using modularity, PageRank and random walks, we ask whether customers form shopping communities,
how wholesale buyers sit in the network, and whether a random walk can predict a customer's next purchases.
Every number comes from the public UCI Online Retail dataset and a short, tested code base.</p>

<h2>Three results</h2>
<div class="result"><b>Communities are not spending segments.</b>
Louvain communities reach bipartite modularity Q<sub>B</sub> = {q1['Q_B']:.3f}, yet agree with RFM spending
segments almost not at all (adjusted Rand index {q1['ari_rfm']:.3f}, NMI {q1['nmi_rfm']:.3f}).</div>
<div class="result"><b>Wholesalers buy narrowly.</b>
The top 10% of customers by units per line buy a median of {n(w['degree_median_wholesale'])} distinct products,
against {n(w['degree_median_other'])} for everyone else (Cliff's &delta; = {w['degree_cliffs_delta']:.2f}).</div>
<div class="result"><b>Random walks beat best-sellers.</b>
Personalized PageRank raises Recall@10 over recommending popular products by {lift_txt} across three
train/test splits ({pm['ppr']['recall@10']['mean']:.3f} vs {pm['popularity']['recall@10']['mean']:.3f}
when training through September).</div>

<figure><img src="fig_communities_rfm.png" alt="Heatmap: each RFM segment spreads across all graph communities">
<figcaption>Each RFM segment's customers spread across all large communities: the two groupings are nearly independent.</figcaption></figure>
<figure><img src="fig_prediction.png" alt="Bar chart: Recall@10 of personalized PageRank and two popularity baselines">
<figcaption>Recall@10 with 95% bootstrap intervals for three test windows. Personalized PageRank is ahead in every window.</figcaption></figure>

<h2>Data</h2>
<p>Daqing Chen, <a href="https://doi.org/10.24432/C5BW33">Online Retail</a>, UCI Machine Learning Repository (2015).</p>
</main>
</body>
</html>
"""
(c.ROOT / "docs").mkdir(exist_ok=True)
(c.ROOT / "docs" / "index.html").write_text(html)

# ---------------------------------------------------------------- README
rows = "\n".join(
    f"| {NAMES[x['cutoff']]} | {n(x['eval_customers'])} | {ci(x['metrics']['ppr']['recall@10'])} | "
    f"{ci(x['metrics']['popularity']['recall@10'])} | {ci(x['metrics']['rfm']['recall@10'])} |"
    for x in q3["cutoffs"])
readme = f"""# Uncovering graph structures on online retail data

MATH 168 final project (UCLA), Group 9: Aditya Nagachandra, Marcela Valdiva, Sabreen Shrestha, Yiwei Yin.

We model the UCI Online Retail data (one year of sales from a UK gift retailer) as a bipartite
customer-product graph and answer three questions with modularity, PageRank and random walks.

- Paper: [paper/main.pdf](paper/main.pdf) ([web]({PAPER}))
- Project page: {PAGES}

## Results

| | |
|---|---|
| Customers / products / edges | {n(g['customers'])} / {n(g['products'])} / {n(g['edges'])} |
| Q1 communities: number, bipartite modularity Q_B | {q1['n_communities']}, {q1['Q_B']:.3f} |
| Q1 agreement with RFM segments: ARI, NMI | {q1['ari_rfm']:.3f}, {q1['nmi_rfm']:.3f} |
| Q2 median degree, wholesalers vs others | {n(w['degree_median_wholesale'])} vs {n(w['degree_median_other'])} (Cliff's delta {w['degree_cliffs_delta']:.2f}) |
| Q2 community association (Cramer's V) | {w['community_cramers_v']:.2f} |

Q3, Recall@10 with 95% bootstrap intervals:

| Split | Customers | Personalized PageRank | Popularity | RFM-segment popularity |
|---|---|---|---|---|
{rows}

## How to run

```bash
pip install -r requirements.txt
# put "Online Retail.xlsx" in data/ (see data/README.md)
bash run_all.sh
```

`run_all.sh` deletes all generated files, reruns every step with fixed seeds, runs the tests and
rebuilds the paper (if `pdflatex` is installed). All numbers land in `results/results.json`;
the paper reads them from `results/numbers.tex`.

## Layout

```
src/01_clean.py            cleaning and cancellation matching
src/02_graph.py            bipartite graph, statistics, degree plot
src/03_rfm_communities.py  Q1: Louvain communities, bipartite modularity, RFM, ARI/NMI
src/04_wholesalers.py      Q2: wholesale buyers, degree, PageRank, tests
src/05_predict.py          Q3: personalized PageRank vs popularity baselines
src/06_numbers.py          results.json -> numbers.tex
src/07_reports.py          results.json -> README, project page, slide notes
src/common.py              modularity, PageRank, metrics, effect sizes
tests/test_common.py       hand-computed toy examples
paper/                     PNAS-format paper
docs/                      GitHub Pages site
```

## Data

Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

Code: MIT license.
"""
(c.ROOT / "README.md").write_text(readme)

# ----------------------------------------------------------- slide notes
def pr_med(x):
    """Rescale a PageRank value by |U| so that 1 means an average customer."""
    return x * g["customers"]


q3_lines = []
for x in q3["cutoffs"]:
    m = x["metrics"]
    q3_lines.append(f"**{NAMES[x['cutoff']]}** ({n(x['eval_customers'])} customers, median {n(x['truth_median_size'])} new products each)\n\n"
                    "| Metric | Personalized PageRank | Popularity | RFM-segment popularity |\n|---|---|---|---|\n" +
                    "\n".join(f"| {k.replace('recall', 'Recall').replace('ndcg', 'NDCG')} | {ci(m['ppr'][k])} | {ci(m['popularity'][k])} | {ci(m['rfm'][k])} |"
                              for k in ["recall@5", "recall@10", "recall@20", "ndcg@5", "ndcg@10", "ndcg@20"]) +
                    f"\n\nPaired difference in Recall@10, PPR minus popularity: {ci(x['diff_ppr_pop_recall@10'], 4)}; "
                    f"PPR minus RFM-segment popularity: {ci(x['diff_ppr_rfm_recall@10'], 4)}.\n")
sens = q3["alpha_sensitivity"]["metrics"]["ppr"]
prof = "\n".join(f"| S{p['segment'] + 1} | {n(p['size'])} | {p['recency']:g} | {p['frequency']:g} | {p['monetary']:,.0f} |"
                 for p in q1["segment_profile"])
coms = "\n".join(f"| C{p['community']} | {n(p['customers'])} | {n(p['products'])} | {100 * p['uk_share']:.0f}% | {'; '.join(t.title() for t in p['top_products'])} |"
                 for p in q1["community_profile"])
w5, w20 = q2["top5"], q2["top20"]

u = g["unmatched"]
rows_def = [("Customers \\|U\\|", "customers", n), ("Products \\|V\\|", "products", n), ("Edges \\|E\\|", "edges", n),
            ("Density", "density", lambda x: f"{100 * x:.2f}%"), ("Connected components", "components", n),
            ("Invoices", "invoices", n), ("Countries", "countries", n),
            ("Lines from the UK", "uk_line_share", lambda x: f"{100 * x:.1f}%"),
            ("Customer degree median", "cust_deg_median", n), ("Customer degree max", "cust_deg_max", n),
            ("Customer degree mean", "cust_deg_mean", lambda x: f"{x:.1f}"),
            ("Product degree median", "prod_deg_median", n), ("Product degree max", "prod_deg_max", n),
            ("Median orders per customer", "orders_per_customer_median", n),
            ("Median units per line", "units_per_line_median", n),
            ("Top 10% products' share of edges", "top10pct_product_edge_share", lambda x: f"{100 * x:.1f}%")]
table = "| | Before matching (= progress update) | After matching (used) |\n|---|---|---|\n" + "\n".join(
    f"| {lab} | {fmt(u[key])} | {fmt(g[key])} |" for lab, key, fmt in rows_def)

slides = f"""# Slide inputs (real numbers)

Every number below is generated by `src/07_reports.py` from `results/results.json`, from the real
UCI Online Retail file. Definitions match `src/common.py` and the paper.

## Data slide

| Step | Lines |
|---|---|
| Raw invoice lines | {n(cl['lines_raw'])} |
| No CustomerID | -{n(cl['removed_no_customer'])} ({100 * cl['removed_no_customer'] / cl['lines_raw']:.1f}%) |
| Cancellation lines | -{n(cl['removed_cancellations'])} |
| Non-product lines (postage, manual, fees) | -{n(cl['removed_non_product'])} |
| Non-positive quantity or price | -{n(cl['removed_nonpositive'])} |
| **Clean (matches the progress update)** | **{n(cl['lines_clean'])}** |
| After cancellation matching | {n(mt['lines_after_matching'])} |

Cancellation matching (rule: remove q units from the most recent earlier purchase of the same product
by the same customer with at least q units): {n(mt['matched'])} of {n(mt['cancel_lines'])} cancellations matched
({100 * mt['matched'] / mt['cancel_lines']:.1f}%); {n(mt['unmatched_product'])} product cancellations unmatched;
{n(mt['unmatched_non_product'])} were non-product codes (discount, postage, manual). Removed {n(mt['units_removed'])} units,
{n(mt['lines_zeroed'])} lines dropped to zero. Largest line before / after: {n(mt['max_line_units_before'])} / {n(mt['max_line_units_after'])} units.

{table}

Projection toy check: the top product (degree {n(g['prod_deg_max_unmatched'])} before matching) would add
{n(g['projection_edges_top_product_unmatched'])} customer-customer edges; after matching (degree {n(g['prod_deg_max'])}) it is {n(g['projection_edges_top_product'])}.

## Results 1: communities vs RFM

- Louvain on the bipartite graph: **{q1['n_communities']} communities** ({q1['n_communities'] - q1['small_communities']} large holding {100 * q1['customers_in_large_communities']:.1f}% of customers, {q1['small_communities']} tiny).
- **Q(bip) = {q1['Q_B']:.3f}** (Barber, computed exactly for the Louvain partition); Newman Q = {q1['Q_newman']:.4f}. Always Q_B >= Q on a bipartite graph.
- Stability over 5 seeds: Q_B {min(q1['Q_B_over_seeds']):.3f} to {max(q1['Q_B_over_seeds']):.3f}, {min(q1['n_communities_over_seeds'])} to {max(q1['n_communities_over_seeds'])} communities, smallest ARI between seeds {q1['ari_between_seeds_min']:.2f}.
- RFM (k = {q1['k_rfm']}, silhouette {q1['silhouette']['4']:.2f}; k = 2 scores {q1['silhouette']['2']:.2f} but only splits active vs lapsed).
- **ARI = {q1['ari_rfm']:.3f}, NMI = {q1['nmi_rfm']:.3f}** against RFM. For every k from 2 to 8: ARI <= {max(q1['ari_rfm_by_k'].values()):.3f}, NMI <= {max(q1['nmi_rfm_by_k'].values()):.3f}.
- Reading: the network groups customers by what they buy, RFM by how much and how recently; the two are almost independent.

| RFM segment | Customers | Median recency (days) | Median frequency | Median monetary (GBP) |
|---|---|---|---|---|
{prof}

| Community | Customers | Products | UK customers | Top products |
|---|---|---|---|---|
{coms}

## Results 2: wholesalers

- Definition (assumption): mean units per order line in the top 10% of customers, i.e. >= {w['units_cutoff']:.1f} units/line.
- n = {n(w['n_wholesale'])} wholesalers, {n(w['n_other'])} others.
- Degree median: **{n(w['degree_median_wholesale'])} vs {n(w['degree_median_other'])}**; Mann-Whitney p = {w['degree_p']:.1e}; **Cliff's delta = {w['degree_cliffs_delta']:.2f}**.
- PageRank median (x |U|): {pr_med(w['pagerank_median_wholesale']):.2f} vs {pr_med(w['pagerank_median_other']):.2f}; p = {w['pagerank_p']:.1e}; Cliff's delta = {w['pagerank_cliffs_delta']:.2f}. Spearman(degree, PageRank) = {q2['spearman_degree_pagerank']:.3f}.
- Community: chi2 = {w['community_chi2']:.1f}, df = {w['community_dof']}, p = {w['community_p']:.3f}, **Cramer's V = {w['community_cramers_v']:.2f}**.
- Community shares (C1-C4), wholesalers: {', '.join(f"{100 * v:.0f}%" for k, v in w['community_share_wholesale'].items() if k != '0')}; others: {', '.join(f"{100 * v:.0f}%" for k, v in w['community_share_other'].items() if k != '0')}.
- Robustness: top 5% (n = {n(w5['n_wholesale'])}, >= {w5['units_cutoff']:.0f} units/line) delta = {w5['degree_cliffs_delta']:.2f}, V = {w5['community_cramers_v']:.2f}; top 20% (n = {n(w20['n_wholesale'])}) delta = {w20['degree_cliffs_delta']:.2f}, V = {w20['community_cramers_v']:.2f}.
- Reading: wholesalers buy a narrow range of products in bulk; PageRank says the same as degree, and their communities barely differ from everyone else's.

## Results 3: prediction

Personalized PageRank alpha = {q3['alpha']}, tolerance 1e-8; 95% bootstrap over customers, 1000 resamples.

{chr(10).join(q3_lines)}
Sensitivity (train to Sep): alpha = 0.5 gives Recall@10 = {ci(sens['recall@10'])}, NDCG@10 = {ci(sens['ndcg@10'])}.

Reading: personalized PageRank beats best-sellers by {lift_txt} in Recall@10 in every split (paired intervals exclude 0);
shorter walks (alpha = 0.5) do better still, because long walks drift toward the degree-proportional stationary distribution, which is popularity.

## Takeaways

- Q1: communities exist (Q_B = {q1['Q_B']:.3f}) but are unrelated to RFM segments (ARI {q1['ari_rfm']:.3f}).
- Q2: wholesalers buy fewer distinct products ({n(w['degree_median_wholesale'])} vs {n(w['degree_median_other'])}, delta {w['degree_cliffs_delta']:.2f}), not different ones (V = {w['community_cramers_v']:.2f}).
- Q3: random walks beat popularity by {lift_txt} in Recall@10.
- Limits: one shop, one year (Christmas season inside the test windows); {n(mt['unmatched_product'] + mt['unmatched_non_product'])} cancellations unmatched;
  Louvain approximates the Q_B optimum and varies by seed; the wholesaler cutoff is a choice (robust at 5% and 20%); edges ignore quantities.

## Method notes for intuitive slides

Each block: the idea in one line, the formula, the deck's toy example, and animation beats.

**Bipartite graph.** Customers on the left, products on the right, an edge per "bought at least once". B is the
|U| x |V| 0/1 table; A = [[0, B], [B^T, 0]]. Animate: invoice lines appear one by one and draw edges; duplicates do not add edges.

**Modularity (in-course).** Q = sum_c [L_c/m - (d_c/2m)^2]: fraction of edges inside groups minus what random wiring
with the same degrees would give. Toy: two triangles joined by one edge, m = 7, each triangle L = 3, d = 7 -> Q = 2(3/7 - 1/4) = 5/14.
Animate: highlight inside edges (6 of 7), then shade the "expected" share 1/4 per triangle.

**Barber's bipartite modularity.** Q_B = (1/m) sum_u sum_v (B_uv - k_u k_v / m) delta(c_u, c_v): the random-wiring
term only pairs a customer with a product. Toy: c1..c4, p1..p4, m = 9, communities {{c1,c2,p1,p2}}, {{c3,c4,p3,p4}}:
inside edges 4 + 4, expected (5*4 + 4*5)/9 -> Q_B = 8/9 - 40/81 = 32/81. Key fact: Q_B - Q = sum_c (K_c^U - K_c^V)^2 / (4m^2) >= 0.
Animate: the null model drawing faint customer-customer "phantom" edges for Newman, then removing them for Barber.

**Louvain.** Repeat: move each node to the neighbour community that raises Q most; then collapse communities into
super-nodes and repeat until nothing improves. Greedy and randomized (seed), so it approximates the optimum.
Animate: nodes hopping between colours, then groups shrinking into single dots.

**RFM.** Recency (days since last purchase), frequency (invoices), monetary (spend); log(1+x), standardize, k-means k = 4.
Animate: customers as points in 3D R-F-M space, k-means centroids moving until stable.

**ARI and NMI.** Toy on four nodes: C = {{1,2 | 3,4}}. Same partition: ARI = 1, NMI = 1. R2 = {{1,3 | 2,4}}: every
contingency cell is 1, ARI = (0 - 2/3)/(2 - 2/3) = -1/2, NMI = 0. Animate: the 2x2 contingency table filling in.

**PageRank (in-course) and personalized PageRank.** pi_u = (1 - alpha) e_u + alpha P^T pi_u, P = D^-1 A: a walker who
returns home to u with probability 1 - alpha each step. Toy (alpha = 1, pure walk) on u-{{p1,p2}}, w-{{p2,p3}}:
step 1 p1 = p2 = 1/2; step 2 u = 3/4, w = 1/4; step 3 p1 = 3/8, p2 = 1/2, p3 = 1/8. Mean walk length before restart
alpha/(1 - alpha): 5.7 steps at 0.85, 1 at 0.5. Odd steps land on products; step 3 = "customers who bought what you
bought also bought". Animate: probability as water flowing along edges, a fraction draining back to u each step.

**Recall@K and NDCG@K.** Recall@10 = hits in top 10 / number of truth items; 4 truth items, 1 hit -> 1/4.
NDCG discounts a hit at rank r by 1/log2(r + 1). Animate: a top-10 list with hits lighting up.

**Bootstrap interval.** Resample the evaluated customers with replacement 1000 times, recompute the mean each time,
take the 2.5% and 97.5% quantiles. Paired version resamples the per-customer difference between two methods.
Animate: a histogram of 1000 resampled means building up, two vertical cut lines.

**Mann-Whitney U and Cliff's delta.** Compare every wholesaler with every other customer: U counts pairs where the
wholesaler is larger (ties 1/2); delta = 2U/(n1 n2) - 1 = P(X > Y) - P(X < Y), from -1 to 1.
Animate: a grid of all pairs coloured by who wins.

**Chi-square and Cramer's V.** Observed vs expected counts in the wholesaler x community table;
V = sqrt(chi2 / (n (min(r, c) - 1))), 0 = no association, 1 = perfect. Animate: bars of observed vs expected per cell.

## Figure files

See `results/figures/slides/`: fig_degrees.png, fig_communities_rfm.png, fig_wholesalers.png, fig_prediction.png
(2000 x 1125 px, 16:9, text at least 24 pt at full-slide size, takeaway in each title).

## Links

- Repository: {REPO}
- Project page: {PAGES}
- Paper PDF: {PAPER}
"""
(c.ROOT / "results" / "slides_inputs.md").write_text(slides)
print("wrote docs/index.html, README.md, results/slides_inputs.md")
