# Uncovering graph structures on online retail data

MATH 168 final project (UCLA), Group 9: Aditya Nagachandra, Marcela Valdiva, Sabreen Shrestha, Yiwei Yin.

We model the UCI Online Retail data (one year of sales from a UK gift retailer) as a bipartite
customer-product graph and answer three questions with modularity, PageRank and random walks.

- Paper: [paper/main.pdf](paper/main.pdf) ([web](https://adityanagachandra.github.io/online-retail-graphs/paper.pdf))
- Project page: https://adityanagachandra.github.io/online-retail-graphs/

## Results

| | |
|---|---|
| Customers / products / edges | 4,324 / 3,645 / 264,802 |
| Q1 communities: number, bipartite modularity Q_B | 8, 0.206 |
| Q1 agreement with RFM segments: ARI, NMI | 0.007, 0.011 |
| Q2 median degree, wholesalers vs others | 10 vs 39 (Cliff's delta -0.53) |
| Q2 community association (Cramer's V) | 0.05 |

Q3, Recall@10 with 95% bootstrap intervals:

| Split | Customers | Personalized PageRank | Popularity | RFM-segment popularity |
|---|---|---|---|---|
| train to Aug, test Sep-Oct | 1,401 | 0.025 [0.022, 0.029] | 0.021 [0.018, 0.024] | 0.022 [0.020, 0.026] |
| train to Sep, test Oct-Nov | 1,630 | 0.025 [0.022, 0.029] | 0.020 [0.017, 0.023] | 0.023 [0.020, 0.026] |
| train to Oct, test Nov-9 Dec | 1,435 | 0.025 [0.021, 0.029] | 0.019 [0.017, 0.022] | 0.020 [0.017, 0.024] |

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
