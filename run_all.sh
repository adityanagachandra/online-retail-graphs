#!/usr/bin/env bash
# Reproduce every number, figure and the paper from the raw data.
# Usage: bash run_all.sh   (needs data/Online Retail.xlsx, see data/README.md)
set -euo pipefail
cd "$(dirname "$0")"

# start from a clean state: remove all generated outputs
rm -rf results data/clean.csv.gz data/clean_unmatched.csv.gz
mkdir -p results

python3 src/01_clean.py           # cleaning + cancellation matching
python3 src/02_graph.py           # bipartite graph, statistics, degree plot
python3 src/03_rfm_communities.py # Q1: communities vs RFM segments
python3 src/04_wholesalers.py     # Q2: wholesale buyers
python3 src/05_predict.py         # Q3: personalized PageRank evaluation
python3 src/06_numbers.py         # results.json -> numbers.tex for the paper
python3 src/07_reports.py         # results.json -> README, project page, slide notes
python3 -m pytest -q tests        # toy examples checked by hand

# copy generated numbers and figures into the paper and build it
mkdir -p paper/figures docs
cp results/numbers.tex paper/numbers.tex
cp results/figures/*.pdf paper/figures/
if command -v pdflatex >/dev/null; then
  (cd paper && pdflatex -interaction=nonstopmode main.tex >/dev/null \
            && bibtex main >/dev/null \
            && pdflatex -interaction=nonstopmode main.tex >/dev/null \
            && pdflatex -interaction=nonstopmode main.tex >/dev/null)
  rm -f paper/*.aux paper/*.log paper/*.out paper/*.blg paper/*.bbl
  cp paper/main.pdf docs/paper.pdf
  cp results/figures/fig_communities_rfm.png results/figures/fig_prediction.png docs/
fi
echo "done: results/results.json, results/figures/, paper/main.pdf"
