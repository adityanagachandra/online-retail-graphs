# Data

The raw data are not stored in this repository.

Dataset: **Online Retail**, Daqing Chen (2015), UCI Machine Learning Repository,
https://doi.org/10.24432/C5BW33 (https://archive.ics.uci.edu/dataset/352/online-retail).

To reproduce the results, download the zip from the UCI page and unzip it here so that
this folder contains `Online Retail.xlsx`:

```bash
cd data
curl -L -o online_retail.zip https://archive.ics.uci.edu/static/public/352/online+retail.zip
unzip online_retail.zip
```

`src/01_clean.py` writes `clean_unmatched.csv.gz` and `clean.csv.gz` here.
