"""Load the UCI Online Retail data, clean it, and match cancellations.

Cleaning steps, in order (each count goes to results/results.json):
  1. drop lines with no CustomerID,
  2. set aside cancellation lines (InvoiceNo starts with "C"),
  3. drop non-product lines (postage, manual adjustments, fees),
  4. drop lines with non-positive quantity or price.
This reproduces the progress-update table (396,337 lines).

Cancellation matching: for each cancellation line (customer, StockCode,
q units, time t), find the most recent purchase line by the same customer
of the same StockCode at or before t that still has at least q units,
and remove q units from it (the line is dropped when it reaches 0).

Reads data/Online Retail.xlsx. Writes data/clean_unmatched.csv.gz and data/clean.csv.gz (matched, used
by every later script).
"""
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "Online Retail.xlsx"
RESULTS = ROOT / "results" / "results.json"

# Stock codes that are not products: postage (POST, DOT, C2 = carriage),
# manual entries (M), bank charges, and a price-filler line (PADS).
NON_PRODUCT = {"POST", "DOT", "C2", "M", "BANK CHARGES", "PADS"}


def load_raw():
    """Read the raw Excel file."""
    # Read codes as strings so that e.g. "85123A" and "85123" stay distinct.
    return pd.read_excel(RAW, dtype={"InvoiceNo": str, "StockCode": str})


def clean(df):
    """Apply cleaning steps 1-4. Returns (purchases, cancellations, counts)."""
    counts = {"lines_raw": len(df)}

    # step 1: no CustomerID
    no_id = df["CustomerID"].isna()
    counts["removed_no_customer"] = int(no_id.sum())
    df = df[~no_id].copy()
    df["CustomerID"] = df["CustomerID"].astype(int)

    # step 2: cancellations (kept aside for matching)
    is_cancel = df["InvoiceNo"].str.startswith("C")
    counts["removed_cancellations"] = int(is_cancel.sum())
    cancels = df[is_cancel].copy()
    df = df[~is_cancel]

    # step 3: non-product stock codes
    non_product = df["StockCode"].isin(NON_PRODUCT)
    counts["removed_non_product"] = int(non_product.sum())
    df = df[~non_product]

    # step 4: non-positive quantity or price
    bad = (df["Quantity"] <= 0) | (df["UnitPrice"] <= 0)
    counts["removed_nonpositive"] = int(bad.sum())
    df = df[~bad]

    counts["lines_clean"] = len(df)
    return df.reset_index(drop=True), cancels, counts


def match_cancellations(purchases, cancels):
    """Remove cancelled units from the purchases they reverse (rule in docstring)."""
    p = purchases.sort_values("InvoiceDate", kind="stable").reset_index(drop=True)
    qty = p["Quantity"].to_numpy().copy()
    times = p["InvoiceDate"].to_numpy()

    # (customer, stock code) -> row indices of purchases, in time order
    index = defaultdict(list)
    for i, key in enumerate(zip(p["CustomerID"], p["StockCode"])):
        index[key].append(i)

    product_codes = set(p["StockCode"])
    stats = {"cancel_lines": len(cancels), "matched": 0,
             "unmatched_product": 0, "unmatched_non_product": 0,
             "units_removed": 0}

    # Process cancellations in time order so earlier ones are applied first.
    for row in cancels.sort_values("InvoiceDate", kind="stable").itertuples():
        q = -row.Quantity  # cancellation quantities are negative
        if row.StockCode not in product_codes:
            stats["unmatched_non_product"] += 1  # e.g. discount, postage
            continue
        hit = None
        # Walk backwards in time: the first line with enough units wins.
        for i in reversed(index.get((row.CustomerID, row.StockCode), [])):
            # match rule: purchase at or before the cancellation, with at least q units left
            if times[i] <= row.InvoiceDate and qty[i] >= q:
                hit = i
                break
        if hit is None:
            stats["unmatched_product"] += 1
        else:
            # undo the cancelled units; the line is dropped below if it reaches 0
            qty[hit] -= q
            stats["matched"] += 1
            stats["units_removed"] += int(q)

    # --- summary counts after matching
    p["Quantity"] = qty
    stats["lines_zeroed"] = int((qty == 0).sum())
    matched = p[p["Quantity"] > 0].reset_index(drop=True)
    stats["lines_after_matching"] = len(matched)
    stats["units_before"] = int(purchases["Quantity"].sum())
    stats["units_after"] = int(matched["Quantity"].sum())
    # the largest single line before and after matching (the 80,995-unit
    # order that was cancelled 12 minutes later should disappear)
    stats["max_line_units_before"] = int(purchases["Quantity"].max())
    stats["max_line_units_after"] = int(matched["Quantity"].max())
    return matched, stats


def main():
    """Clean, match cancellations, write both tables and the counts."""
    purchases, cancels, counts = clean(load_raw())
    purchases.to_csv(ROOT / "data" / "clean_unmatched.csv.gz", index=False)

    matched, mstats = match_cancellations(purchases, cancels)
    matched.to_csv(ROOT / "data" / "clean.csv.gz", index=False)

    RESULTS.parent.mkdir(exist_ok=True)
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res["cleaning"] = counts
    res["matching"] = mstats
    RESULTS.write_text(json.dumps(res, indent=2))
    print(json.dumps({"cleaning": counts, "matching": mstats}, indent=2))


if __name__ == "__main__":
    main()
