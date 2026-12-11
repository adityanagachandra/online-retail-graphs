"""Turn results/results.json into results/numbers.tex (LaTeX macros) so the
paper never retypes a number by hand. Each macro is \\N<name>.
Run after 01-05 (it reads every section of results.json)."""
import common as c

r = c.load_results()
g, cl, mt, q1, q2, q3 = r["graph"], r["cleaning"], r["matching"], r["q1"], r["q2"], r["q3"]
w = q2["top10"]


def i(x):        # integer with thousands separators
    return f"{int(round(x)):,}"


def f(x, d=3):   # fixed decimals
    return f"{x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def sci(p):      # p-value in LaTeX scientific notation
    if p >= 1e-3:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times 10^{{{int(e)}}}"


N = {
    # cleaning
    "LinesRaw": i(cl["lines_raw"]), "NoCust": i(cl["removed_no_customer"]),
    "NoCustPct": pct(cl["removed_no_customer"] / cl["lines_raw"]),
    "Cancel": i(cl["removed_cancellations"]), "NonProd": i(cl["removed_non_product"]),
    "NonPos": i(cl["removed_nonpositive"]), "LinesClean": i(cl["lines_clean"]),
    # matching
    "Matched": i(mt["matched"]), "UnmatchedProd": i(mt["unmatched_product"]),
    "UnmatchedNonProd": i(mt["unmatched_non_product"]),
    "MatchedPct": pct(mt["matched"] / mt["cancel_lines"]),
    "UnitsRemoved": i(mt["units_removed"]),
    "UnitsRemovedPct": pct(mt["units_removed"] / mt["units_before"]),
    "LinesZeroed": i(mt["lines_zeroed"]), "LinesMatched": i(mt["lines_after_matching"]),
    "MaxBefore": i(mt["max_line_units_before"]), "MaxAfter": i(mt["max_line_units_after"]),
    "CancelUnmatchedTotal": i(mt["unmatched_product"] + mt["unmatched_non_product"]),
    # graph
    "U": i(g["customers"]), "V": i(g["products"]), "E": i(g["edges"]),
    "EUnmatched": i(g["edges_unmatched"]), "ELost": i(g["edges_lost_by_matching"]),
    "UUnmatched": i(g["customers_unmatched"]), "VUnmatched": i(g["products_unmatched"]),
    "Density": pct(g["density"], 2), "Components": i(g["components"]),
    "Invoices": i(g["invoices"]), "Countries": i(g["countries"]), "UKShare": pct(g["uk_line_share"], 0),
    "CustDegMed": i(g["cust_deg_median"]), "CustDegMax": i(g["cust_deg_max"]),
    "CustDegMean": f(g["cust_deg_mean"], 1),
    "ProdDegMed": i(g["prod_deg_median"]), "ProdDegMax": i(g["prod_deg_max"]),
    "OrdersMed": i(g["orders_per_customer_median"]), "UnitsMed": i(g["units_per_line_median"]),
    "TopTenShare": pct(g["top10pct_product_edge_share"], 0),
    "ProjEdges": i(g["projection_edges_top_product"]),
    "ProdDegMaxUnmatched": i(g["prod_deg_max_unmatched"]),
    "ProjEdgesUnmatched": i(g["projection_edges_top_product_unmatched"]),
    # Q1
    "KRFM": str(q1["k_rfm"]), "SilFour": f(q1["silhouette"]["4"], 2), "SilTwo": f(q1["silhouette"]["2"], 2),
    "NCom": str(q1["n_communities"]), "NSmall": str(q1["small_communities"]),
    "NLarge": str(q1["n_communities"] - q1["small_communities"]),
    "LargeShare": pct(q1["customers_in_large_communities"], 1),
    "QB": f(q1["Q_B"]), "QN": f(q1["Q_newman"], 4), "QBfour": f(q1["Q_B"], 4),
    "QBmin": f(min(q1["Q_B_over_seeds"])), "QBmax": f(max(q1["Q_B_over_seeds"])),
    "NComMin": str(min(q1["n_communities_over_seeds"])), "NComMax": str(max(q1["n_communities_over_seeds"])),
    "ARISeeds": f(q1["ari_between_seeds_min"], 2),
    "ARI": f(q1["ari_rfm"]), "NMI": f(q1["nmi_rfm"]),
    "ARImax": f(max(q1["ari_rfm_by_k"].values())), "NMImax": f(max(q1["nmi_rfm_by_k"].values())),
    "ComOneUK": pct(q1["community_profile"][0]["uk_share"], 0),
    "ComThreeUK": pct(q1["community_profile"][2]["uk_share"], 0),
    # Q2
    "WCut": f(w["units_cutoff"], 1), "NW": i(w["n_wholesale"]), "NO": i(w["n_other"]),
    "WDeg": i(w["degree_median_wholesale"]), "ODeg": i(w["degree_median_other"]),
    "WDegP": sci(w["degree_p"]), "WDegDelta": f(w["degree_cliffs_delta"], 2),
    "WPR": f(w["pagerank_median_wholesale"] * g["customers"], 2),
    "OPR": f(w["pagerank_median_other"] * g["customers"], 2),
    "WPRP": sci(w["pagerank_p"]), "WPRDelta": f(w["pagerank_cliffs_delta"], 2),
    "WChi": f(w["community_chi2"], 1), "WDof": str(w["community_dof"]),
    "WComP": sci(w["community_p"]), "WV": f(w["community_cramers_v"], 2),
    "Spearman": f(q2["spearman_degree_pagerank"], 3),
}
for top in ("top5", "top20"):
    t = q2[top]
    T = "Five" if top == "top5" else "Twenty"
    N[f"WDegDelta{T}"] = f(t["degree_cliffs_delta"], 2)
    N[f"WV{T}"] = f(t["community_cramers_v"], 2)
    N[f"NW{T}"] = i(t["n_wholesale"])
    N[f"WCut{T}"] = f(t["units_cutoff"], 1)

# --- Q3: one macro per cutoff / method / metric, e.g. \NOctPprRecallTen
cut_names = {"2011-09-01": "Sep", "2011-10-01": "Oct", "2011-11-01": "Nov"}
meth = {"ppr": "Ppr", "popularity": "Pop", "rfm": "Rfm"}
knames = {"5": "Five", "10": "Ten", "20": "Twenty"}
for res in q3["cutoffs"]:
    C = cut_names[res["cutoff"]]
    N[f"{C}Eval"] = i(res["eval_customers"])
    N[f"{C}Truth"] = i(res["truth_median_size"])
    for m, M in meth.items():
        for name, v in res["metrics"][m].items():
            kind, k = name.split("@")
            key = f"{C}{M}{'Recall' if kind == 'recall' else 'Ndcg'}{knames[k]}"
            N[key] = f(v["mean"])
            N[key + "CI"] = f"[{f(v['lo'])}, {f(v['hi'])}]"
    for d, D in [("diff_ppr_pop_recall@10", "DiffPop"), ("diff_ppr_rfm_recall@10", "DiffRfm")]:
        N[f"{C}{D}"] = f(res[d]["mean"], 4)
        N[f"{C}{D}CI"] = f"[{f(res[d]['lo'], 4)}, {f(res[d]['hi'], 4)}]"
    N[f"{C}Lift"] = pct(res["metrics"]["ppr"]["recall@10"]["mean"]
                        / res["metrics"]["popularity"]["recall@10"]["mean"] - 1, 0)
s = q3["alpha_sensitivity"]["metrics"]["ppr"]
N["AlphaLowRecallTen"] = f(s["recall@10"]["mean"])
N["AlphaLowRecallTenCI"] = f"[{f(s['recall@10']['lo'])}, {f(s['recall@10']['hi'])}]"
N["AlphaLowNdcgTen"] = f(s["ndcg@10"]["mean"])

# --- write the .tex file
lines = ["% Generated by src/06_numbers.py from results/results.json. Do not edit."]
lines += [f"\\newcommand{{\\N{k}}}{{{v}}}" for k, v in N.items()]
(c.ROOT / "results" / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"wrote {len(N)} macros to results/numbers.tex")
