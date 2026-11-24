"""Tables of the paper as CSV files (outputs/tables/), formatted as printed.

One CSV per table (see README.md for the table numbers in the article): gbm_split, additive_vs_tensor,
key_contrasts, face_quality_validity_and_gain, common_test_set, data_regime_ablation, face_edc, palm_quality_validity,
comparison_quality, fusion_diagnostics, fused_edc, palm_quality_in_fusion, aggregation.

    python scripts/11_tables.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, report as R, paths  # noqa: E402

DS = list(paths.DATASETS)
A = {ds: io.load_json("stats", f"{ds}_pooled.json") for ds in DS}
C = {ds: io.load_json("stats", f"{ds}_common.json") for ds in DS}
SP = {ds: io.load_json("stats", f"{ds}_split.json") for ds in DS}
H = io.load_json("stats", "holm.json")


def f2(x):
    return R.fmt(x, 2)


def sg(x):
    a = abs(x)
    if a < 0.005:
        return "0.00" if a < 0.0005 else R.signed(x, 3)
    return R.signed(x, 2)


def ci(c):
    return f"[{sg(c[0])}, {sg(c[1])}]"


def pv(p):
    return R.pvalue(p)


def write(name, header, rows):
    with open(paths.out("tables", f"{name}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for h in header:
            w.writerow(h)
        w.writerows(rows)
    print("wrote", name)


def contrast(ds, k, m):
    return A[ds]["persons"][k][m]


# GBM with and without quality under the two training splits
RUNS = [("Hand-crafted face + hand-crafted palm", "Comparison level", "hand_hand_comparison"),
        ("Hand-crafted face + hand-crafted palm", "Subject-disjoint", "hand_hand_subject"),
        ("Hand-crafted face + Frangi", "Subject-disjoint", "hand_frangi_subject"),
        ("eDifFIQA(T) + hand-crafted palm", "Subject-disjoint", "T_hand_subject"),
        ("eDifFIQA(T) + Frangi", "Comparison level", "T_frangi_comparison"),
        ("eDifFIQA(T) + Frangi", "Subject-disjoint", "T_frangi_subject"),
        ("eDifFIQA(L) + Frangi", "Subject-disjoint", "L_frangi_subject")]
rows = []
for a, b, run in RUNS:
    r = [a, b]
    for ds in DS:
        x = SP[ds][run]
        o = x["contrasts"]["gbmq-gbm"]["EER"]
        r += [f"{f2(x['base']['gbm'][0])} → {f2(x['base']['gbmq'][0])}", f"{sg(o['delta'])} ({pv(o['p2'])})"]
    rows.append(r)
write("gbm_split", [["Quality inputs", "Split", "CASIA EER (%)", "CASIA Δ (pp)", "VERA EER (%)", "VERA Δ (pp)"]], rows)

# additive versus tensor quality conditioning
T3 = [("LLR additive, face quality", "addF"), ("LLR additive, both qualities", "addB"), ("LLR tensor, face quality", "tenF"),
      ("LLR tensor, palm quality", "tenP"), ("LLR tensor, both qualities", "tenB"), ("GMM likelihood ratio, no quality", "gmm_noq"),
      ("GMM likelihood ratio, both qualities", "gmm_both")]
rows = [[l] + [f2(A[ds]["pooled"][k][i]) for ds in DS for i in (0, 1)] for l, k in
        [("Sum rule (calibration-data normalisation)", "sumcal"), ("LLR, no quality", "noq")]]
for l, k in T3:
    r = [l]
    for ds in DS:
        for i, m in enumerate(("EER", "FNMR")):
            o = contrast(ds, f"{k}-noq", m)
            r += [f2(A[ds]["pooled"][k][i]), f"{sg(o['delta'])} {ci(o['ci'])}", pv(o["p2"])]
    rows.append(r)
for l, k in [("Tensor − additive, face quality", "tenF-addF"), ("Tensor − additive, both qualities", "tenB-addB")]:
    r = [l]
    for ds in DS:
        for m in ("EER", "FNMR"):
            o = contrast(ds, k, m)
            r += ["—", f"{sg(o['delta'])} {ci(o['ci'])}", pv(o["p2"])]
    rows.append(r)
write("additive_vs_tensor", [["Model"] + [f"{ds.upper()} {m} {c}" for ds in DS for m in ("EER", "FNMR@FMR0.1%") for c in ("value", "Δ [95% CI]", "p")]], rows)

# key contrasts under both resampling schemes
rows = []
hk = {(h["dataset"], h["contrast"].split(" ")[0]): h for h in H}
for grp, key, src in [("Tensor LLR, face quality − LLR without quality (all Pool B, pooled)", "tenF-noq", "pooled"),
                      ("Tensor LLR, both qualities − sum rule (common test set, mean over pairings)", "tenB-sum", "common")]:
    for ds in DS:
        for m in ("EER", "FNMR"):
            if src == "pooled":
                o, w = A[ds]["persons"][key][m], A[ds]["persons+faces"][key][m]
            else:
                o, w = C[ds]["contrasts"][key][m], C[ds]["two_way"][key][m]
            h = hk[(ds, key)]
            adj = f"Holm-adjusted {pv(h['p_holm'])}" if m == "EER" else "not adjusted (secondary)"
            adjw = f"Holm-adjusted {pv(h['p_two_way_holm'])}" if m == "EER" else "not adjusted (secondary)"
            rows.append([grp, ds.upper(), "EER" if m == "EER" else "FNMR@FMR 0.1%", sg(o["delta"]),
                         f"{ci(o['ci'])}; {pv(o['p2'])}; {adj}", f"{ci(w['ci'])}; {pv(w['p2'])}; {adjw}"])
write("key_contrasts", [["Contrast", "Dataset", "Metric", "Δ (pp)", "Person-level bootstrap (primary)", "Two-way bootstrap (sensitivity)"]], rows)

# face-quality validity and fused gain
E = io.load_json("analysis", "face_edc.json")
rows = []
for m, l in [("n", "ArcFace feature norm"), ("h", "Hand-crafted"), ("t", "eDifFIQA(T)"), ("s", "eDifFIQA(S)"), ("m", "eDifFIQA(M)"), ("L", "eDifFIQA(L)")]:
    e = E[l]["EDC"]
    r = [l, f2(E[l]["spearman"]), f"{R.fmt(100 * (e[0] - e[6]) / e[0], 0)}%"]
    for ds in DS:
        for kind in ("add", "ten"):
            for mm in ("EER", "FNMR"):
                o = contrast(ds, f"{kind}F-noq" if m == "L" else f"{m}_{kind}F-noq", mm)
                v = o["delta"]
                r.append(("0.00" if abs(v) < 0.005 else R.signed(v, 2)) + ("*" if o["p2"] < 0.05 else ""))
    rows.append(r)
write("face_quality_validity_and_gain", [["Face-quality measure", "ρ", "FNMR red. at 30%"] + [f"{ds.upper()} {k} Δ{m}" for ds in DS for k in ("Add.", "Ten.") for m in ("EER", "FNMR")]], rows)

# all fusion methods on the common test set
CT = io.load_json("analysis", "common_test_set.json")
rows = [[m] + [x for ds in DS for x in (f"{f2(CT[ds][m]['EER_mean'])} ± {f2(CT[ds][m]['EER_sd'])}", f2(CT[ds][m]["FNMR@1e-2"]), f2(CT[ds][m]["FNMR@1e-3"]))]
        for m in CT["casia"]]
write("common_test_set", [["Method"] + [f"{ds.upper()} {c}" for ds in DS for c in ("EER (%)", "FNMR@FMR 1%", "FNMR@FMR 0.1%")]], rows)

# data-regime ablation
AB = [("Spline LLR, no quality", "llrA_noq", "noq"), ("Spline LLR, additive, both qualities", "llrA_add", "addB"),
      ("Spline LLR, tensor, both qualities", "llrA_ten", "tenB"), ("Δ, tensor both qualities − no quality (pp)", "llrA_ten-llrA_noq", "tenB-noq"),
      ("GBM, scores", "gbm", "gbmX_scores"), ("GBM, scores and qualities", "gbmq", "gbmX_q"), ("Δ, with − without qualities (pp)", "gbmq-gbm", "gbmX_q-gbmX_scores")]
rows = []
for l, small, large in AB:
    r = [l]
    for ds in DS:
        for k in (small, large):
            if "-" in k:
                o = C[ds]["contrasts"][k]["EER"]
                r.append(f"{sg(o['delta'])} ({pv(o['p2'])})")
            else:
                r.append(f2(C[ds]["base"][k][0]))
    rows.append(r)
write("data_regime_ablation", [["Model", "CASIA half A", "CASIA external", "VERA half A", "VERA external"]], rows)

# face EDC
rows = [[l, f2(E[l]["spearman"]), f2(E[l]["EDC"][2]), f2(E[l]["EDC"][4]), f2(E[l]["EDC"][6]), f"{R.fmt(E[l]['reduction_at_30'], 0)}%"]
        for l in ["Hand-crafted", "ArcFace feature norm", "eDifFIQA(T)", "eDifFIQA(S)", "eDifFIQA(M)", "eDifFIQA(L)"] if l in E]
write("face_edc", [["Face-quality measure", "Spearman ρ", "FNMR 10%", "FNMR 20%", "FNMR 30%", "Relative FNMR reduction at 30%"]], rows)

# palm-vein validity
Vv = {ds: io.load_json("palm", f"{ds}_validity.json") for ds in DS}
rows = []
for k in [k for k in Vv["casia"] if isinstance(Vv["casia"][k], dict)]:
    g = lambda ds, u: "—" if Vv[ds][k][u] is None else f2(Vv[ds][k][u])
    background = k.startswith("Background")
    label = "Background fraction of the ROI (pixels darker than 30, negated)" if background else k
    distinct = "—" if background else f"{Vv['casia'][k]['n_distinct']:,} / {Vv['vera'][k]['n_distinct']:,}"
    rows.append([label, distinct, g("casia", "U"), g("vera", "U"), g("casia", "U_std"), g("vera", "U_std")])
write("palm_quality_validity", [["Palm-vein measure", "Distinct values (CASIA / VERA)", "ρ U CASIA", "ρ U VERA", "ρ U_std CASIA", "ρ U_std VERA"]], rows)

# comparison quality
rows = []
for l, k in [("Minimum (Eq. 2, used)", "tenF"), ("Mean of the two qualities", "face_mean"), ("Minimum and absolute difference", "face_pair")]:
    r = [l]
    for ds in DS:
        for i, m in enumerate(("EER", "FNMR")):
            v = f2(A[ds]["pooled"][k][i])
            if k == "tenF":
                r.append(v)
            else:
                o = contrast(ds, f"{k}-tenF", m)
                r.append(f"{v}; {sg(o['delta'])} {ci(o['ci'])}; {pv(o['p2'])}")
    r += [R.fmt(A[ds]['Cllr'][k][1], 3) for ds in DS]
    rows.append(r)
write("comparison_quality", [["Comparison quality", "CASIA EER", "CASIA FNMR@FMR0.1%", "VERA EER", "VERA FNMR@FMR0.1%", "Cllr_min CASIA", "Cllr_min VERA"]], rows)

# diagnostics
D = {ds: io.load_json("analysis", f"diagnostics_{ds}.json") for ds in DS}


def pct(a, b):
    return f"{R.fmt(100 * a / b, 0)}%"


rows = [["LLR fusion without quality, EER (%)"] + [f2(D[ds]["EER_mean_over_pairings"]["noq"]) for ds in DS],
        ["Oracle (non-deployable diagnostic; uses the label to pick the correct trait per comparison), EER (%)"] + [f2(D[ds]["EER_mean_over_pairings"]["oracle"]) for ds in DS],
        ["Face dropped for the 10% lowest face-quality comparisons, EER (%)"] + [f2(D[ds]["EER_mean_over_pairings"]["drop_face_lowest10"]) for ds in DS],
        ["Fused errors at the EER threshold: false matches / false non-matches (n, 20 pairings)"] + [f"{D[ds]['errors']['FM']:,} / {D[ds]['errors']['FNM']}" for ds in DS]]
for kind, l in (("FM", " false matches: only face / only palm vein / both wrong"), ("FNM", " false non-matches: only face / only palm vein / both wrong")):
    rows.append([l] + [" / ".join(pct(D[ds]["errors"][f"{kind}_{x}"], D[ds]["errors"][kind]) for x in ("face", "palm", "both")) for ds in DS])
rows.append(["Single-trait errors in which the failing trait had the lower quality rank"] +
            [pct(D[ds]["errors"]["failing_trait_lower_q"], D[ds]["errors"]["single_trait_errors"]) for ds in DS])
rows.append(["Mean face-quality percentile when only the face was wrong"] + [f2(D[ds]["mean_quality_percentile_of_failing_trait"]["face"]) for ds in DS])
rows.append(["Mean palm-quality percentile when only the palm vein was wrong"] + [f2(D[ds]["mean_quality_percentile_of_failing_trait"]["palm"]) for ds in DS])
for l, k in [("Monotone GBM per-trait model, face quality only, ΔEER (pp) [95% CI]", "gbmF-noq"), (" palm quality only, ΔEER (pp) [95% CI]", "gbmP-noq")]:
    rows.append([l] + [f"{sg(contrast(ds, k, 'EER')['delta'])} {ci(contrast(ds, k, 'EER')['ci'])}" for ds in DS])
rows.append([" both qualities, pooled EER (%)"] + [f2(A[ds]["pooled"]["gbmB"][0]) for ds in DS])
rows.append(["Utility-trained palm quality (additive model), palm only, ΔEER (pp) [95% CI]"] +
            [f"{sg(contrast(ds, 'u_P-u_noq', 'EER')['delta'])} {ci(contrast(ds, 'u_P-u_noq', 'EER')['ci'])}" for ds in DS])
write("fusion_diagnostics", [["Quantity", "CASIA", "VERA"]], rows)

# fused EDC
FE = io.load_json("analysis", "fused_edc.json")
rows = [[d] + [f2(FE[ds][k]["FNMR@1e-3"][i]) for ds in DS for k in ("llr_noq", "llr_bothq")] for i, d in enumerate([0, 5, 10, 20, 30])]
write("fused_edc", [["Discarded (%)", "CASIA LLR no quality", "CASIA LLR tensor both", "VERA LLR no quality", "VERA LLR tensor both"]], rows)

# palm-vein quality in fusion
rows = []
for l, k in [("Frangi, same-sensor calibration", "tenP-noq"), ("Miura peak sharpness, same-sensor calibration", "c_P-c_noq"),
             ("Frangi, other-sensor calibration", "x_P-x_noq"), ("Miura peak sharpness, other-sensor calibration", "cx_P-cx_noq")]:
    rows.append([l] + [x for ds in DS for m in ("EER", "FNMR") for x in (f"{sg(contrast(ds, k, m)['delta'])} {ci(contrast(ds, k, m)['ci'])}", pv(contrast(ds, k, m)["p2"]))])
write("palm_quality_in_fusion", [["Palm quality, calibration"] + [f"{ds.upper()} {m} {c}" for ds in DS for m in ("ΔEER", "ΔFNMR") for c in ("Δ [95% CI]", "p")]], rows)

# aggregation
AG = ["pooled_allB", "mean_pairings_allB", "pooled_halfB", "mean_pairings_halfB"]
rows = [[l] + [f2(A[ds]["aggregation"][k][a]) for ds in DS for a in AG] for l, k in
        [("LLR, no quality", "noq"), ("LLR tensor, both qualities", "tenB"), ("Sum rule (calibration-data normalisation)", "sumcal")]]
write("aggregation", [["Model"] + [f"{ds.upper()} {a}" for ds in DS for a in AG]], rows)
