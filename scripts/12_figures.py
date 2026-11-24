"""Figures 1-7 of the paper (outputs/figures/FigN.png, 300 dpi).

    python scripts/12_figures.py
"""
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import io, paths, report as R  # noqa: E402
from fpab.palm.quality import MEASURES  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 10})
BL, GR, RD, OR, PU, GY, LB = "#1F4E79", "#1E7B4C", "#943126", "#D9822B", "#6C3483", "#8C8C8C", "#5DADE2"
DS = list(paths.DATASETS)
NM = {"casia": "CASIA", "vera": "VERA"}
A = {ds: io.load_json("stats", f"{ds}_pooled.json") for ds in DS}


def out(n):
    return paths.out("figures", f"Fig{n}.png")


def vlab(ax, bars, fmt="{:.2f}", dy=0.02, fs=7):
    top = ax.get_ylim()[1]
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy * top if h >= 0 else h - dy * top, fmt.format(R.rnd(h, int(re.search(r"\.(\d)f", fmt).group(1)))).replace("-", "−"),
                ha="center", va="bottom" if h >= 0 else "top", fontsize=fs)


def plabel(ax, s, x=-0.12):
    ax.text(x, 1.06, s, transform=ax.transAxes, weight="bold", fontsize=12)


# ---------------------------------------------------------------- Fig. 1 evaluation framework
fig, ax = plt.subplots(figsize=(7.4, 6.2))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")


def panel(y, h, title, c):
    ax.add_patch(Rectangle((1, y), 98, h, fc="white", ec=c, lw=1.2))
    ax.add_patch(Rectangle((1, y + h - 4.5), 98, 4.5, fc=c, ec=c))
    ax.text(50, y + h - 2.25, title, color="white", weight="bold", ha="center", va="center", fontsize=9)


def box(x, y, w, h, t, fc, ec, fs=6.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arr(x1, y1, x2, y2, c="#333333"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=c))


panel(67, 32, "(A) Chimeric benchmark and single-trait matchers", BL)
box(3, 81, 20, 9, "LFW / XQLFW faces\n311 identities,\n6 images per\nvirtual subject", "#D6E4F0", BL)
box(3, 69.5, 20, 9, "CASIA-MS 850 nm\nand VERA palm vein\n200 and 220 hands", "#D5EFE1", GR)
box(27, 81, 21, 9, "ArcFace R50 (w600k)\ncosine score $s_F$", "#D6E4F0", BL)
box(27, 69.5, 21, 9, "UniRot-ROI crops,\nMax. Curvature,\nMiura score $s_V$", "#D5EFE1", GR)
box(52, 74, 21, 13, "Person-disjoint pools\nPool A (70% of persons):\nmatcher choice, palm\ncalibration\nPool B (30%): evaluation", "#FDEBD0", OR, fs=6.3)
box(77, 74, 20, 13, "20 chimeric pairings\nsymmetric all-pairs\nscoring; half A (train)\nand half B (test)\nof virtual subjects", "#FDEBD0", OR, fs=6.3)
arr(23.3, 85.5, 26.7, 85.5)
arr(23.3, 74, 26.7, 74)
arr(48.3, 85, 51.7, 81.5)
arr(48.3, 74.5, 51.7, 78.5)
arr(73.3, 80.5, 76.7, 80.5)
panel(35, 30, "(B) Quality measures validated against the matcher", PU)
box(3, 46, 29, 12, "Face quality $q_F$\nhand-crafted, ArcFace norm,\neDifFIQA T / S / M / L", "#E8DAEF", PU)
box(36, 46, 29, 12, "Palm-vein quality $q_V$\nFrangi block entropy (+ variants),\nvein CNR, sharpness,\nMiura peak sharpness", "#E8DAEF", PU)
box(69, 46, 28, 12, "Validation\nEDC: FNMR vs discard\nSpearman with utility (palm)", "#FFFFFF", PU)
arr(32.3, 52, 35.7, 52)
arr(65.3, 52, 68.7, 52)
ax.text(50, 39.5, "comparison quality = min(probe, enrolment)", ha="center", fontsize=7, style="italic", color="#444444")
panel(1, 32, "(C) Fusion models and evaluation", RD)
box(3, 13, 20, 12, "Baselines (half A)\nsum rule, LogReg, GBM\n± quality features", "#F5D5D1", RD)
box(27, 13, 22, 12, "Per-trait LLR(s, q)\ncalibrated outside Pool B\nadditive vs tensor", "#F5D5D1", RD)
box(53, 13, 18, 12, "Fused score\n$LLR_F + LLR_V$", "#F5D5D1", RD, bold=True)
box(75, 13, 22, 12, "EER, FNMR at FMR\n1% and 0.1%; person-level\nbootstrap (primary),\ntwo-way (sensitivity), Holm", "#FFFFFF", RD, fs=6.3)
arr(49.3, 19, 52.7, 19)
arr(71.3, 19, 74.7, 19)
ax.text(38, 6, "face: XQLFW pairs of identities outside the pairing  |  palm: Pool-A hands", ha="center", fontsize=6.6, style="italic", color="#444444")
arr(50, 66.5, 50, 64.8)
arr(50, 34.5, 50, 32.8)
plt.savefig(out(1), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------- Fig. 2 face-quality EDC
E = io.load_json("analysis", "face_edc.json")
grid = np.arange(0, 31, 5)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.2, 1]})
plt.subplots_adjust(left=0.08, right=0.99, bottom=0.2, top=0.9, wspace=0.28)
sty = [("Hand-crafted", GY, "--"), ("ArcFace feature norm", "#000000", ":"), ("eDifFIQA(T)", LB, "-"), ("eDifFIQA(S)", OR, "-"),
       ("eDifFIQA(M)", RD, "-"), ("eDifFIQA(L)", BL, "-")]
sty = [s for s in sty if s[0] in E]
for k, c, ls in sty:
    ax[0].plot(grid, E[k]["EDC"], ls, color=c, lw=1.7, marker="o", ms=3, label=k.replace("ArcFace feature norm", "ArcFace norm"))
ax[0].set_xlabel("Lowest-quality genuine comparisons discarded (%)")
ax[0].set_ylabel("Face FNMR at FMR 1% (%)")
ax[0].legend(frameon=False, fontsize=6.6, loc="lower left")
ax[0].set_ylim(0, 17)
ax[0].set_title("Error-versus-discard (XQLFW)")
b = ax[1].bar(np.arange(len(sty)), [E[k]["EDC"][-1] for k, *_ in sty], 0.65, color=[c for _, c, _ in sty])
ax[1].set_ylim(0, 17)
vlab(ax[1], b, fs=6.6)
ax[1].set_xticks(np.arange(len(sty)))
ax[1].set_xticklabels([f"{k.replace('ArcFace feature norm', 'ArcFace norm')}\nρ = {R.fmt(E[k]['spearman'])}" for k, *_ in sty], rotation=35, ha="right", fontsize=6.3)
ax[1].set_ylabel("FNMR after 30% discard (%)")
ax[1].set_title("Residual FNMR at 30% discard")
e0 = E[sty[0][0]]["EDC"][0]
ax[1].axhline(e0, color=GY, ls=":", lw=0.8)
ax[1].text(len(sty) - 0.6, e0 - 0.2, f"no discard {R.fmt(e0)}", fontsize=6, ha="right", va="top", color=GY)
plabel(ax[0], "A")
plabel(ax[1], "B")
plt.savefig(out(2), dpi=300)
plt.close()

# ---------------------------------------------------------------- Fig. 3 palm-vein quality
V = {ds: io.load_json("palm", f"{ds}_validity.json") for ds in DS}
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1, 1.15]})
plt.subplots_adjust(left=0.2, right=0.99, bottom=0.2, top=0.9, wspace=0.75)
labels = ["Frangi entropy (used)", "Frangi entropy, cont.", "Frangi entropy, global scale", "Frangi top-10%", "Vein CNR", "Laplacian sharpness", "Global contrast"]
y = np.arange(len(MEASURES))
for di, (ds, c) in enumerate([("casia", BL), ("vera", OR)]):
    v = [V[ds][m]["U"] for m in MEASURES]
    b = ax[0].barh(y + (di - 0.5) * 0.38, v, 0.36, color=c, label=NM[ds])
    for bi, vv in zip(b, v):
        ax[0].text(vv + (0.01 if vv >= 0 else -0.01), bi.get_y() + bi.get_height() / 2, R.fmt(vv).replace("-", "−"), va="center",
                   ha="left" if vv >= 0 else "right", fontsize=6)
ax[0].set_yticks(y)
ax[0].set_yticklabels(labels, fontsize=7)
ax[0].invert_yaxis()
ax[0].axvline(0, color="k", lw=0.6)
ax[0].set_xlim(-0.35, 0.55)
ax[0].set_xlabel("Spearman ρ with sample utility")
ax[0].legend(frameon=False, fontsize=6.5, loc="lower right")
ax[0].set_title("Validity of palm measures")
cfg = [("tenP-noq", "Frangi, same sensor"), ("c_P-c_noq", "Miura sharpness, same sensor"), ("x_P-x_noq", "Frangi, other sensor"),
       ("cx_P-cx_noq", "Miura sharpness, other sensor")]
for di, (ds, c) in enumerate([("casia", BL), ("vera", OR)]):
    o = [A[ds]["persons"][k]["FNMR"] for k, _ in cfg]
    yy = np.arange(4) + (di - 0.5) * 0.38
    ax[1].errorbar([x["delta"] for x in o], yy, xerr=np.array([[x["delta"] - x["ci"][0] for x in o], [x["ci"][1] - x["delta"] for x in o]]),
                   fmt="o", color=c, ms=4, capsize=2.5, lw=1, label=NM[ds])
ax[1].axvline(0, color="k", lw=0.6)
ax[1].set_yticks(np.arange(4))
ax[1].set_yticklabels([l for _, l in cfg], fontsize=7)
ax[1].invert_yaxis()
ax[1].set_xlabel("ΔFNMR at FMR 0.1%, palm quality (pp)")
ax[1].legend(frameon=False, fontsize=6.5, loc="lower right")
ax[1].set_title("Palm quality in fusion")
ax[0].text(-0.62, 1.06, "A", transform=ax[0].transAxes, weight="bold", fontsize=12)
ax[1].text(-0.55, 1.06, "B", transform=ax[1].transAxes, weight="bold", fontsize=12)
plt.savefig(out(3), dpi=300)
plt.close()

# ---------------------------------------------------------------- Fig. 4 palm ROIs with low utility
K = 6
fig, ax = plt.subplots(4, K, figsize=(7.4, 5.4))
for di, ds in enumerate(DS):
    Qd = io.load_json("palm", f"{ds}_quality.json")
    C = io.crops(ds)
    sid, u, fq = Qd["sids"], np.array(Qd["U"]), np.array(Qd[MEASURES[1]])
    pu, pf = (rankdata(u) - 1) / (len(u) - 1), (rankdata(fq) - 1) / (len(fq) - 1)
    for si, (name, idx) in enumerate([("Lowest utility", np.argsort(u)[:K]), ("High Frangi,\nlow utility", np.argsort(-(pf - pu))[:K])]):
        r = di * 2 + si
        for j, k in enumerate(idx):
            a = ax[r, j]
            a.imshow(C[sid[k]], cmap="gray", vmin=0, vmax=255)
            a.set_xticks([])
            a.set_yticks([])
            for s_ in a.spines.values():
                s_.set_visible(True)
                s_.set_color(BL if ds == "casia" else OR)
                s_.set_linewidth(1.2)
            a.set_xlabel(f"U {R.fmt(pu[k])} · F {R.fmt(pf[k])}", fontsize=6.3, labelpad=2)
        ax[r, 0].set_ylabel(NM[ds] + "\n" + name, fontsize=7, weight="bold")
plt.tight_layout(h_pad=0.5, w_pad=0.3)
plt.savefig(out(4), dpi=300)
plt.close()

# ---------------------------------------------------------------- Fig. 5 additive versus tensor conditioning
Q = io.load_json("analysis", "score_shape.json")
LC = io.load_json("analysis", "llr_curves.json")
fig = plt.figure(figsize=(7.4, 6.0))
gs = fig.add_gridspec(2, 2, left=0.08, right=0.99, top=0.95, bottom=0.08, wspace=0.28, hspace=0.42)
ax = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
xq = np.arange(1, 6)
for key, c, lab in [("gen", BL, "genuine"), ("imp", RD, "impostor")]:
    m = np.array([r[f"{key}_mean"] for r in Q])
    s = np.array([r[f"{key}_sd"] for r in Q])
    ax[0].plot(xq, m, "o-", color=c, lw=1.6, ms=3.5, label=f"{lab} (mean ± SD)")
    ax[0].fill_between(xq, m - s, m + s, color=c, alpha=.15, lw=0)
    for xi, mi in zip(xq, m):
        ax[0].text(xi, mi + 0.04, R.fmt(mi), ha="center", fontsize=6, color=c)
ax[0].set_xticks(xq)
ax[0].set_xticklabels([f"Q{k}" for k in xq])
ax[0].set_xlabel("Face-quality quintile (eDifFIQA(L))")
ax[0].set_ylabel("ArcFace cosine score")
ax[0].legend(frameon=False, fontsize=6.3, loc="upper left")
ax[0].set_title("Score distributions")
for ai, (met, ttl) in enumerate([("EER", "ΔEER, face quality (pp)"), ("FNMR", "ΔFNMR at 0.1% FMR (pp)")]):
    a = ax[ai + 1]
    xx = np.arange(2)
    w = 0.36
    for j, (k, c, lab) in enumerate([("addF-noq", PU, "additive"), ("tenF-noq", BL, "tensor")]):
        d = [A[ds]["persons"][k][met] for ds in DS]
        d = [(o["delta"], o["delta"] - o["ci"][0], o["ci"][1] - o["delta"]) for o in d]
        b = a.bar(xx + (j - 0.5) * w, [x[0] for x in d], w, color=c, label=lab, yerr=np.array([[x[1] for x in d], [x[2] for x in d]]),
                  capsize=3, error_kw=dict(lw=0.8))
        for bi, x in zip(b, d):
            a.text(bi.get_x() + bi.get_width() / 2, (x[0] + x[2] + 0.03) if x[0] >= 0 else (x[0] - x[1] - 0.03), f"{x[0]:+.2f}".replace("-", "−"),
                   ha="center", va="bottom" if x[0] >= 0 else "top", fontsize=6.5)
    a.axhline(0, color="k", lw=0.6)
    a.set_xticks(xx)
    a.set_xticklabels(["CASIA", "VERA"])
    a.set_title(ttl, fontsize=8.5)
    a.legend(frameon=False, fontsize=6.6, loc="lower left")
    a.set_ylim((-0.4, 0.2) if met == "EER" else (-0.95, 1.05))
sg = np.array(LC["s_grid"])
a = ax[3]
imax = LC["support"]["imp_max"]
a.axvspan(imax, 0.85, color="0.88", lw=0, zorder=0)
a.text((imax + 0.85) / 2, 0.22, "no impostor\ncalibration\nscores above\n" + f"s = {R.fmt(imax)}:\nextrapolated", transform=a.get_xaxis_transform(),
       ha="center", va="center", fontsize=6, color="0.25")
for qi, c, lab in [("q0", OR, "Q1 (10th percentile)"), ("q2", GR, "Q3 (50th percentile)"), ("q4", BL, "Q5 (90th percentile)")]:
    a.plot(sg, LC["add"][qi], "--", color=c, lw=1.3)
    a.plot(sg, LC["tensor"][qi], "-", color=c, lw=1.6, label=lab)
a.axhline(0, color="k", lw=0.5)
a.set_xlim(-0.1, 0.85)
a.set_xlabel("ArcFace cosine score $s$")
a.set_ylabel("Face LLR$_F(s\\mid q)$")
a.set_title("Fitted face log-likelihood ratios", fontsize=8.5)
l1 = a.legend(frameon=False, fontsize=6.3, loc="upper left", title="face quality $q$", title_fontsize=6.5)
a.add_artist(l1)
a.legend([Line2D([], [], color="k", ls="--", lw=1.2), Line2D([], [], color="k", ls="-", lw=1.5)], ["additive (Eq. 8)", "tensor (Eq. 9)"],
         frameon=False, fontsize=6.3, loc="upper left", bbox_to_anchor=(0.0, 0.66))
for a, s in zip(ax, "ABCD"):
    plabel(a, s, x=-0.1)
plt.savefig(out(5), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------- Fig. 6 fusion methods on the common test set
CT = io.load_json("analysis", "common_test_set.json")
meth = ["Sum rule", "LogReg", "GBM", "GBM + quality", "LLR, no quality", "LLR additive, both qualities", "LLR tensor, face quality", "LLR tensor, both qualities"]
short = ["Sum", "LogReg", "GBM", "GBM+q", "LLR", "LLR add.+q", "LLR ten.+$q_F$", "LLR ten.+q"]
cl = [GY, GY, OR, OR, LB, PU, BL, BL]
fig = plt.figure(figsize=(7.4, 4.6))
gs = fig.add_gridspec(2, 2, left=0.08, right=0.99, top=0.93, bottom=0.3, hspace=0.75, wspace=0.18)
for ci, (key, lab, top) in enumerate([("EER_mean", "EER (%)", 1.55), ("FNMR@1e-3", "FNMR at FMR 0.1% (%)", 4.6)]):
    for di, ds in enumerate(DS):
        a = fig.add_subplot(gs[ci, di])
        v = [CT[ds][m][key] for m in meth]
        b = a.bar(np.arange(8), v, 0.7, color=cl)
        a.set_ylim(0, top)
        vlab(a, b, fs=6.2)
        a.set_xticks(np.arange(8))
        a.set_xticklabels(short, rotation=35, ha="right", fontsize=6.6)
        a.set_title(NM[ds] + " — " + ("EER" if ci == 0 else "FNMR at FMR 0.1%"), fontsize=8.5)
        a.set_ylabel(lab if di == 0 else "")
        if di == 0:
            plabel(a, "AB"[ci], -0.17)
plt.savefig(out(6), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------- Fig. 7 where the fused errors occur
D = {ds: io.load_json("analysis", f"diagnostics_{ds}.json") for ds in DS}
FE = io.load_json("analysis", "fused_edc.json")
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.25, 0.8, 1]})
plt.subplots_adjust(left=0.07, right=0.99, bottom=0.24, top=0.88, wspace=0.42)
xs = np.arange(3)
w = .26
for di, ds in enumerate(DS):
    Rw = np.array(D[ds]["fnmr_by_face_quality_quintile"]["rows"])
    off = di * 3.6
    for j, (col, c, lab) in enumerate([(1, "#BFBFBF", "palm only"), (2, LB, "LLR, no quality"), (3, BL, "LLR tensor + quality")]):
        b = ax[0].bar(xs + off + (j - 1) * w, Rw[:3, col], w * .95, color=c, label=lab if di == 0 else None)
        for bi, v in zip(b, Rw[:3, col]):
            ax[0].text(bi.get_x() + bi.get_width() / 2, v + 0.12, R.fmt(v, 1), ha="center", fontsize=5.2, rotation=90, va="bottom")
    ax[0].text(off + 1, -0.17, NM[ds], ha="center", va="top", fontsize=7.5, weight="bold",
               transform=mt.blended_transform_factory(ax[0].transData, ax[0].transAxes))
ax[0].set_xticks(list(xs) + list(xs + 3.6))
ax[0].set_xticklabels(["Q1", "Q2", "Q3"] * 2, fontsize=7)
ax[0].set_ylabel("Genuine FNMR at FMR 1% (%)")
ax[0].legend(frameon=False, fontsize=6, loc="upper right")
ax[0].set_ylim(0, 10.5)
ax[0].set_title("Errors by face quality")
xpos = {("casia", "FM"): 0, ("casia", "FNM"): 1, ("vera", "FM"): 2.5, ("vera", "FNM"): 3.5}
for ds in DS:
    e = D[ds]["errors"]
    for kind in ["FM", "FNM"]:
        n = e[kind]
        parts = [e[kind + "_face"] / n, e[kind + "_palm"] / n, e[kind + "_both"] / n]
        bot = 0
        x = xpos[(ds, kind)]
        for p, c, lab in zip(parts, [BL, GR, GY], ["face only wrong", "palm only wrong", "both wrong"]):
            ax[1].bar(x, 100 * p, 0.8, bottom=bot, color=c, label=lab if (ds, kind) == ("casia", "FM") else None)
            ax[1].text(x, bot + 50 * p, R.fmt(100 * p, 0), ha="center", va="center", color="white", fontsize=6, weight="bold")
            bot += 100 * p
        ax[1].text(x, -3, f"{kind}\nn={n:,}", ha="center", va="top", fontsize=5.6)
    ax[1].text(xpos[(ds, "FM")] + 0.5, -0.2, NM[ds], ha="center", va="top", fontsize=7.5, weight="bold",
               transform=mt.blended_transform_factory(ax[1].transData, ax[1].transAxes))
ax[1].set_xticks([])
ax[1].set_ylabel("Share of fused errors (%)")
ax[1].set_ylim(0, 100)
ax[1].set_xlim(-0.6, 4.1)
ax[1].legend(frameon=False, fontsize=5.8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.42), handlelength=1, columnspacing=0.6)
ax[1].set_title("Error attribution")
d = [0, 5, 10, 20, 30]
for ds, mk, cc in [("casia", "o", BL), ("vera", "s", OR)]:
    ax[2].plot(d, FE[ds]["llr_noq"]["FNMR@1e-3"], mk + "--", color=cc, lw=1.2, ms=3.5, mfc="white", label=f"{NM[ds]}, no quality")
    ax[2].plot(d, FE[ds]["llr_bothq"]["FNMR@1e-3"], mk + "-", color=cc, lw=1.6, ms=3.5, label=f"{NM[ds]}, tensor + q")
ax[2].set_xlabel("Discarded: lowest face-quality\ncomparisons (%)")
ax[2].set_ylabel("Fused FNMR at FMR 0.1% (%)")
ax[2].legend(frameon=False, fontsize=5.8)
ax[2].set_ylim(0, 2.8)
ax[2].set_title("Fused EDC")
for a, s in zip(ax, "ABC"):
    plabel(a, s)
plt.savefig(out(7), dpi=300, bbox_inches="tight")
plt.close()
print("figures written to", paths.OUT / "figures")
