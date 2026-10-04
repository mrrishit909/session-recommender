"""Step 6: charts.   ~/tools/venv/bin/python charts.py -> charts/00_cover.png, 01_funnel.png, 02_models.png, 03_blend.png, 04_protocol.png, 05_repeats.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
M = pd.read_csv(R / "models.csv"); BL = pd.read_csv(R / "blend.csv"); FU = pd.read_csv(R / "funnel.csv").set_index("key")["value"]
RP = pd.read_csv(R / "repeats.csv").set_index("objective"); CV = pd.read_csv(R / "coverage.csv"); PO = pd.read_csv(R / "popularity.csv"); AU = pd.read_csv(R / "audit.csv").set_index("key")["value"]
OB = ["click", "cart", "order"]
NAME = {"pop": "Most popular", "catpop": "Popular in category", "repeat": "Show seen items", "covisit": "Co-visits (never repeats)", "hybrid": "Seen items + co-visits"}
COL = {"pop": GRAY, "catpop": "#6b6b68", "repeat": GREEN, "covisit": BLUE, "hybrid": ORANGE}


def save(fig, name, dpi=150):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=dpi); plt.close(fig)


def mv(proto, sess, mode, model, ob, col="recall20"):
    r = M[(M.protocol == proto) & (M.sessions == sess) & (M["mode"] == mode) & (M.model == model) & (M.objective == ob)]
    return float(r[col].iloc[0])


def bv(proto, sess, mode, model, w, col="blend_recall20"):
    r = BL[(BL.protocol == proto) & (BL.sessions == sess) & (BL["mode"] == mode) & (BL.model == model) & (BL.weights == w)]
    return float(r[col].iloc[0])


def label(ax, xs, vs, fmt="{:.0%}", fs=8.5, dy=0.012):
    for x, v in zip(xs, vs):
        ax.text(x, v + dy, fmt.format(v), ha="center", va="bottom", fontsize=fs, color=INK)


def grouped(ax, models, col="recall20", legend=True, fs=8):
    w = 0.8 / len(models); x = np.arange(3)
    for i, m in enumerate(models):
        vs = [mv("random_cut", "all", "A", m, o, col) for o in OB]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, vs, width=w * 0.92, color=COL[m], label=NAME[m])
        label(ax, x + (i - (len(models) - 1) / 2) * w, vs, fs=fs - 0.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{o}s" for o in OB]); ax.set_ylim(0, 1.0); ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    if legend:
        ax.legend(frameon=False, labelcolor=INK, fontsize=fs, loc="upper left")


def seen_share(ax):
    xs = np.arange(3)
    vs = [RP.loc[o, "already_seen"] / RP.loc[o, "target_items"] for o in OB]
    ax.bar(xs, vs, color=ORANGE, width=0.55, label="answer already seen in the session")
    label(ax, xs, vs, fs=10)
    ca = RP.loc["order", "already_carted"] / RP.loc["order", "target_items"]
    ax.bar([2], [ca], color="#8c3a18", width=0.55, label="of orders: already in the cart")
    ax.text(2, ca / 2, f"{ca:.0%}", ha="center", va="center", fontsize=10, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels([f"{o}s" for o in OB]); ax.set_ylim(0, 0.95); ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper left")


# ---- cover
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 8), gridspec_kw={"width_ratios": [1.15, 1]})
rs = RP.loc["order"]
fig.suptitle(f"{rs['already_seen'] / rs['target_items']:.0%} of the items bought next were already in the session: re-showing them scores {mv('random_cut', 'all', 'A', 'repeat', 'order'):.0%} recall, never repeating {mv('random_cut', 'all', 'A', 'covisit', 'order'):.0%}", fontsize=15, x=0.02, ha="left", y=0.985)
a.set_title("Recall@20 by what is being predicted (test: the last 28 days)"); grouped(a, ["pop", "covisit", "repeat", "hybrid"], fs=9)
b.set_title("Answer items the shopper had already touched"); seen_share(b)
save(fig, "00_cover.png", 100)

# ---- 01 funnel
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"width_ratios": [1, 1.1]})
a.set_title("Events in the shop (log scale)")
ev = [FU["views"], FU["add-to-carts"], FU["transaction item rows"]]
a.barh([2, 1, 0], ev, color=[BLUE, ORANGE, GREEN], height=0.6); a.set_xscale("log"); a.set_yticks([2, 1, 0]); a.set_yticklabels(["views", "add-to-carts", "items bought"]); a.grid(axis="y", visible=False)
a.text(ev[0] * 1.15, 2, f"{ev[0]:,.0f}", va="center", fontsize=9); a.text(ev[1] * 1.15, 1, f"{ev[1]:,.0f}  ({ev[1] / ev[0]:.1%} of views)", va="center", fontsize=9); a.text(ev[2] * 1.15, 0, f"{ev[2]:,.0f}  ({ev[2] / ev[1]:.0%} as many as carts)", va="center", fontsize=9)
a.set_xlim(1e4, 2e7)
b.set_title("Where the items bought came from")
tot = FU["(session, item) pairs ordered"]
items = [("viewed earlier, same session", FU["(session, item) pairs ordered, viewed before in session"]), ("carted earlier, same session", FU["(session, item) pairs ordered, carted before in session"]),
         ("carted earlier, any session", FU["(session, item) pairs ordered, carted before by the visitor (any session)"])]
for i, (lab, v) in enumerate(items):
    b.barh(2 - i, v / tot, color=[BLUE, ORANGE, "#8c3a18"][i], height=0.6); b.text(v / tot + 0.015, 2 - i, f"{v / tot:.0%}", va="center", fontsize=10)
b.set_yticks([2, 1, 0]); b.set_yticklabels([x[0] for x in items], fontsize=9); b.set_xlim(0, 1.05); b.grid(axis="y", visible=False); b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
save(fig, "01_funnel.png")

# ---- 02 models
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.0))
a.set_title("Recall@20"); grouped(a, ["pop", "catpop", "covisit", "repeat", "hybrid"], legend=True, fs=7.5)
b.set_title("MRR@20 (how high the first hit sits)"); grouped(b, ["pop", "catpop", "covisit", "repeat", "hybrid"], col="mrr20", legend=False, fs=7.5)
save(fig, "02_models.png")

# ---- 03 blend
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
ms = ["pop", "catpop", "covisit", "repeat", "hybrid"]
a.set_title("Blended recall (0.1 / 0.3 / 0.6)")
vs = [bv("random_cut", "all", "A", m, "otto") for m in ms]
a.bar(range(5), vs, color=[COL[m] for m in ms], width=0.65); label(a, range(5), vs, fs=9); a.set_xticks(range(5)); a.set_xticklabels(["popular", "category", "co-visits", "seen", "seen +\nco-visits"], fontsize=8.5); a.set_ylim(0, 1); a.grid(axis="x", visible=False)
a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
b.set_title("Same models, three weightings")
ws = [("otto", "0.1 / 0.3 / 0.6"), ("equal", "equal thirds"), ("click_heavy", "0.6 / 0.3 / 0.1")]
for i, (w, lab) in enumerate(ws):
    vv = [bv("random_cut", "all", "A", m, w) for m in ms]
    xs = np.arange(5) + (i - 1) * 0.27
    b.bar(xs, vv, width=0.25, color=[BLUE, ORANGE, GREEN][i], label=lab)
b.set_xticks(range(5)); b.set_xticklabels(["popular", "category", "co-visits", "seen", "seen +\nco-visits"], fontsize=8.5); b.set_ylim(0, 1); b.grid(axis="x", visible=False); b.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper left", title="click / cart / order", title_fontsize=8.5)
b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
save(fig, "03_blend.png")

# ---- 04 protocol
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.0))
a.set_title("Training that sees the future (same 20% held out)")
labs = [("covisit", "click"), ("covisit", "blend"), ("catpop", "click"), ("catpop", "blend")]
def tv(proto, m, o):
    return bv(proto, "held-out 20%", "A", m, "otto") if o == "blend" else mv(proto, "held-out 20%", "A", m, o)
x = np.arange(len(labs)); t1 = [tv("random_cut", m, o) for m, o in labs]; t2 = [tv("random_cut_leaky", m, o) for m, o in labs]
a.bar(x - 0.2, t1, width=0.37, color=BLUE, label="trained on the past only"); a.bar(x + 0.2, t2, width=0.37, color=ORANGE, label="also trained on later sessions")
label(a, x - 0.2, t1, "{:.1%}", fs=8, dy=0.006); label(a, x + 0.2, t2, "{:.1%}", fs=8, dy=0.006)
a.set_xticks(x); a.set_xticklabels(["co-visits\nclicks", "co-visits\nblend", "category\nclicks", "category\nblend"], fontsize=8.5); a.set_ylim(0, 0.42); a.grid(axis="x", visible=False); a.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper left")
a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
b.set_title("Cutting at the last event vs at a random one")
labs = [("repeat", "cart"), ("repeat", "order"), ("covisit", "click"), ("hybrid", "click")]
x = np.arange(len(labs)); r1 = [mv("random_cut", "all", "A", m, o) for m, o in labs]; r2 = [mv("last_item", "all", "A", m, o) for m, o in labs]
b.bar(x - 0.2, r1, width=0.37, color=BLUE, label="random cut (used)"); b.bar(x + 0.2, r2, width=0.37, color=ORANGE, label="last event only")
label(b, x - 0.2, r1, "{:.0%}", fs=8, dy=0.01); label(b, x + 0.2, r2, "{:.0%}", fs=8, dy=0.01)
b.set_xticks(x); b.set_xticklabels(["seen items\ncarts", "seen items\norders", "co-visits\nclicks", "seen + co-v.\nclicks"], fontsize=8.5); b.set_ylim(0, 1.15); b.grid(axis="x", visible=False); b.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper right", ncol=1)
b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
save(fig, "04_protocol.png")

# ---- 05 repeats and popularity
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.0))
a.set_title("Recall@20 when seen items are removed"); 
mb = ["pop", "catpop", "covisit"]; w = 0.26; x = np.arange(3)
for i, m in enumerate(mb):
    vs = [mv("random_cut", "all", "B", m, o) for o in OB]
    a.bar(x + (i - 1) * w, vs, width=w * 0.92, color=COL[m], label=NAME[m]); label(a, x + (i - 1) * w, vs, "{:.0%}", fs=7.5, dy=0.006)
a.set_xticks(x); a.set_xticklabels([f"{o}s" for o in OB]); a.set_ylim(0, 0.4); a.grid(axis="x", visible=False); a.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right")
a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
b.set_title("Popularity: answers vs co-visit slots")
ans_top = [float(PO[(PO.objective == o) & (PO.bucket == "top 100")].target_items.iloc[0] / PO[PO.objective == o].target_items.sum()) for o in OB]
cold = [float(PO[(PO.objective == o) & (PO.bucket.str.startswith("cold"))].target_items.iloc[0] / PO[PO.objective == o].target_items.sum()) for o in OB]
cov_top = [float(CV[(CV.model == "covisit") & (CV.objective == o)].slots_top100.iloc[0] / CV[(CV.model == "covisit") & (CV.objective == o)].slots.iloc[0]) for o in OB]
w = 0.26
for i, (vs, lab, c) in enumerate(((ans_top, "answers in the 100 most popular items", ORANGE), (cov_top, "co-visit list slots in those 100 (padding included)", BLUE), (cold, "answers never seen in training", GRAY))):
    b.bar(x + (i - 1) * w, vs, width=w * 0.92, color=c, label=lab); label(b, x + (i - 1) * w, vs, "{:.0%}", fs=7.5, dy=0.01)
b.set_xticks(x); b.set_xticklabels([f"{o}s" for o in OB]); b.set_ylim(0, 0.95); b.grid(axis="x", visible=False); b.legend(frameon=False, labelcolor=INK, fontsize=7.5, loc="upper left")
b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
save(fig, "05_repeats.png")
