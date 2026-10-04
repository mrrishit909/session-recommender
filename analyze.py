"""Steps 2-4: audit, the conversion funnel and the session recommenders  ->  results/*.csv

    ~/tools/venv/bin/python analyze.py            (about 10 minutes, under 3 GB; every session is used, nothing is sampled)

Data: Retailrocket, 2,756,101 visitor events of one shop between 2015-05-03 and 2015-09-18 (views, add-to-carts, transactions). The data has NO session id, so a session is
built here: one visitor's events, in time order, split wherever two events are more than 30 minutes apart. Exact duplicate rows are dropped; events with the same millisecond
are ordered view < add-to-cart < transaction, then by item id. Visitor-level numbers are not claimed: a visitor is a cookie.

CONSTANTS, frozen before the first test-window run and never tuned on it (no validation slice was needed because nothing is fitted):
  GAP 30 min; TEST = the last 28 days (sessions that START after the cutoff, 2015-08-21 02:59:47.788 UTC); WINDOW 10 (an item is paired with each of the next 10 events);
  L = 5 recent items form the query, with integer weights 60/30/20/15/12 (about 1/rank); K = 20; SEEN_FIRST = 5 (the hybrid shows up to 5 already-seen items, then co-visits);
  objective weights 0.10 clicks / 0.30 carts / 0.60 orders (the weights the OTTO competition used; chosen up front, not fitted; equal and click-heavy weights are shown too).

The task (OTTO-style, one query per test session with at least 2 events): cut the session at a position that is a fixed hash of (visitor, start time) among 1..n-1;
the events before the cut are the input, the events after it are the answer. Click answer: the item of the next VIEW. Cart answer: the items added to the cart after the cut. Order answer:
the items bought after the cut. A session is scored for an objective only if its answer for it is not empty. Recall@20 = hits / min(answers, 20); MRR@20 = 1 / rank of the first hit.
Standard errors are sd/sqrt(n) over sessions.

Recommenders (all hand-written, all built only from events BEFORE the cutoff, so nothing from the test window leaks):
  pop        the 20 items with most events of the answer's type (views for clicks, carts for carts, transactions for orders);
  catpop     the same inside the category of the last item seen (its latest categoryid before the cutoff), padded with pop;
  repeat     the items already in the session, most recent first (for orders: carted items first), padded with pop;
  covisit    item-to-item counts: for every train session, each item a is paired with the later item b among the next 10 events, once per session, separately for b being a
             view, a cart or a transaction; the query's items vote with their integer weight; items already seen are never recommended; ties by item id; padded with pop;
  hybrid     up to 5 already-seen items (as repeat), then covisit.
Protocol checks: (1) the same models trained with the future (all post-cutoff sessions except the held-out 20%, 'leaky') against the time-respecting ones on the same held-out 20%;
(2) the cut at the last event instead of a random position; (3) repeats: answers and recommendations with already-seen items removed ('new items only');
(4) popularity: recall by how popular the answer item was before the cutoff.
"""
import csv
import heapq
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
D = HERE / "data"
GAP = 30 * 60 * 1000
TEST_DAYS = 28
WINDOW = 10
WEIGHTS = (60, 30, 20, 15, 12)
K = 20
SEEN_FIRST = 5
OBJ = ("click", "cart", "order")
OBJ_W = {"otto": (0.1, 0.3, 0.6), "equal": (1 / 3, 1 / 3, 1 / 3), "click_heavy": (0.6, 0.3, 0.1)}
MODELS_A = ("pop", "catpop", "repeat", "covisit", "hybrid")
MODELS_B = ("pop", "catpop", "covisit")
VIEW, CART, ORDER = 0, 1, 2


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.") + f"{ms % 1000:03d}"


def write(name, header, rows):
    with open(R / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def load():
    parts = []
    for name, t in (("view", VIEW), ("addtocart", CART), ("transaction", ORDER)):
        x = pd.read_csv(D / f"{name}.tsv", sep="\t")
        x["t"] = t
        parts.append(x[["USER", "TIMESTAMP", "t", "ITEM"]])
    ev = pd.concat(parts, ignore_index=True)
    raw = len(ev)
    rawc = Counter(ev["t"])
    ev = ev.drop_duplicates().sort_values(["USER", "TIMESTAMP", "t", "ITEM"], kind="stable").reset_index(drop=True)
    return ev, raw, rawc


def sessions_of(u, ts, gap):
    new = np.r_[True, (u[1:] != u[:-1]) | (ts[1:] - ts[:-1] > gap)]
    st = np.flatnonzero(new)
    return st, np.r_[st[1:], len(u)]


class State:
    """Everything a recommender knows: counts by event type, the item-to-item tables, the category lists."""
    def __init__(self, ranges, IT, TY, cat_of):
        self.pop = [Counter(), Counter(), Counter()]
        self.M = [defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)]
        for s, e in ranges:
            for i in range(s, e):
                self.pop[TY[i]][IT[i]] += 1
            seen = set()
            for i in range(s, e):
                a = IT[i]
                for j in range(i + 1, min(e, i + 1 + WINDOW)):
                    if IT[j] != a:
                        seen.add((a, IT[j], TY[j]))
            for a, b, t in seen:
                self.M[t][a][b] += 1
        self.top = [[it for it, _ in sorted(p.items(), key=lambda kv: (-kv[1], kv[0]))[:3000]] for p in self.pop]
        self.catlist = []
        for t in range(3):
            byc = defaultdict(list)
            for it, c in self.pop[t].items():
                if it in cat_of:
                    byc[cat_of[it]].append((-c, it))
            self.catlist.append({c: [it for _, it in heapq.nsmallest(K, v)] for c, v in byc.items()})
        self.cat_of = cat_of


def pad(rec, chosen, lst, ban):
    for b in lst:
        if len(rec) >= K:
            break
        if b not in chosen and b not in ban:
            rec.append(b)
            chosen.add(b)
    return rec


def covisit(st, t, recent):
    sc = Counter()
    for w, a in zip(WEIGHTS, recent[:len(WEIGHTS)]):
        for b, c in st.M[t].get(a, {}).items():
            sc[b] += w * c
    return sc


def recommend(st, model, t, pi, pt, mode):
    """pi, pt: the items and event types of the input, in time order. mode 'A' lets seen items be recommended (pop, catpop, repeat, hybrid); 'B' removes them."""
    seen = set(pi)
    recent = []
    for it in reversed(pi):
        if it not in recent:
            recent.append(it)
    ban = seen if mode == "B" else ()
    if model == "pop":
        return pad([], set(), st.top[t], ban)
    if model == "catpop":
        c = st.cat_of.get(pi[-1])
        rec = []
        ch = set()
        for b in st.catlist[t].get(c, []):
            if b not in ban:
                rec.append(b)
                ch.add(b)
        return pad(rec, ch, st.top[t], ban)
    if model in ("covisit", "hybrid"):
        head = []
        if model == "hybrid":
            head = repeat_list(recent, pi, pt, t)[:SEEN_FIRST]
        sc = covisit(st, t, recent)
        rank = heapq.nsmallest(K, ((-s, b) for b, s in sc.items() if b not in seen))
        rec = list(head)
        ch = set(rec)
        for _, b in rank:
            if len(rec) >= K:
                break
            if b not in ch:
                rec.append(b)
                ch.add(b)
        return pad(rec, ch, st.top[t], seen)
    if model == "repeat":
        rec = repeat_list(recent, pi, pt, t)[:K]
        return pad(rec, set(rec), st.top[t], ())
    raise ValueError(model)


def repeat_list(recent, pi, pt, t):
    if t != 2:
        return recent
    carted = []
    for it, ty in zip(reversed(pi), reversed(pt)):
        if ty == CART and it not in carted:
            carted.append(it)
    return carted + [it for it in recent if it not in carted]


def mean_se(v):
    n = len(v)
    m = sum(v) / n
    if n < 2:
        return m, float("nan")
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n)


def main():
    R.mkdir(exist_ok=True)
    ev, raw, rawc = load()
    u = ev["USER"].to_numpy(); ts = ev["TIMESTAMP"].to_numpy()
    U, TS, IT, TY = u.tolist(), ts.tolist(), ev["ITEM"].tolist(), ev["t"].tolist()
    st_, en_ = sessions_of(u, ts, GAP)
    ST, EN = st_.tolist(), en_.tolist()
    nses = len(ST)
    tmax = max(TS)
    T = tmax - TEST_DAYS * 86400 * 1000
    print("sessions", nses, "cutoff", iso(T), flush=True)

    # ---------- audit ----------
    typ = Counter(TY)
    ev_user_cnt = Counter(U)
    heavy = [x for x, c in ev_user_cnt.items() if c > 500]
    n15 = len(sessions_of(u, ts, 15 * 60 * 1000)[0]); n60 = len(sessions_of(u, ts, 60 * 60 * 1000)[0])
    lens = [e - s for s, e in zip(ST, EN)]
    cat_rows = [ln.split("\t") for ln in open(D / "item_category.tsv")]
    best = {}
    for tsr, it, _, val in cat_rows:                     # the latest categoryid known before the cutoff, per item
        tsr = int(tsr)
        if tsr < T and (int(it) not in best or tsr >= best[int(it)][0]):
            best[int(it)] = (tsr, int(val))
    cat_of = {it: c for it, (_, c) in best.items()}
    train_ranges, test_all, strad = [], [], 0
    for s, e in zip(ST, EN):
        if TS[s] < T:
            e2 = bisect_left(TS, T, s, e)
            train_ranges.append((s, e2))
            strad += e2 < e
        else:
            test_all.append((s, e))
    train_users = {U[s] for s, _ in train_ranges}
    test = [(s, e) for s, e in test_all if e - s >= 2]
    train_events = sum(e - s for s, e in train_ranges)
    cat_cov = sum(1 for s, e in train_ranges for i in range(s, e) if IT[i] in cat_of) / train_events
    audit = [("events in the three files", raw), ("exact duplicate rows dropped", raw - len(ev)), ("  of them views", rawc[VIEW] - Counter(TY)[VIEW]), ("  of them add-to-carts", rawc[CART] - Counter(TY)[CART]), ("events used", len(ev)), ("views", typ[VIEW]), ("add-to-carts", typ[CART]), ("transactions (item rows)", typ[ORDER]),
             ("visitors", len(ev_user_cnt)), ("items touched", len(set(IT))), ("first event (UTC)", iso(min(TS))), ("last event (UTC)", iso(tmax)),
             ("visitors with more than 500 events", len(heavy)), ("events of those visitors", sum(ev_user_cnt[x] for x in heavy)),
             ("sessions, 15 min gap", n15), ("sessions, 30 min gap", nses), ("sessions, 60 min gap", n60),
             ("sessions with at least 2 events", sum(1 for x in lens if x >= 2)), ("longest session (events)", max(lens)),
             ("test cutoff (UTC)", iso(T)), ("train sessions (started before the cutoff)", len(train_ranges)), ("train events", train_events), ("sessions cut at the cutoff (their later events unused)", strad),
             ("test sessions (started after the cutoff)", len(test_all)), ("test sessions with at least 2 events", len(test)),
             ("test visitors who also have train events", sum(1 for s, e in test_all if U[s] in train_users)), ("test visitors in all", len(test_all)),
             ("train events whose item has a category", round(cat_cov, 12)), ("items with a category before the cutoff", len(cat_of))]
    print("audit done", flush=True)

    # ---------- funnel (all sessions) ----------
    f_sess = Counter(); pairs = Counter(); t_vc, t_co = [], []
    vis_ord = vis_ord_cart_any = vis_ord_cart_sess = 0
    i0 = 0
    ses_by_user = defaultdict(list)
    for s, e in zip(ST, EN):
        ses_by_user[U[s]].append((s, e))
    for user, sl in ses_by_user.items():
        cart_seen_before = {}                              # item -> time of the first cart by this visitor (any earlier session)
        for s, e in sl:
            fv, fc, fo = {}, {}, {}
            for i in range(s, e):
                d = (fv, fc, fo)[TY[i]]
                d.setdefault(IT[i], i)
            f_sess["sessions"] += 1
            f_sess["with view"] += bool(fv); f_sess["with cart"] += bool(fc); f_sess["with order"] += bool(fo)
            f_sess["cart and order"] += bool(fc and fo); f_sess["order without cart in session"] += bool(fo and not fc)
            for it, p in fv.items():
                pairs["viewed"] += 1
                if it in fc and fc[it] > p:
                    pairs["viewed then carted"] += 1; t_vc.append((TS[fc[it]] - TS[p]) / 1000)
            for it, p in fc.items():
                pairs["carted"] += 1
                if it in fo and fo[it] > p:
                    pairs["carted then ordered"] += 1; t_co.append((TS[fo[it]] - TS[p]) / 1000)
            for it, p in fo.items():
                pairs["ordered"] += 1
                pairs["ordered, carted before in session"] += it in fc and fc[it] < p
                pairs["ordered, viewed before in session"] += it in fv and fv[it] < p
                pairs["ordered, carted before by the visitor (any session)"] += (it in fc and fc[it] < p) or (it in cart_seen_before and cart_seen_before[it] < TS[s])
            for it, p in fc.items():
                cart_seen_before.setdefault(it, TS[p])
    med = lambda v: float(np.median(v))
    funnel = [("views", typ[VIEW]), ("add-to-carts", typ[CART]), ("transaction item rows", typ[ORDER]), ("distinct transactions", len(set(pd.read_csv(D / "transaction.tsv", sep="\t")["TRANSACTION_ID"])))]
    funnel += [(f"sessions {k}", v) for k, v in f_sess.items()] + [(f"(session, item) pairs {k}", v) for k, v in pairs.items()]
    funnel += [("median seconds, first view to first cart (same item, session)", med(t_vc)), ("median seconds, first cart to first order (same item, session)", med(t_co))]
    write("audit.csv", ["key", "value"], audit)
    write("funnel.csv", ["key", "value"], funnel)
    print("funnel done", flush=True)

    # ---------- recommenders ----------
    def group_of(s):                                          # 1 in 5 post-cutoff sessions is held out of the 'leaky' model's training
        return (U[s] * 40503 + TS[s] * 69069 + 12345) % 4294967296 % 5 == 0

    def cases(proto):
        for s, e in test:
            n = e - s
            h = (U[s] * 2654435761 + TS[s]) % 4294967296
            k = n - 1 if proto == "last_item" else 1 + h % (n - 1)
            pi, pt = IT[s:s + k], TY[s:s + k]
            fut = range(s + k, e)
            ans = {0: next((IT[i] for i in fut if TY[i] == VIEW), None), 1: [], 2: []}
            for i in fut:
                if TY[i] == CART and IT[i] not in ans[1]:
                    ans[1].append(IT[i])
                if TY[i] == ORDER and IT[i] not in ans[2]:
                    ans[2].append(IT[i])
            ans[0] = [] if ans[0] is None else [ans[0]]
            yield group_of(s), pi, pt, ans

    def score(rec, ans):
        hits = [i for i, b in enumerate(rec[:K]) if b in ans]
        return len(hits) / min(len(ans), K), (1 / (hits[0] + 1) if hits else 0.0)

    st = State(train_ranges, IT, TY, cat_of)
    print("state built", sum(len(r) for r in st.M[0].values()), flush=True)
    allc = Counter()
    for t in range(3):
        allc.update(st.pop[t])
    rank_all = {it: r for r, (it, _) in enumerate(sorted(allc.items(), key=lambda kv: (-kv[1], kv[0])))}
    top100 = {it for it, r in rank_all.items() if r < 100}

    def bucket(it):
        r = rank_all.get(it)
        return "cold (no event before the cutoff)" if r is None else "top 100" if r < 100 else "101 to 1,000" if r < 1000 else "rank 1,001 and below"

    BUCKETS = ["top 100", "101 to 1,000", "rank 1,001 and below", "cold (no event before the cutoff)"]
    res = defaultdict(list)                                   # (proto, mode, model, objective) -> [(held-out flag, recall, rr)]
    rep = defaultdict(Counter)                                # repeats
    pop_hits = defaultdict(Counter); slots = defaultdict(Counter); distinct = defaultdict(set)
    for proto in ("random_cut", "last_item"):
        for g, pi, pt, ans in cases(proto):
            seen = set(pi)
            for t in range(3):
                a = ans[t]
                if not a:
                    continue
                if proto == "random_cut":
                    rep[t]["sessions"] += 1; rep[t]["target items"] += len(a); rep[t]["target items already seen"] += sum(1 for b in a if b in seen)
                    if t == 2:
                        rep[t]["target items already carted"] += sum(1 for b in a if b in {i for i, y in zip(pi, pt) if y == CART})
                    aB = [b for b in a if b not in seen]
                    rep[t]["sessions left with new items only"] += bool(aB)
                for model in MODELS_A:
                    rec = recommend(st, model, t, pi, pt, "A")
                    res[(proto, "A", model, t)].append((g, *score(rec, a)))
                    if proto == "random_cut" and model in ("pop", "covisit", "hybrid"):
                        sa = set(a)
                        for b in a:
                            pop_hits[(model, t, bucket(b))]["targets"] += 1
                            pop_hits[(model, t, bucket(b))]["hits"] += b in rec[:K]
                        slots[(model, t)]["slots"] += len(rec[:K]); slots[(model, t)]["slots in the 100 most popular"] += sum(1 for b in rec[:K] if b in top100)
                        distinct[(model, t)].update(rec[:K])
                aB = [b for b in a if b not in seen]
                if aB:
                    for model in MODELS_B:
                        res[(proto, "B", model, t)].append((g, *score(recommend(st, model, t, pi, pt, "B"), aB)))
        print("evaluated", proto, flush=True)

    # ---------- the leaky model, on the same 20% held-out sessions ----------
    del st
    keep = [(s, e) for s, e in test_all if not group_of(s)]
    st2 = State(train_ranges + keep, IT, TY, cat_of)
    for g, pi, pt, ans in cases("random_cut"):
        if not g:
            continue
        for t in range(3):
            if ans[t]:
                for model in ("pop", "catpop", "covisit", "hybrid"):
                    res[("leaky", "A", model, t)].append((g, *score(recommend(st2, model, t, pi, pt, "A"), ans[t])))
    del st2
    print("leaky done", flush=True)

    rows = []
    for (proto, mode, model, t), v in sorted(res.items(), key=lambda kv: (kv[0][0], kv[0][1], MODELS_A.index(kv[0][2]), kv[0][3])):
        sets = [("all", v)] if proto != "leaky" else [("held-out 20%", v)]
        if proto == "random_cut" and mode == "A":
            sets.append(("held-out 20%", [x for x in v if x[0]]))
        for label, vv in sets:
            r_, se_r = mean_se([x[1] for x in vv]); m_, se_m = mean_se([x[2] for x in vv])
            proto_label = proto if proto != "leaky" else "random_cut_leaky"
            rows.append((proto_label, label, mode, model, OBJ[t], len(vv), r_, se_r, m_, se_m))
    write("models.csv", ["protocol", "sessions", "mode", "model", "objective", "n", "recall20", "se_recall20", "mrr20", "se_mrr20"], rows)
    lookup = {(r[0], r[1], r[2], r[3], r[4]): r for r in rows}
    brows = []
    for (proto, sset, mode, model, _o) in sorted({k[:4] + (None,) for k in lookup}, key=lambda k: tuple(str(x) for x in k)):
        for wname, w in OBJ_W.items():
            rr = [lookup.get((proto, sset, mode, model, o)) for o in OBJ]
            if all(rr):
                brows.append((proto, sset, mode, model, wname, sum(wi * r[6] for wi, r in zip(w, rr)), sum(wi * r[8] for wi, r in zip(w, rr))))
    write("blend.csv", ["protocol", "sessions", "mode", "model", "weights", "blend_recall20", "blend_mrr20"], brows)
    write("repeats.csv", ["objective", "sessions", "target_items", "already_seen", "already_carted", "sessions_with_new_items"],
          [(OBJ[t], rep[t]["sessions"], rep[t]["target items"], rep[t]["target items already seen"], rep[t]["target items already carted"], rep[t]["sessions left with new items only"]) for t in range(3)])
    prows = []
    for t in range(3):
        for b in BUCKETS:
            n_t = pop_hits[("pop", t, b)]["targets"]
            prows.append((OBJ[t], b, n_t) + tuple(pop_hits[(m, t, b)]["hits"] for m in ("pop", "covisit", "hybrid")))
    write("popularity.csv", ["objective", "bucket", "target_items", "hits_pop", "hits_covisit", "hits_hybrid"], prows)
    write("coverage.csv", ["model", "objective", "slots", "slots_top100", "distinct_items"],
          [(m, OBJ[t], slots[(m, t)]["slots"], slots[(m, t)]["slots in the 100 most popular"], len(distinct[(m, t)])) for m in ("pop", "covisit", "hybrid") for t in range(3)])
    print("wrote results", flush=True)


if __name__ == "__main__":
    main()
