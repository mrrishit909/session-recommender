"""Step 5: recompute every number in results/ in plain Python (csv, math, datetime; no pandas, numpy or any library).

    ~/tools/venv/bin/python check.py     -> "check.py: N recomputed numbers agree with results/"

It re-reads the three event files, drops duplicates, builds the sessions, the funnel, the co-visit tables and every recommendation again with different code (a row-per-visitor
grouping, integer-keyed tables, a full sort instead of a heap), then compares each cell of audit/funnel/models/blend/repeats/popularity/coverage.csv: counts exactly, other numbers to a
relative tolerance of 1e-9. Nothing here is fitted, so everything can be recounted exactly.
"""
import csv
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"
GAPMS, WIN, K, SEEN1 = 1800000, 10, 20, 5
W5 = [60, 30, 20, 15, 12]
checked = 0
EPS = 1e-9


def fail(msg):
    sys.exit("check.py FAILED: " + msg)


def cmp_table(name, expect, keycols):
    """expect: dict key-tuple -> list of values for the remaining columns, in file order."""
    global checked
    rows = list(csv.reader(open(RES / name)))
    head, body = rows[0], rows[1:]
    if len(body) != len(expect):
        fail(f"{name}: {len(body)} rows in file, {len(expect)} recomputed")
    for r in body:
        key = tuple(r[:keycols])
        if key not in expect:
            fail(f"{name}: unexpected row {key}")
        want = expect[key]
        for col, (got, w) in enumerate(zip(r[keycols:], want)):
            if isinstance(w, str):
                ok = got == w
            elif isinstance(w, int):
                ok = got.lstrip("-").isdigit() and int(got) == w
            else:
                g = float(got)
                ok = (math.isnan(w) and math.isnan(g)) or abs(g - w) <= EPS * max(abs(w), 1e-300) or g == w
            if not ok:
                fail(f"{name} {key} column {head[keycols + col]}: file {got}, recomputed {w}")
            checked += 1


def iso(ms):
    return datetime.fromtimestamp(ms // 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.") + "%03d" % (ms % 1000)


def median(v):
    v = sorted(v); n = len(v)
    return float(v[n // 2]) if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def mean_se(v):
    n = len(v); m = sum(v) / n
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n) if n > 1 else float("nan"))


def main():
    # ---- events, duplicates, order ----
    rawc = [0, 0, 0]
    seen_rows = set()
    for t, name in enumerate(("view", "addtocart", "transaction")):
        with open(HERE / "data" / f"{name}.tsv") as f:
            rd = csv.reader(f, delimiter="\t"); next(rd)
            for r in rd:
                rawc[t] += 1
                seen_rows.add((int(r[1]), int(r[0]), t, int(r[2])))      # visitor, timestamp, type, item
    raw = sum(rawc)
    evs = sorted(seen_rows)
    del seen_rows
    n = len(evs)
    usedc = [0, 0, 0]
    for e in evs:
        usedc[e[2]] += 1
    tmin, tmax = min(e[1] for e in evs), max(e[1] for e in evs)
    # a session is a run of one visitor's events whose neighbours are at most 30 minutes apart
    def sessions(gap):
        out, s = [], 0
        for i in range(1, n + 1):
            if i == n or evs[i][0] != evs[i - 1][0] or evs[i][1] - evs[i - 1][1] > gap:
                out.append((s, i)); s = i
        return out
    S = sessions(GAPMS)
    n15, n60 = len(sessions(15 * 60000)), len(sessions(60 * 60000))
    T = tmax - 28 * 86400000
    perv = {}
    for e in evs:
        perv[e[0]] = perv.get(e[0], 0) + 1
    heavy = [v for v, c in perv.items() if c > 500]
    # categories: the latest categoryid per item strictly before the cutoff
    best = {}
    for line in open(HERE / "data" / "item_category.tsv"):
        a = line.rstrip("\r\n").split("\t")
        tsr, it, val = int(a[0]), int(a[1]), int(a[3])
        if tsr < T and (it not in best or tsr >= best[it][0]):
            best[it] = (tsr, val)
    cat = {it: v[1] for it, v in best.items()}
    # train = events before T of sessions that began before T; test = sessions beginning at or after T
    train, test_all, cut_sessions = [], [], 0
    for s, e in S:
        if evs[s][1] < T:
            e2 = s
            while e2 < e and evs[e2][1] < T:
                e2 += 1
            train.append((s, e2)); cut_sessions += e2 < e
        else:
            test_all.append((s, e))
    test = [(s, e) for s, e in test_all if e - s >= 2]
    train_users = set(evs[s][0] for s, _ in train)
    tev = sum(e - s for s, e in train)
    withcat = sum(1 for s, e in train for i in range(s, e) if evs[i][3] in cat)
    lens = [e - s for s, e in S]
    audit = {
        "events in the three files": raw, "exact duplicate rows dropped": raw - n, "  of them views": rawc[0] - usedc[0], "  of them add-to-carts": rawc[1] - usedc[1], "events used": n,
        "views": usedc[0], "add-to-carts": usedc[1], "transactions (item rows)": usedc[2], "visitors": len(perv), "items touched": len(set(e[3] for e in evs)),
        "first event (UTC)": iso(tmin), "last event (UTC)": iso(tmax), "visitors with more than 500 events": len(heavy), "events of those visitors": sum(perv[v] for v in heavy),
        "sessions, 15 min gap": n15, "sessions, 30 min gap": len(S), "sessions, 60 min gap": n60, "sessions with at least 2 events": sum(1 for x in lens if x >= 2), "longest session (events)": max(lens),
        "test cutoff (UTC)": iso(T), "train sessions (started before the cutoff)": len(train), "train events": tev, "sessions cut at the cutoff (their later events unused)": cut_sessions,
        "test sessions (started after the cutoff)": len(test_all), "test sessions with at least 2 events": len(test),
        "test sessions whose visitor also has train events": sum(1 for s, e in test_all if evs[s][0] in train_users),
        "train events whose item has a category": withcat / tev, "items with a category before the cutoff": len(cat)}
    cmp_table("audit.csv", {(k,): [v] for k, v in audit.items()}, 1)
    print("audit ok", checked, flush=True)

    # ---- funnel ----
    tx_ids = set(int(r[3]) for r in csv.reader(open(HERE / "data" / "transaction.tsv"), delimiter="\t") if r[3].isdigit())
    c = {k: 0 for k in ("sessions", "with view", "with cart", "with order", "cart and order", "order without cart in session")}
    p = {k: 0 for k in ("viewed", "viewed then carted", "carted", "carted then ordered", "ordered", "ordered, carted before in session", "ordered, viewed before in session",
                        "ordered, carted before by the visitor (any session)")}
    tvc, tco = [], []
    prev_user, first_cart = None, {}
    for s, e in S:
        user = evs[s][0]
        if user != prev_user:
            prev_user, first_cart = user, {}
        fv, fc, fo = {}, {}, {}
        for i in range(s, e):
            _, tsx, ty, it = evs[i]
            d = fv if ty == 0 else fc if ty == 1 else fo
            if it not in d:
                d[it] = i
        c["sessions"] += 1; c["with view"] += 1 if fv else 0; c["with cart"] += 1 if fc else 0; c["with order"] += 1 if fo else 0
        c["cart and order"] += 1 if fc and fo else 0; c["order without cart in session"] += 1 if fo and not fc else 0
        for it, i in fv.items():
            p["viewed"] += 1
            if it in fc and fc[it] > i:
                p["viewed then carted"] += 1; tvc.append((evs[fc[it]][1] - evs[i][1]) / 1000)
        for it, i in fc.items():
            p["carted"] += 1
            if it in fo and fo[it] > i:
                p["carted then ordered"] += 1; tco.append((evs[fo[it]][1] - evs[i][1]) / 1000)
        for it, i in fo.items():
            p["ordered"] += 1
            if it in fc and fc[it] < i:
                p["ordered, carted before in session"] += 1
            if it in fv and fv[it] < i:
                p["ordered, viewed before in session"] += 1
            if (it in fc and fc[it] < i) or (it in first_cart and first_cart[it] < evs[s][1]):
                p["ordered, carted before by the visitor (any session)"] += 1
        for it, i in fc.items():
            if it not in first_cart:
                first_cart[it] = evs[i][1]
    fun = {"views": usedc[0], "add-to-carts": usedc[1], "transaction item rows": usedc[2], "distinct transactions": len(tx_ids)}
    fun.update({"sessions " + k: v for k, v in c.items()})
    fun.update({"(session, item) pairs " + k: v for k, v in p.items()})
    fun["median seconds, first view to first cart (same item, session)"] = median(tvc)
    fun["median seconds, first cart to first order (same item, session)"] = median(tco)
    cmp_table("funnel.csv", {(k,): [v] for k, v in fun.items()}, 1)
    print("funnel ok", checked, flush=True)

    # ---- the recommenders ----
    def build(ranges):
        pop = [{}, {}, {}]
        M = [{}, {}, {}]
        for s, e in ranges:
            its = [evs[i][3] for i in range(s, e)]
            tys = [evs[i][2] for i in range(s, e)]
            for it, ty in zip(its, tys):
                pop[ty][it] = pop[ty].get(it, 0) + 1
            pairs = set()
            m = len(its)
            for i in range(m):
                for j in range(i + 1, min(m, i + 1 + WIN)):
                    if its[j] != its[i]:
                        pairs.add((tys[j], its[i], its[j]))
            for ty, a, b in pairs:
                row = M[ty].setdefault(a, {})
                row[b] = row.get(b, 0) + 1
        top = [[it for it, _ in sorted(pop[t].items(), key=lambda kv: (-kv[1], kv[0]))[:3000]] for t in range(3)]
        catlist = []
        for t in range(3):
            by = {}
            for it, cnt in pop[t].items():
                if it in cat:
                    by.setdefault(cat[it], []).append((-cnt, it))
            catlist.append({ck: [it for _, it in sorted(v)[:K]] for ck, v in by.items()})
        return pop, M, top, catlist

    def uniq_recent(pi):
        out, have = [], set()
        for it in pi[::-1]:
            if it not in have:
                have.add(it); out.append(it)
        return out

    def fill(rec, base, banned):
        have = set(rec)
        for b in base:
            if len(rec) >= K:
                break
            if b not in have and b not in banned:
                rec.append(b); have.add(b)
        return rec

    def own_first(pi, pt, t):
        rec = uniq_recent(pi)
        if t == 2:
            carted = uniq_recent([it for it, ty in zip(pi, pt) if ty == 1])
            rec = carted + [it for it in rec if it not in set(carted)]
        return rec

    def covis_top(M, t, pi):
        sc = {}
        seen = set(pi)
        for w, a in zip(W5, uniq_recent(pi)[:5]):
            for b, cn in M[t].get(a, {}).items():
                sc[b] = sc.get(b, 0) + w * cn
        order = sorted(((-v, b) for b, v in sc.items() if b not in seen))
        return [b for _, b in order[:K]]

    def recs(model, ST, t, pi, pt, mode):
        pop, M, top, catlist = ST
        seen = set(pi)
        ban = seen if mode == "B" else set()
        if model == "pop":
            return fill([], top[t], ban)
        if model == "catpop":
            ck = cat.get(pi[-1])
            return fill([b for b in catlist[t].get(ck, []) if b not in ban], top[t], ban)
        if model == "covisit":
            return fill(covis_top(M, t, pi), top[t], seen)
        if model == "hybrid":
            head = own_first(pi, pt, t)[:SEEN1]
            return fill(head + [b for b in covis_top(M, t, pi) if b not in head], top[t], seen)
        if model == "repeat":
            return fill(own_first(pi, pt, t)[:K], top[t], set())

    def grp(s):
        return ((evs[s][0] * 40503 + evs[s][1] * 69069 + 12345) % 4294967296) % 5 == 0

    def queries(proto):
        for s, e in test:
            m = e - s
            h = (evs[s][0] * 2654435761 + evs[s][1]) % 4294967296
            k = m - 1 if proto == "last_item" else 1 + h % (m - 1)
            pi = [evs[i][3] for i in range(s, s + k)]; pt = [evs[i][2] for i in range(s, s + k)]
            nxt = [evs[i][3] for i in range(s + k, e) if evs[i][2] == 0][:1]
            carts, orders = [], []
            for i in range(s + k, e):
                if evs[i][2] == 1 and evs[i][3] not in carts:
                    carts.append(evs[i][3])
                if evs[i][2] == 2 and evs[i][3] not in orders:
                    orders.append(evs[i][3])
            yield grp(s), pi, pt, [nxt, carts, orders]

    def sc(rec, ans):
        pos = [i for i in range(min(len(rec), K)) if rec[i] in ans]
        return len(pos) / min(len(ans), K), (1.0 / (pos[0] + 1) if pos else 0.0)

    ST = build(train)
    allc = {}
    for t in range(3):
        for it, cn in ST[0][t].items():
            allc[it] = allc.get(it, 0) + cn
    order_all = sorted(allc, key=lambda it: (-allc[it], it))
    rank = {it: r for r, it in enumerate(order_all)}
    top100 = set(order_all[:100])
    BK = ["top 100", "101 to 1,000", "rank 1,001 and below", "cold (no event before the cutoff)"]
    def bucket(it):
        r = rank.get(it)
        return BK[3] if r is None else BK[0] if r < 100 else BK[1] if r < 1000 else BK[2]
    OBJ = ("click", "cart", "order")
    res, rep, hitb, slot, dist = {}, {}, {}, {}, {}
    def put(key, g, a, b):
        res.setdefault(key, []).append((g, a, b))
    for proto in ("random_cut", "last_item"):
        for g, pi, pt, ans in queries(proto):
            seen = set(pi)
            carted_in = set(it for it, ty in zip(pi, pt) if ty == 1)
            for t in range(3):
                a = ans[t]
                if not a:
                    continue
                if proto == "random_cut":
                    r = rep.setdefault(t, [0, 0, 0, 0, 0])
                    r[0] += 1; r[1] += len(a); r[2] += sum(1 for b in a if b in seen); r[3] += sum(1 for b in a if b in carted_in) if t == 2 else 0
                    r[4] += 1 if any(b not in seen for b in a) else 0
                for model in ("pop", "catpop", "repeat", "covisit", "hybrid"):
                    rec = recs(model, ST, t, pi, pt, "A")
                    put((proto, "all", "A", model, OBJ[t]), g, *sc(rec, a))
                    if proto == "random_cut" and model in ("pop", "covisit", "hybrid"):
                        for b in a:
                            h = hitb.setdefault((model, t, bucket(b)), [0, 0])
                            h[0] += 1; h[1] += 1 if b in rec[:K] else 0
                        z = slot.setdefault((model, t), [0, 0]); z[0] += len(rec[:K]); z[1] += sum(1 for b in rec[:K] if b in top100)
                        dist.setdefault((model, t), set()).update(rec[:K])
                aB = [b for b in a if b not in seen]
                if aB:
                    for model in ("pop", "catpop", "covisit"):
                        put((proto, "all", "B", model, OBJ[t]), g, *sc(recs(model, ST, t, pi, pt, "B"), aB))
        print("evaluated", proto, checked, flush=True)
    ST = None
    ST2 = build(train + [(s, e) for s, e in test_all if not grp(s)])
    for g, pi, pt, ans in queries("random_cut"):
        if g:
            for t in range(3):
                if ans[t]:
                    for model in ("pop", "catpop", "covisit", "hybrid"):
                        put(("random_cut_leaky", "held-out 20%", "A", model, OBJ[t]), g, *sc(recs(model, ST2, t, pi, pt, "A"), ans[t]))
    ST2 = None
    exp, look = {}, {}
    for (proto, sset, mode, model, ob), v in list(res.items()):
        sets = [(sset, v)]
        if proto == "random_cut" and mode == "A":
            sets.append(("held-out 20%", [x for x in v if x[0]]))
        for label, vv in sets:
            r_, sr = mean_se([x[1] for x in vv]); m_, sm = mean_se([x[2] for x in vv])
            exp[(proto, label, mode, model, ob)] = [len(vv), r_, sr, m_, sm]
            look[(proto, label, mode, model, ob)] = (r_, m_)
    cmp_table("models.csv", exp, 5)
    wsets = {"otto": (0.1, 0.3, 0.6), "equal": (1 / 3, 1 / 3, 1 / 3), "click_heavy": (0.6, 0.3, 0.1)}
    bl = {}
    for (proto, label, mode, model, ob) in look:
        for wn, w in wsets.items():
            parts = [look.get((proto, label, mode, model, o)) for o in OBJ]
            if all(parts):
                bl[(proto, label, mode, model, wn)] = [sum(wi * q[0] for wi, q in zip(w, parts)), sum(wi * q[1] for wi, q in zip(w, parts))]
    cmp_table("blend.csv", bl, 5)
    cmp_table("repeats.csv", {(OBJ[t],): rep[t] for t in range(3)}, 1)
    cmp_table("popularity.csv", {(OBJ[t], b): [hitb[("pop", t, b)][0]] + [hitb[(m, t, b)][1] for m in ("pop", "covisit", "hybrid")] for t in range(3) for b in BK}, 2)
    cmp_table("coverage.csv", {(m, OBJ[t]): [slot[(m, t)][0], slot[(m, t)][1], len(dist[(m, t)])] for m in ("pop", "covisit", "hybrid") for t in range(3)}, 2)
    print(f"check.py: {checked} recomputed numbers agree with results/")


if __name__ == "__main__":
    main()
