# Which items do shoppers click, cart and buy next?

A real online shop's visitor events (views, add-to-carts, purchases) turned into sessions, and a session-based recommender built by hand for three objectives at once: the next click, the next cart, the next order. Five questions:
- what does the funnel from views to carts to orders look like, and how different is recommending for a purchase from recommending for a click;
- how far do popularity, popularity in a category and item-to-item co-visit counts (computed only from the past) get on each objective, and what does a blended score with stated weights say;
- what do the evaluation traps do to the numbers: training on later sessions, cutting a session at its last event, the items a shopper has already seen;
- how much of the answer is popular items, and how much is out of reach for any model trained on the past;
- can every number be recomputed without a data-science library.

The questions follow DataCamp's "Build a Multi-Objective Recommender System" (clicks, carts and orders from sessions; the original uses the OTTO dataset, which can only be downloaded from Kaggle, so a different real shop's events are used). The page with the results and the charts is the build log:

Build log: https://mrrishit909.github.io/projects/session-recommender/

## Data

Retailrocket's e-commerce events: 2,756,101 events by 1,407,580 visitors of one online shop, 2015-05-03 to 2015-09-18: 2,664,312 views, 69,332 add-to-carts and 22,457 purchased items in 17,672 transactions (the counts match the publisher's description). Original publisher: Retailrocket, on Kaggle (https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), which needs a login to download and is NOT used. `download.py` reads the login-free copy on Zenodo (https://zenodo.org/records/10998222, uploader MTandHJ), which holds the same events split by type, and the `categoryid` rows of the item-properties file. **Licence:** the Zenodo record says CC BY 4.0, the original publisher's Kaggle page says CC BY-NC-SA 4.0; the stricter one is treated as binding, so this repo is non-commercial, commits no raw data (`data/` is gitignored) and publishes only aggregate results. Cite: Retailrocket, Retailrocket recommender system dataset (2016), CC BY-NC-SA 4.0. About 109 MB are fetched (checksums in `results/pull.json`).

```
~/tools/venv/bin/pip install pandas numpy matplotlib certifi      # analyze.py and charts.py; check.py needs nothing
python download.py    # data/*  (a few minutes: the item file is streamed and filtered)
python analyze.py     # results/*  (about a minute, under 3 GB)
python check.py       # about 6 minutes, plain Python
python charts.py
```

## Steps

1. **Download** the three event files and the category rows by HTTP range requests, with checksums.
2. **Audit and sessions.** The data has no session id, so a session is one visitor's events with gaps of at most 30 minutes (15 and 60 minutes shown too). 460 exact duplicate rows are dropped, 366 of them add-to-carts; events in the same millisecond are ordered view, cart, purchase.
3. **Funnel.** Sessions, (session, item) pairs, and where purchased items came from: a view, a cart in the session, a cart in any earlier session.
4. **Recommenders, all written by hand and built only from events before the cutoff 2015-08-21** (the last 28 days are the test): most popular, popular in the category of the last item, the items already in the session, item-to-item co-visit counts (each item paired with the next 10 events, once per session, forward in time, separately for the later event being a view, a cart or a purchase; the last 5 items of the session vote with integer weights 60/30/20/15/12), and a hybrid that shows up to 5 seen items then co-visits.
5. **The task.** Each test session with at least 2 events (68,144) is cut at a fixed hash-chosen position; the events before the cut are the input. Answers: the item of the next view (click), the items carted after the cut, the items bought after the cut. Recall@20 and MRR@20 per objective, and a blend with weights fixed up front: 0.10 clicks, 0.30 carts, 0.60 orders (OTTO's), with equal and click-heavy weights beside it.
6. **Traps.** Training on later sessions (same held-out 20% of test sessions), cutting at the last event, answers and lists with seen items removed, recall by popularity of the answer.
7. **Check.** `check.py` recomputes everything in plain Python (csv, math, loops): 663 numbers.
8. **Charts.**

## Results

- **The funnel.** 1,761,675 sessions; 382,712 (22%) have two events or more. 2.5% of sessions have an add-to-cart and 0.81% an order. By event, carts are 2.6% of views and bought items are 33% as many as carts. Of the (session, item) pairs viewed, 1.9% are carted later in the session; of the carted pairs, 27% are bought later in the session. The median time from first view to cart of an item is 66 seconds, from cart to purchase 236 seconds.
- **Buying is mostly repeating.** Of the 21,794 (session, item) purchases, 79% were viewed earlier in the session, 80% carted earlier in the session and 89% carted earlier by the same visitor in some session; 2,365 of the 14,297 sessions with an order (17%) have no cart event in them.
- **Answers already seen.** In the test, 41% of the click answers, 57% of the cart answers and 72% of the order answers are items already in the session (38% of ordered items were already in the cart).
- **Recall@20 by objective** (64,819 click, 5,066 cart, 2,198 order sessions; click / cart / order): most popular 1.0% / 2.5% / 3.7%; popular in category 27% / 32% / 30%; co-visits (never repeats an item) 18% / 2.5% / 1.4%; seen items 41% / 69% / 83%; seen items then co-visits 58% / 71% / 83%. The popular and category lists are not filtered, so they can contain items already seen. Co-visits help only for clicks; for carts and orders the answer is what the shopper already touched, and the hybrid adds 2 points on carts and 0 on orders.
- **With seen items removed** from the answers and the lists (only sessions with a new item in the answer: 38,503 / 1,691 / 489), co-visits score 30% / 9% / 9%, popular in category 23% / 16% / 8%, most popular 0.8% / 1.3% / 6.1%: for carts, the category list beats co-visits.
- **Blended recall@20, weights 0.1 / 0.3 / 0.6:** most popular 3.1%, popular in category 30%, co-visits 3.4%, seen items 74%, seen items then co-visits 77%. With equal weights: 2.4%, 30%, 7.2%, 64%, 71%; with 0.6 on clicks: 1.7%, 29%, 11.5%, 54%, 64%. The ranking of the models is the same under all three weightings; only the co-visits' score changes much, as clicks gain weight.
- **Trap: training on the future.** On the same 12,927 held-out click sessions (a fifth of the test sessions), co-visits built from the past alone score 17.8%; built also from the other later sessions, 21.7%. Their blend goes from 2.9% to 4.1% (42% more), the category list's from 28.8% to 33.2%. The leaky model also has more training data, so part of the gain is just size.
- **Trap: the last-event cut.** Cutting every session at its last event instead of a random position raises the recall of showing seen items from 69% to 87% on carts and from 83% to 96% on orders (2,882 and 1,721 sessions instead of 5,066 and 2,198), because the last event of a buying session is the cart or the purchase of an item already viewed; for co-visit clicks it changes little (17.6% to 16.5%).
- **Popularity.** Only 3.3% of click answers, 4.5% of cart answers and 5.1% of order answers are among the 100 items with most events before the cutoff, yet 38% / 67% / 66% of the co-visit list slots are those items (the lists are padded with popular items when a session's items have few co-visits). 6.4% / 6.3% / 5.2% of the answers are items with no event before the cutoff, which no model trained on the past can name. The co-visit lists name 54,412 distinct items for clicks and 3,025 for orders, against 20 for the popular list.

## Not done, and caveats

- Retailrocket has no session id: sessions are built with a 30-minute gap rule (1,809,161 sessions at 15 minutes, 1,726,714 at 60), and a visitor is a cookie. 75 visitors with more than 500 events (93,060 events, likely bots or shared devices) were not removed.
- Only the leaf `categoryid` (its latest value before the cutoff, 91% of train events have one) is used, not the category tree; the other item properties are hashed and unused.
- The task is cut-and-predict on the test sessions with at least 2 events, one random cut per session, not an online test; the order objective has 2,198 sessions, so its standard errors are wide (see `results/models.csv`).
- Weights, window (10), the 5 weighted items, the 5 seen items and the 28 test days were fixed before the test window was first scored and not tuned; a tuned or learned ranker would do better than these baselines. The co-visit tables use raw counts with no normalisation.
- The leaky comparison trains on more data than the time-respecting one, so size and leakage are confounded; it uses a fifth of the test sessions.
- One shop in 2015; nothing about prices, stock or what the shop's own recommender showed.
- Nothing from the raw data is committed, only aggregates; the licence is as above.
