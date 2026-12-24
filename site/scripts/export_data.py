"""Turn the repository's two CSV files into what the site needs.

  public/data/days.json      one row per trader per day, with traders numbered instead of named
  tests/fixtures/parity.json answers worked out in pandas for the browser engine to match

The daily table follows analysis.py: the same fills, the same dates, the same mood labels.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SITE = Path(__file__).resolve().parents[1]
REPO = SITE.parent
CLOSING = ["Close Long", "Close Short", "Sell", "Buy", "Short > Long", "Long > Short"]

fills = pd.read_csv(REPO / "historical_data.csv", usecols=[
    "Account", "Coin", "Execution Price", "Size USD", "Side", "Timestamp IST", "Start Position", "Direction", "Closed PnL"])
fills.columns = ["who", "coin", "price", "usd", "side", "when", "held", "direction", "pnl"]
fills["when"] = pd.to_datetime(fills.when, format="%d-%m-%Y %H:%M")
fills["day"] = fills.when.dt.normalize()
index = pd.read_csv(REPO / "fear_greed_index.csv", parse_dates=["date"])
index["mood"] = np.select([index.classification.str.contains("Fear"), index.classification.str.contains("Greed")], ["Fear", "Greed"], "Neutral")
mood, value = index.set_index("date").mood, index.set_index("date").value

closing = fills[fills.direction.isin(CLOSING)]
table = closing.groupby(["who", "day"]).pnl.sum().reset_index()
table = table[table.day.isin(mood.index)]
order = table.groupby("who").day.min().reset_index().sort_values(["day", "who"]).who.tolist()
number = {who: i for i, who in enumerate(order)}
days = sorted(table.day.unique())
position = {d: i for i, d in enumerate(days)}

# Which way new positions pointed: the share of the money that opened long
opening = fills[fills.direction.isin(["Open Long", "Open Short"]) & fills.day.isin(mood.index)]
opening = opening.assign(long=opening.usd.where(opening.direction == "Open Long", 0))
opened = opening.groupby(["who", "day"])[["long", "usd"]].sum().query("usd > 0")
opened = (opened.long / opened.usd).reset_index(name="share")
opened["mood"], opened["n"] = opened.day.map(mood), opened.who.map(number)

# The "leverage" proxy from the first version of analysis.py, by coin
proxied = closing[(closing.held != 0) & (closing.usd > 0)].copy()
proxied["proxy"] = (proxied.usd / proxied.held.abs()).clip(1, 100)
coins = proxied.groupby("coin").agg(price=("price", "median"), proxy=("proxy", "median"), fills=("price", "size")).query("fills >= 300").sort_values("price")
coins = coins[~coins.index.str.startswith("@")]  # unnamed spot pairs

rows = table.assign(n=table.who.map(number), d=table.day.map(position)).sort_values(["d", "n"])
data = {
    "days": [f"{d:%Y-%m-%d}" for d in days],
    "mood": [mood[d][0] for d in days],
    "value": [int(value[d]) for d in days],
    "rows": [[int(r.n), int(r.d), round(r.pnl, 2)] for r in rows.itertuples()],
    "opened": [[int(r.n), r.mood[0], round(r.share, 4)] for r in opened.sort_values(["day", "n"]).itertuples()],
    "coins": [[c, float(f"{r.price:.5g}"), round(r.proxy, 2)] for c, r in coins.iterrows()],
}

# ── The same answers, worked out here ──
rows["mood"] = rows.day.map(mood)


def gap(x, how="mean"):
    by = x.groupby("mood").pnl.agg(how)
    return float(by["Fear"] - by["Greed"])


daily = rows.groupby("d").pnl.agg(["sum", "count"])
moods = np.array(data["mood"])


def slid(k):
    m = np.roll(moods, k)
    mean = {s: daily["sum"].to_numpy()[m == s].sum() / daily["count"].to_numpy()[m == s].sum() for s in "FG"}
    return float(mean["F"] - mean["G"])


rows["turn"] = rows.groupby("n").cumcount()
rows["half"] = rows.turn >= rows.groupby("n").pnl.transform("size") / 2


def steady(x):
    by = x.groupby("n").pnl
    score = by.mean() / by.std()
    return score >= score.median()


def edge(x, label):
    fear = x[x.mood == "Fear"]
    on = fear.n.map(label).astype(bool)
    return float(fear[on].pnl.mean() - fear[~on].pnl.mean())


parity = {
    "mean": rows.groupby("mood").pnl.mean().to_dict(), "median": rows.groupby("mood").pnl.median().to_dict(),
    "without": [gap(rows[rows.n != n]) for n in range(len(order))],
    "slid": [slid(k) for k in range(len(days))],
    "steadySame": edge(rows, steady(rows)), "steadyLater": edge(rows[rows.half], steady(rows[~rows.half])),
    "opened": opened.groupby("mood").share.mean().to_dict(),
}
for path, content in ((SITE / "public/data/days.json", data), (SITE / "tests/fixtures/parity.json", parity)):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, separators=(",", ":")), encoding="utf-8")
g = np.array(parity["slid"])
print({k: v for k, v in parity.items() if k not in ("without", "slid")}, len(days), len(order))
print("whale", int(np.argmin(parity["without"])), min(parity["without"]), "as big either way", (abs(g[1:]) >= g[0]).sum(), "bigger", (g[1:] >= g[0]).sum(), len(g) - 1)
print("proxy 1:", sum(c[2] == 1 for c in data["coins"]), "of", len(data["coins"]))
