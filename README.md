# Trader Performance vs Market Sentiment (Fear/Greed)
### Primetrade.ai — Yashvi Patodi

**[Try it in your browser](https://yashvipatodi.github.io/Trader-Sentiment-Analysis/)**: leave out traders one
by one, line the moods up with the wrong dates, and see which findings hold. The site is in `site/` and
recomputes the results in JavaScript, tested against pandas.

**Question:** do crypto traders make more money when the market is fearful?

**Answer:** on average fear days earned $1,452 more per trader, but this data can't show that fear is the reason.
One trader out of 32 produces the whole gap. Leave them out and greed days lead by $274.

---

## Setup & Run

Both datasets are in this repository, so it runs as cloned:

```bash
pip install -r requirements.txt
python analysis.py                # prints every number below and redraws the charts

pip install notebook pytest       # optional
jupyter notebook Primetrade_Sentiment_Analysis.ipynb
python -m pytest tests
```

---

## Methodology

**Data:** 211,224 fills on Hyperliquid from 32 accounts, and 2,644 daily Fear/Greed index readings. They overlap on
**440 days** (14 Dec 2023 – 1 May 2025): 96 fear, 282 greed and 62 neutral.

- **Dates** are Indian time, as in the `Timestamp IST` column. The index runs on UTC, which puts 25% of fills on another date. In UTC the gap is $950 instead of $1,452, and the conclusion is the same.
- **Sentiment:** `Extreme Fear` counts as Fear and `Extreme Greed` as Greed.
- **PnL** is realised profit before fees, summed per trader per day over closing and spot fills. That gives 1,865 trader-days.
- **Win rate** is the share of fills that made a profit. Spot purchases are left out because they can't book a profit or a loss.
- **Direction** is the share of the money in *newly opened* positions that bet on a rise. Counting buys doesn't work, since closing a short is also a buy.
- **Consistency** is mean PnL ÷ its standard deviation, split at the median. Traders are labelled on the first half of their days and scored on the second.
- **Leverage** isn't analysed. The data has no margin or leverage column, and it can't be worked out from the others.

Traders are numbered in the order they first appear.

---

## Key Findings

| Per trader per day | Fear | Greed | Δ |
|---|---|---|---|
| Mean PnL | $6,575 | $5,123 | +$1,452 |
| Median PnL | $472 | $626 | -$154 |
| PnL standard deviation | $35,037 | $32,402 | +$2,635 |
| Win rate | 84.0% | 84.4% | -0.4 pts |
| Fills | 71.1 | 59.5 | +11.6 |
| New money opened long | 58.8% | 49.5% | +9.3 pts |

### 1. The fear gap comes from one trader
Without Trader 14 the gap goes from +$1,452 to **-$274**. No other single trader changes its sign. Only 11 of the 31
traders who traded in both moods did better on fear days, and the median day favours greed.

### 2. The gap could easily be chance
- **Mann-Whitney U:** p = 0.20. It treats every trader-day as independent, which they aren’t, so even this flatters the result.
- **Wrong dates:** sliding the moods along to the wrong days gives a gap at least this big on 312 of 439 tries.
- **Different traders:** resampling the 32 traders gives a 95% range of about -$3,800 to +$8,100.

These tests can't rule out a real effect either. The data is too noisy to tell.

### 3. "Consistent" traders have no proven edge on fear days
Labelled and scored on the same days, they lead by $17,981, but that gap is built in: they were picked for their
profits. Labelled first and scored later, they trail by $375. Without Trader 14 they lead by $3,323, so one trader
decides this answer too.

### 4. Traders may lean long in fear
On an average fear day 58.8% of new money bets on a rise, against 49.5% on greed days. That holds whichever trader is
left out (+7.2 to +11.8 points), but 84 of 449 wrong calendars show a difference as big. Worth testing on more data.

### 5. The index doesn't track total PnL
Their 30-day correlation wanders between -0.50 and +0.72.

---

## Strategy Rules: not ready to trade

None of the rules this analysis set out to support has enough evidence behind it. Each one is a question for better data.

| Idea | What is missing |
|---|---|
| Cap leverage when the index is low | Real leverage or margin for each position |
| Hedge long exposure on fear days | Whether the lean to longs is real, and whether it costs money. Neither is shown here |
| Trade less on fear days if inconsistent | A consistency label that predicts later results, and a test of whether trading less helps |

A fair test would fix the rule in advance and try it on traders and dates that played no part in choosing it.

---

## Limits

- **32 accounts, mostly profitable** (29 of 32), so they aren't typical traders.
- **Fear came in clumps.** 54 of the 96 fear days fall between February and April 2025, so there are far fewer than 96 separate tests.
- **Same-day association only.** Nothing here predicts the next day.
- **A fill is not a trade.** One order can be filled in several pieces, and each piece counts.

---

## What changed from the first version

| First version | Problem | Now |
|---|---|---|
| "High-leverage traders profit more on fear days", "mid-leverage is the worst" | The proxy divided dollars by a number of coins, so it followed the coin's price (rank correlation 0.92) | Removed. `fig8` shows why |
| "Consistent traders outperform by $17,981/day" | Labelled and scored on the same profits | Labelled first, scored later |
| "Traders don't adjust long bias" | Counted every closing buy as a long | Uses newly opened positions |
| Win rates of 72.1% and 70.0% | Included spot purchases, which can never win | 84.0% and 84.4% |
| 479 overlapping days, dates in UTC | Neither matched the code | 440 days, Indian time |
| Correlation between -0.4 and +0.6 | Understated the range | -0.50 to +0.72 |

---

## Output Charts

| File | Content |
|---|---|
| `fig1_fear_vs_greed_overview.png` | The six measures in the table above |
| `fig2_pnl_distributions.png` | Daily PnL on fear and greed days |
| `fig3_behavior_by_sentiment.png` | Fills per day and direction of new positions |
| `fig4_segmentation.png` | Consistent traders, labelled unfairly and fairly |
| `fig5_timeseries.png` | Index, total PnL and their rolling correlation |
| `fig6_coin_sentiment.png` | Mean PnL per fill for the six most traded coins (`@107` is a spot pair) |
| `fig7_robustness.png` | The gap without each trader, and on every wrong calendar |
| `fig8_leverage_proxy.png` | Why the old leverage proxy was really the coin's price |
