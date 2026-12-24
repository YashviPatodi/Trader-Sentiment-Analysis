"""
Primetrade.ai Internship Assignment
Trader Performance vs Market Sentiment (Fear/Greed)
Author: Yashvi Patodi

Run:  python analysis.py              reads the two CSV files beside this script, saves the charts there too
      python analysis.py --out DIR    saves the charts somewhere else
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
FEAR_COLOR, GREED_COLOR, NEUTRAL_COLOR, ACC_COLOR = '#ef4444', '#22c55e', '#f59e0b', '#818cf8'
STYLE = {
    'figure.facecolor': '#0f1117', 'savefig.facecolor': '#0f1117', 'axes.facecolor': '#1a1d27',
    'axes.edgecolor': '#2e3145', 'axes.labelcolor': '#c9d1e0', 'xtick.color': '#8892a4', 'ytick.color': '#8892a4',
    'text.color': '#c9d1e0', 'grid.color': '#2e3145', 'grid.linewidth': 0.6, 'axes.grid': True, 'axes.axisbelow': True,
    'font.family': 'monospace', 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.labelsize': 9,
    'legend.fontsize': 8, 'figure.titlesize': 13, 'figure.titleweight': 'bold',
}

# Every direction that ends or trades a holding. "Buy" is a spot purchase: it is
# part of a trader's activity but can never book a profit or a loss.
CLOSING = ['Close Long', 'Close Short', 'Sell', 'Buy', 'Short > Long', 'Long > Short']
OPENING = ['Open Long', 'Open Short']


# ══ PART 1: DATA PREPARATION ═════════════════════════════════════════════════

def trade_dates(trades, utc=False):
    when = pd.to_datetime(trades['Timestamp IST'], format='%d-%m-%Y %H:%M')
    return (when - pd.Timedelta(hours=5, minutes=30) if utc else when).dt.normalize()


def load(folder=HERE, utc=False):
    """Fills with a date, and the daily index. Dates are Indian time unless utc is set."""
    fg = pd.read_csv(Path(folder) / 'fear_greed_index.csv', parse_dates=['date'])
    fg['sentiment'] = np.select(
        [fg['classification'].str.contains('Fear'), fg['classification'].str.contains('Greed')], ['Fear', 'Greed'], 'Neutral')
    trades = pd.read_csv(Path(folder) / 'historical_data.csv')
    trades['date'] = trade_dates(trades, utc)
    return trades, fg[['date', 'sentiment', 'value']]


def daily_table(trades, fg):
    """One row per trader per day, with traders numbered in the order they first appear."""
    closing = trades[trades['Direction'].isin(CLOSING)]
    keys = ['Account', 'date']
    daily = closing.groupby(keys).agg(daily_pnl=('Closed PnL', 'sum'), fills=('Closed PnL', 'size'), avg_size=('Size USD', 'mean'))
    # A win rate only makes sense over fills that could win or lose.
    can_win = closing[closing['Direction'] != 'Buy']
    daily['win_rate'] = (can_win['Closed PnL'] > 0).groupby([can_win[k] for k in keys]).mean()
    daily = daily.reset_index().merge(fg, on='date')
    first = daily.groupby('Account')['date'].min().reset_index().sort_values(['date', 'Account'])['Account']
    daily['trader'] = daily['Account'].map({a: i + 1 for i, a in enumerate(first)})
    return daily.sort_values(['date', 'trader']).reset_index(drop=True)


def opened_long(trades, fg, daily):
    """Share of the money in newly opened positions that bet on a rise, per trader per day.

    Only opening trades show a choice of direction. Side == BUY does not: closing a short is also a buy.
    """
    opening = trades[trades['Direction'].isin(OPENING)]
    opening = opening.assign(long=opening['Size USD'].where(opening['Direction'] == 'Open Long', 0))
    share = opening.groupby(['Account', 'date'])[['long', 'Size USD']].sum().query('`Size USD` > 0')
    share = (share['long'] / share['Size USD']).rename('opened_long').reset_index().merge(fg, on='date')
    share['trader'] = share['Account'].map(daily.groupby('Account')['trader'].first())
    return share


# ══ PART 2: FEAR vs GREED ════════════════════════════════════════════════════

def summarise(daily, opened):
    table = daily.groupby('sentiment').agg(
        mean_pnl=('daily_pnl', 'mean'), median_pnl=('daily_pnl', 'median'), std_pnl=('daily_pnl', 'std'),
        win_rate=('win_rate', 'mean'), fills_per_day=('fills', 'mean'), trader_days=('daily_pnl', 'size'))
    table['opened_long'] = opened.groupby('sentiment')['opened_long'].mean()
    return table.loc[['Fear', 'Greed']]


def gap(frame, column='daily_pnl', how='mean'):
    """Fear days minus greed days."""
    by = frame.groupby('sentiment')[column].agg(how)
    return by['Fear'] - by['Greed']


# ══ PART 3: DOES THE GAP HOLD UP? ════════════════════════════════════════════

def without_each(daily, column='daily_pnl'):
    """The gap again with each trader left out in turn."""
    return pd.Series({t: gap(daily[daily['trader'] != t], column) for t in sorted(daily['trader'].unique())})


def per_trader(daily):
    """Each trader's own average in the two moods, for those who traded in both."""
    return daily.pivot_table(index='trader', columns='sentiment', values='daily_pnl')[['Fear', 'Greed']].dropna()


def wrong_dates(frame, column='daily_pnl'):
    """The gap for every way of sliding the mood calendar along the active days. Entry 0 is the true one.

    Sliding keeps the moods in their real clumps, which shuffling single days would not.
    """
    days = frame.groupby('date').agg(total=(column, 'sum'), n=(column, 'size'), mood=('sentiment', 'first'))
    total, n, mood = days['total'].to_numpy(), days['n'].to_numpy(), days['mood'].to_numpy()

    def slid(k):
        m = np.roll(mood, k)
        fear, greed = m == 'Fear', m == 'Greed'
        return total[fear].sum() / n[fear].sum() - total[greed].sum() / n[greed].sum()
    return np.array([slid(k) for k in range(len(days))])


def resample_traders(daily, rounds=5000, seed=0):
    """95% range for the gap if a different set of traders had been drawn from the same pool."""
    parts = daily.pivot_table(index='trader', columns='sentiment', values='daily_pnl', aggfunc=['sum', 'size'], fill_value=0)
    draw = np.random.default_rng(seed).integers(0, len(parts), (rounds, len(parts)))
    mean = {m: parts[('sum', m)].to_numpy()[draw].sum(1) / parts[('size', m)].to_numpy()[draw].sum(1) for m in ('Fear', 'Greed')}
    return np.percentile(mean['Fear'] - mean['Greed'], [2.5, 97.5])


def consistency(daily):
    """Extra profit of "consistent" traders on fear days, labelled two ways.

    same : labelled and scored on the same days, which builds in a gap
    later: labelled on the first half of each trader's days, scored on the second half
    """
    turn = daily.groupby('trader').cumcount()
    second = turn >= daily.groupby('trader')['daily_pnl'].transform('size') / 2

    def label(frame):
        by = frame.groupby('trader')['daily_pnl']
        score = by.mean() / by.std()
        return score >= score.median()

    def edge(frame, consistent):
        fear = frame[frame['sentiment'] == 'Fear']
        picked = fear['trader'].map(consistent).astype(bool)
        return fear.loc[picked, 'daily_pnl'].mean() - fear.loc[~picked, 'daily_pnl'].mean()
    return {'same': edge(daily, label(daily)), 'later': edge(daily[second], label(daily[~second]))}


def leverage_proxy(trades, fewest=300):
    """Why Size USD / |Start Position| is not leverage: Start Position is a number of coins.

    Dollars / coins held = price x share of the position traded, so the result follows the coin's price.
    Returns, per coin, the median price, the median ratio and the median proxy (the ratio limited to 1-100).
    """
    closing = trades[trades['Direction'].isin(CLOSING) & (trades['Start Position'] != 0) & (trades['Size USD'] > 0)]
    ratio = closing['Size USD'] / closing['Start Position'].abs()
    coins = closing.assign(ratio=ratio, proxy=ratio.clip(1, 100)).groupby('Coin').agg(
        price=('Execution Price', 'median'), ratio=('ratio', 'median'), proxy=('proxy', 'median'), fills=('proxy', 'size'))
    return coins[(coins['fills'] >= fewest) & ~coins.index.str.startswith('@')].sort_values('price')


def rolling_correlation(daily, window=30):
    days = daily.groupby('date').agg(total_pnl=('daily_pnl', 'sum'), value=('value', 'first'), sentiment=('sentiment', 'first'))
    days['correlation'] = days['value'].rolling(window).corr(days['total_pnl'])
    return days


# ══ PART 4: CHARTS ═══════════════════════════════════════════════════════════

def money(v, _=None):
    return f"{'-' if v < 0 else ''}${abs(v):,.0f}"


def bar_pair(ax, values, title, text):
    bars = ax.bar(['Fear', 'Greed'], values, color=[FEAR_COLOR, GREED_COLOR], alpha=0.85, width=0.5)
    ax.bar_label(bars, [text(v) for v in values], padding=3, color='white', fontsize=9)
    ax.set_title(title)
    ax.margins(y=0.15)


def fig_overview(table):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle('FEAR vs GREED: average trader-day')
    percent = lambda v: f'{v:.1%}'
    for ax, (column, title, text) in zip(axes.flat, [
            ('mean_pnl', 'Mean daily PnL', money), ('median_pnl', 'Median daily PnL', money), ('std_pnl', 'PnL standard deviation', money),
            ('win_rate', 'Win rate (closing fills)', percent), ('fills_per_day', 'Fills per day', '{:.1f}'.format),
            ('opened_long', 'New money opened long', percent)]):
        bar_pair(ax, table[column], title, text)
    return fig


def fig_distributions(daily):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Daily PnL per trader (days beyond ±$5,000 are stacked in the end bars)')
    for ax, mood, color in zip(axes, ('Fear', 'Greed'), (FEAR_COLOR, GREED_COLOR)):
        pnl = daily.loc[daily['sentiment'] == mood, 'daily_pnl']
        ax.hist(pnl.clip(-5000, 5000), bins=60, color=color, alpha=0.7)
        ax.axvline(pnl.median(), color='yellow', ls=':', lw=1.5, label=f'Median {money(pnl.median())}')
        ax.plot([], [], ' ', label=f'Mean {money(pnl.mean())} (off the chart)')
        ax.set(title=f'{mood} days', xlabel='Daily PnL ($)', ylabel='Trader-days')
        ax.legend()
    return fig


def fig_behavior(daily, opened):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Activity and direction by sentiment')
    for mood, color in (('Fear', FEAR_COLOR), ('Greed', GREED_COLOR)):
        for ax, frame, column, bins in ((axes[0], daily, 'fills', np.logspace(0, 4, 40)), (axes[1], opened, 'opened_long', np.linspace(0, 1, 21))):
            x = frame.loc[frame['sentiment'] == mood, column]
            ax.hist(x, bins=bins, weights=np.full(len(x), 100 / len(x)), color=color, alpha=0.45, label=mood)
    axes[0].set(xscale='log', title='Fills per day', xlabel='Fills', ylabel='% of trader-days')
    axes[1].set(title='Share of newly opened money that is long', xlabel='0 = all short, 1 = all long', ylabel='% of trader-days')
    for ax in axes:
        ax.legend()
    return fig


def fig_consistency(daily, star):
    fig, ax = plt.subplots(figsize=(11, 5))
    values = [consistency(daily)['same'], consistency(daily)['later'], consistency(daily[daily['trader'] != star])['later']]
    bars = ax.bar(['Labelled and scored\non the same days', 'Labelled first,\nscored later', f'Labelled first, scored later,\nwithout Trader {star}'],
                  values, color=[NEUTRAL_COLOR, ACC_COLOR, ACC_COLOR], width=0.5)
    ax.bar_label(bars, [money(v) for v in values], padding=3, color='white')
    ax.axhline(0, color='white', lw=0.8)
    ax.margins(y=0.12)
    ax.set(title='Extra daily PnL of "consistent" traders on fear days', ylabel='$ per trader-day')
    return fig


def fig_timeseries(days):
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
    fig.suptitle('Fear/Greed index vs total trader PnL')
    axes[0].bar(days.index, days['value'], width=1, alpha=0.8,
                color=days['sentiment'].map({'Fear': FEAR_COLOR, 'Greed': GREED_COLOR, 'Neutral': NEUTRAL_COLOR}))
    axes[0].set(title='Fear/Greed index', ylabel='Index')
    total = days['total_pnl']
    axes[1].bar(days.index, total.clip(-1e5, 1e5), width=1, color=np.where(total >= 0, GREED_COLOR, FEAR_COLOR))
    axes[1].set(title='Total daily PnL, cut at ±$100,000', ylabel='$')
    axes[2].plot(days.index, days['correlation'], color=ACC_COLOR, lw=1.5)
    axes[2].axhline(0, color='white', ls='--', lw=0.8, alpha=0.4)
    axes[2].set(title='Correlation of index and PnL over 30 active days', ylabel='Correlation')
    return fig


def fig_coins(trades, fg):
    closing = trades[trades['Direction'].isin(CLOSING) & (trades['Direction'] != 'Buy')].merge(fg, on='date')
    top = closing['Coin'].value_counts().index[:6]
    mean = closing[closing['Coin'].isin(top)].pivot_table(index='Coin', columns='sentiment', values='Closed PnL')[['Fear', 'Greed']]
    fig, ax = plt.subplots(figsize=(12, 5))
    mean.plot.bar(ax=ax, color=[FEAR_COLOR, GREED_COLOR], alpha=0.85, rot=0, width=0.7)
    ax.axhline(0, color='white', lw=0.8, alpha=0.5)
    ax.set(title='Mean PnL per closing fill, six most traded coins', xlabel='', ylabel='$ per fill')
    ax.legend(title='')
    return fig


def fig_robustness(left_out, slid):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Does the fear gap hold up?')
    axes[0].bar(left_out.index, left_out, color=np.where(left_out < 0, FEAR_COLOR, ACC_COLOR))
    axes[0].axhline(slid[0], color='white', ls='--', lw=1, label=f'Everyone: {money(slid[0])}')
    axes[0].axhline(0, color='white', lw=0.8)
    axes[0].set(title='Gap with one trader left out', xlabel='Trader left out', ylabel='Fear minus greed ($ per trader-day)')
    axes[1].hist(slid[1:], bins=30, color=ACC_COLOR, alpha=0.8)
    axes[1].axvline(slid[0], color='white', ls='--', lw=1.5, label=f'True dates: {money(slid[0])}')
    axes[1].set(title='Gap on every wrong calendar', xlabel='Fear minus greed ($ per trader-day)', ylabel='Calendars')
    for ax in axes:
        ax.legend()
    return fig


def fig_leverage(coins):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.axhspan(1, 100, color=ACC_COLOR, alpha=0.12, label='What the proxy kept: 1 to 100')
    ax.scatter(coins['price'], coins['ratio'], color=NEUTRAL_COLOR, s=50)
    ax.legend(loc='lower right')
    for coin in ('kPEPE', 'DOGE', 'HYPE', 'SOL', 'ETH', 'BTC'):
        ax.annotate(coin, coins.loc[coin, ['price', 'ratio']], xytext=(0, 9), textcoords='offset points', ha='center', fontsize=9)
    ax.set(xscale='log', yscale='log', title='The old "leverage" proxy follows the price of the coin',
           xlabel='Median price ($)', ylabel='Median of dollars traded / coins held')
    ax.margins(y=0.12)
    return fig


# ══ RUN ══════════════════════════════════════════════════════════════════════

def analyse(folder=HERE):
    trades, fg = load(folder)
    daily = daily_table(trades, fg)
    opened = opened_long(trades, fg, daily)
    left_out = without_each(daily)
    return {
        'trades': trades, 'fg': fg, 'daily': daily, 'opened': opened, 'table': summarise(daily, opened),
        'left_out': left_out, 'star': int(left_out.idxmin()), 'slid': wrong_dates(daily), 'opened_slid': wrong_dates(opened, 'opened_long'),
        'each': per_trader(daily), 'range': resample_traders(daily), 'coins': leverage_proxy(trades), 'days': rolling_correlation(daily),
    }


def as_big(slid):
    """How many wrong calendars give a gap at least as big as the true one, in either direction."""
    return int((np.abs(slid[1:]) >= abs(slid[0])).sum()), len(slid) - 1


def report(r):
    daily, star = r['daily'], r['star']
    fear, greed = (daily.loc[daily['sentiment'] == m, 'daily_pnl'] for m in ('Fear', 'Greed'))
    p = stats.mannwhitneyu(fear, greed, alternative='two-sided').pvalue
    moods = daily.groupby('date')['sentiment'].first().value_counts()
    better = int((r['each']['Fear'] > r['each']['Greed']).sum())
    steady, steady_without = consistency(daily), consistency(daily[daily['trader'] != star])
    moved = (r['trades']['date'] != trade_dates(r['trades'], utc=True)).mean()
    correlation = r['days']['correlation']
    held = without_each(r['opened'], 'opened_long')
    print(f"""DATA
  {len(r['trades']):,} fills, {daily['trader'].nunique()} accounts, {len(daily):,} trader-days
  {daily['date'].nunique()} days with trades and an index reading: {moods['Fear']} fear, {moods['Greed']} greed, {moods['Neutral']} neutral
  {daily['date'].min():%Y-%m-%d} to {daily['date'].max():%Y-%m-%d}, Indian time ({moved:.0%} of fills fall on another date in UTC)

FEAR vs GREED
{r['table'].T.to_string(float_format=lambda v: f'{v:,.3f}')}
  Mann-Whitney U: p = {p:.2f}

DOES THE GAP HOLD UP?
  Fear minus greed, everyone        {money(gap(daily))}
  Without Trader {star}                 {money(r['left_out'][star])}  (the only one whose removal flips it: {(r['left_out'] < 0).sum() == 1})
  95% range, resampling traders     {money(r['range'][0])} to {money(r['range'][1])}
  Traders better on fear days       {better} of {len(r['each'])}
  Wrong calendars with as big a gap {as_big(r['slid'])[0]} of {as_big(r['slid'])[1]}

CONSISTENT TRADERS, EXTRA PnL ON FEAR DAYS
  Labelled and scored on same days  {money(steady['same'])}
  Labelled first, scored later      {money(steady['later'])}  (without Trader {star}: {money(steady_without['later'])})

DIRECTION OF NEW POSITIONS
  Fear minus greed                  {100 * r['opened_slid'][0]:+.1f} points  (leaving out one trader: {100 * held.min():+.1f} to {100 * held.max():+.1f})
  Wrong calendars with as big a gap {as_big(r['opened_slid'])[0]} of {as_big(r['opened_slid'])[1]}

OLD LEVERAGE PROXY
  Coins sitting at its minimum of 1 {(r['coins']['proxy'] == 1).sum()} of {len(r['coins'])}
  Rank correlation with coin price  {r['coins']['price'].corr(r['coins']['ratio'], method='spearman'):.2f}  (before limiting it to 1-100)

INDEX AND TOTAL PnL, 30-DAY CORRELATION
  {correlation.min():+.2f} to {correlation.max():+.2f}""")


def charts(r):
    return {
        'fig1_fear_vs_greed_overview': fig_overview(r['table']),
        'fig2_pnl_distributions': fig_distributions(r['daily']),
        'fig3_behavior_by_sentiment': fig_behavior(r['daily'], r['opened']),
        'fig4_segmentation': fig_consistency(r['daily'], r['star']),
        'fig5_timeseries': fig_timeseries(r['days']),
        'fig6_coin_sentiment': fig_coins(r['trades'], r['fg']),
        'fig7_robustness': fig_robustness(r['left_out'], r['slid']),
        'fig8_leverage_proxy': fig_leverage(r['coins']),
    }


def main():
    parser = argparse.ArgumentParser(description='Trader performance vs market sentiment')
    parser.add_argument('--out', type=Path, default=HERE, help='folder for the charts')
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    matplotlib.use('Agg')
    results = analyse()
    report(results)
    with plt.rc_context(STYLE):
        for name, fig in charts(results).items():
            fig.tight_layout()
            fig.savefig(out / f'{name}.png', dpi=130)
            plt.close(fig)
    print(f'\nCharts saved to {out}')


if __name__ == '__main__':
    main()
