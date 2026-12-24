"""The analysis against small made-up cases, the README, and the website's separate calculation."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analysis as a  # noqa: E402


@pytest.fixture(scope='module')
def r():
    return a.analyse()


def fills(rows):
    columns = ['Account', 'date', 'Direction', 'Side', 'Size USD', 'Closed PnL', 'Start Position', 'Coin', 'Execution Price']
    frame = pd.DataFrame(rows, columns=columns)
    frame['date'] = pd.to_datetime(frame['date'])
    return frame


MOODS = pd.DataFrame({'date': pd.to_datetime(['2024-01-01', '2024-01-02']), 'sentiment': ['Fear', 'Greed'], 'value': [20, 80]})


def test_closing_a_short_is_not_a_long():
    trades = fills([['x', '2024-01-01', 'Open Short', 'SELL', 300, 0, 0, 'C', 1], ['x', '2024-01-01', 'Open Long', 'BUY', 100, 0, 0, 'C', 1],
                    ['x', '2024-01-01', 'Close Short', 'BUY', 900, 5, -9, 'C', 1]])
    opened = a.opened_long(trades, MOODS, a.daily_table(trades, MOODS))
    assert opened['opened_long'].tolist() == [0.25]


def test_win_rate_ignores_spot_purchases():
    trades = fills([['x', '2024-01-01', 'Buy', 'BUY', 1, 0, 0, 'C', 1], ['x', '2024-01-01', 'Sell', 'SELL', 1, 4, 1, 'C', 1],
                    ['x', '2024-01-01', 'Sell', 'SELL', 1, -1, 1, 'C', 1]])
    daily = a.daily_table(trades, MOODS)
    assert daily['win_rate'].tolist() == [0.5] and daily['fills'].tolist() == [3] and daily['daily_pnl'].tolist() == [3]


def test_utc_moves_early_indian_hours_back_a_day():
    trades = pd.DataFrame({'Timestamp IST': ['02-01-2024 05:29', '02-01-2024 05:30']})
    assert a.trade_dates(trades).dt.day.tolist() == [2, 2]
    assert a.trade_dates(trades, utc=True).dt.day.tolist() == [1, 2]


def test_consistency_does_not_reward_pure_luck():
    """With profits drawn at random, labelling on the same days invents an edge. Labelling first does not."""
    rng = np.random.default_rng(1)
    same, later = [], []
    for _ in range(60):
        frame = pd.DataFrame({'trader': np.repeat(range(20), 20), 'daily_pnl': rng.normal(0, 100, 400), 'sentiment': 'Fear'})
        edge = a.consistency(frame)
        same.append(edge['same'])
        later.append(edge['later'])
    assert np.mean(same) > 20
    assert abs(np.mean(later)) < 5


def test_matches_the_website(r):
    want = json.loads((ROOT / 'site/tests/fixtures/parity.json').read_text(encoding='utf-8'))
    np.testing.assert_allclose(r['left_out'], want['without'], atol=0.01)
    np.testing.assert_allclose(r['slid'], want['slid'], atol=0.01)
    steady = a.consistency(r['daily'])
    assert steady['same'] == pytest.approx(want['steadySame'], abs=0.01)
    assert steady['later'] == pytest.approx(want['steadyLater'], abs=0.01)
    assert r['table']['opened_long']['Fear'] == pytest.approx(want['opened']['Fear'])


def test_readme_numbers(r):
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    daily, t = r['daily'], r['table']
    rest = daily[daily['trader'] != r['star']]
    held = 100 * a.without_each(r['opened'], 'opened_long')
    correlation = r['days']['correlation']
    fear_days = daily.loc[daily['sentiment'] == 'Fear', 'date'].drop_duplicates()
    signed = lambda v: a.money(v) if v < 0 else f'+{a.money(v)}'
    claims = [
        f"| Mean PnL | {a.money(t.mean_pnl.Fear)} | {a.money(t.mean_pnl.Greed)} | {signed(a.gap(daily))} |",
        f"| Median PnL | {a.money(t.median_pnl.Fear)} | {a.money(t.median_pnl.Greed)} | {signed(a.gap(daily, how='median'))} |",
        f"| PnL standard deviation | {a.money(t.std_pnl.Fear)} | {a.money(t.std_pnl.Greed)} | {signed(t.std_pnl.Fear - t.std_pnl.Greed)} |",
        f"| Win rate | {t.win_rate.Fear:.1%} | {t.win_rate.Greed:.1%} | {100 * (t.win_rate.Fear - t.win_rate.Greed):+.1f} pts |",
        f"| Fills | {t.fills_per_day.Fear:.1f} | {t.fills_per_day.Greed:.1f} | {t.fills_per_day.Fear - t.fills_per_day.Greed:+.1f} |",
        f"| New money opened long | {t.opened_long.Fear:.1%} | {t.opened_long.Greed:.1%} | {100 * r['opened_slid'][0]:+.1f} pts |",
        f"**{daily['date'].nunique()} days**", f"{len(daily):,} trader-days", f"**{a.money(r['left_out'][r['star']])}**",
        "{} of {} tries".format(*a.as_big(r['slid'])), "{} of {} wrong calendars".format(*a.as_big(r['opened_slid'])),
        f"lead by {a.money(a.consistency(daily)['same'])}", f"trail by {a.money(-a.consistency(daily)['later'])}",
        f"lead by {a.money(a.consistency(rest)['later'])}", f"({held.min():+.1f} to {held.max():+.1f} points)",
        f"between {correlation.min():.2f} and {correlation.max():+.2f}",
        f"Only {(r['each'].Fear > r['each'].Greed).sum()} of the {len(r['each'])}",
        f"{(daily.groupby('trader')['daily_pnl'].sum() > 0).sum()} of 32",
        f"{fear_days.between('2025-02-01', '2025-04-30').sum()} of the {len(fear_days)} fear days",
        f"rank correlation {r['coins']['price'].corr(r['coins']['ratio'], method='spearman'):.2f}",
    ]
    flat = re.sub(r'\s+', ' ', readme)
    missing = [c for c in claims if c not in flat]
    assert not missing, missing
    assert (r['left_out'] < 0).sum() == 1
    in_utc = a.daily_table(*a.load(utc=True))
    assert f"In UTC the gap is {a.money(a.gap(in_utc))}" in flat
