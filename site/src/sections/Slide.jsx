import {useMemo, useState} from 'react';
import {Button} from '@astryxdesign/core/Button';
import {Slider} from '@astryxdesign/core/Slider';
import {slides} from '../engine/mood.js';
import {squeeze, usd} from '../words.js';
import {Section, Waiting} from './Shared.jsx';

const BIN = 1000;

export default function Slide({data, ...loading}) {
  const [by, setBy] = useState(0);
  const view = useMemo(() => {
    if (!data) return null;
    const gaps = slides(data), days = data.days.length;
    const sum = Array(days).fill(0), count = Array(days).fill(0);
    for (const [, d, pnl] of data.rows) { sum[d] += pnl; count[d] += 1; }
    const bars = sum.map((s, d) => squeeze(s / count[d]));
    const wrong = gaps.slice(1);
    const low = Math.floor(Math.min(...gaps) / BIN), high = Math.floor(Math.max(...gaps) / BIN);
    const bins = Array.from({length: high - low + 1}, (_, i) => wrong.filter(g => Math.floor(g / BIN) === low + i).length);
    const years = data.days.flatMap((d, i) => (i && d.slice(0, 4) !== data.days[i - 1].slice(0, 4) ? [[d.slice(0, 4), (i / days) * 100]] : []));
    return {gaps, days, bars, bins, low, years, big: wrong.filter(g => Math.abs(g) >= gaps[0]).length};
  }, [data]);
  if (!view) return <Section id="slide" title="Try the wrong dates"><Waiting what="The trades" {...loading} /></Section>;
  const {gaps, days, bars, bins, low} = view;
  const gap = gaps[by], most = Math.max(...bins), where = g => ((g / BIN - low) / bins.length) * 100;
  return (
    <Section id="slide" title="Try the wrong dates" lede="If fear really pays, the gap should shrink when the moods are matched to the wrong days. Slide the moods along and see. Days pushed off the end come back at the start.">
      <div className="strip" role="img" aria-label={`Average profit on each of ${days} trading days, above the market mood for each day${by ? `, moved by ${by} days` : ''}`}>
        <svg viewBox={`0 -4 ${days} 8`} preserveAspectRatio="none" className="strip-bars">{bars.map((b, d) => <rect key={d} x={d + 0.1} width="0.8" y={Math.min(0, -b)} height={Math.max(0.04, Math.abs(b))} className={b < 0 ? 'loss' : ''} />)}</svg>
        <svg viewBox={`0 0 ${days} 1`} preserveAspectRatio="none" className="strip-mood">{bars.map((_, d) => <rect key={d} x={d} width="1.05" height="1" className={data.mood[(d - by + days) % days]} />)}</svg>
        <div className="strip-years">{view.years.map(([y, x]) => <span key={y} style={{left: `${x}%`}}>{y}</span>)}</div>
      </div>
      <p className="key"><span><i className="block F" />Fear</span><span><i className="block N" />Neutral</span><span><i className="block G" />Greed</span><span><i className="block bar-key" />average profit that day</span><span><i className="block loss-key" />average loss</span></p>
      <div className="slide-grid">
        <div>
          <Slider label="Move the moods by" min={0} max={days - 1} value={by} onChange={setBy} valueDisplay="text" formatValue={v => `${v} day${v === 1 ? '' : 's'}`} />
          <p className="verdict" role="status">{by === 0 ? 'On the true dates, ' : 'On these wrong dates, '}{gap > 0 ? 'fear' : 'greed'} days lead by <b>{usd(Math.abs(gap))}</b>.</p>
          <div className="hunt-tools"><Button label="Random wrong date" onClick={() => setBy(b => { let k = b; while (k === b) k = 1 + Math.floor(Math.random() * (days - 1)); return k; })} /><Button label="True dates" variant="ghost" onClick={() => setBy(0)} /></div>
        </div>
        <div>
          <h3>{view.big} of {days - 1} wrong calendars give a gap of {usd(gaps[0])} or more, one way or the other</h3>
          <div className="gaps" role="img" aria-label={`How many wrong calendars give each gap. The true gap is ${usd(gaps[0])}, and the one you chose is ${usd(gap)}.`}>
            {bins.map((n, i) => <i key={i} style={{height: `${(n / most) * 100}%`}} />)}
            <span className="pin true" style={{left: `${where(gaps[0])}%`}}><em>true dates</em></span>
            {by > 0 && <span className={`pin yours ${where(gap) > 60 ? 'flip' : ''}`} style={{left: `${where(gap)}%`}}><em>your dates</em></span>}
          </div>
          <div className="gaps-axis" aria-hidden="true">{[-10000, -5000, 0, 5000, 10000].filter(g => where(g) >= 0 && where(g) <= 100).map(g => <span key={g} style={{left: `${where(g)}%`}}>{g > 0 ? '+' : ''}{usd(g)}</span>)}</div>
          <p className="note">Gap in average daily profit. Right of $0, fear leads. Left of it, greed does. A gap like the true one is ordinary. That doesn’t prove fear has no effect, only that this data can’t show one.</p>
        </div>
      </div>
    </Section>
  );
}
