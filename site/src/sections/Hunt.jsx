import {useEffect, useMemo, useState} from 'react';
import {Button} from '@astryxdesign/core/Button';
import {SegmentedControl, SegmentedControlItem} from '@astryxdesign/core/SegmentedControl';
import {compare, traders} from '../engine/mood.js';
import {squeeze, usd} from '../words.js';
import {Waiting} from './Shared.jsx';

const FEWEST = 5;
const [LOW, HIGH] = [-4, 4];
const TICKS = [-100000, -10000, -1000, 0, 1000, 10000, 100000];
const short = v => (v === 0 ? '$0' : `${v < 0 ? '−' : ''}$${Math.abs(v) >= 1000 ? `${Math.abs(v) / 1000}k` : Math.abs(v)}`);
const at = v => ((squeeze(v) - LOW) / (HIGH - LOW)) * 100;

function useNarrow() {
  const query = '(max-width: 700px)';
  const [narrow, set] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const m = window.matchMedia(query);
    const go = () => set(m.matches);
    m.addEventListener('change', go);
    return () => m.removeEventListener('change', go);
  }, []);
  return narrow;
}

function Beads({data, mood, off, marker, label, up}) {
  const narrow = useNarrow();
  const columns = narrow ? 50 : 120, step = narrow ? 4 : 6.5;
  // Only the $0 column is ever cut short: the limit clears every other column in either mood.
  const most = useMemo(() => 3 + Math.max(...['F', 'G'].map(m => {
    const height = Array(columns).fill(0);
    for (const [, d, pnl] of data.rows) if (data.mood[d] === m) height[Math.floor((at(pnl) / 100) * columns)] += 1;
    return height.sort((a, b) => b - a)[1];
  })), [data, columns]);
  const {beads, zero, hidden} = useMemo(() => {
    const height = Array(columns).fill(0), out = [];
      for (const [n, d, pnl] of data.rows) {
        if (data.mood[d] !== mood || off.has(n)) continue;
        const c = Math.floor((at(pnl) / 100) * columns);
        if (height[c] < most) out.push([n, d, c, height[c]]);
        height[c] += 1;
      }
    const top = Math.max(...height);
    return {beads: out, zero: height.indexOf(top), hidden: top - most};
  }, [data, mood, off, columns, most]);
  const h = most * step + 34;
  const line = at(marker) * columns / 10;
  return (
    <svg className="beads" viewBox={`0 0 ${columns * 10} ${h}`} aria-hidden="true">
      {beads.map(([n, d, c, level]) => <circle key={`${n}-${d}`} cx={c * 10 + 5} cy={up ? h - 5 - level * step : 5 + level * step} r="4.3" />)}
      {hidden > 0 && <text x={zero * 10 - 8} y={up ? 34 : h - 24} textAnchor="end">and {hidden} more near $0</text>}
      <line x1={line} x2={line} y1="0" y2={h} />
      <text x={line + 10} y={up ? 18 : h - 8}>{label}</text>
    </svg>
  );
}

export default function Hunt({data, ...loading}) {
  const [off, setOff] = useState(() => new Set());
  const [how, setHow] = useState('mean');
  const all = useMemo(() => (data ? traders(data) : []), [data]);
  const now = useMemo(() => (data ? compare(data, off, how) : null), [data, off, how]);
  const key = useMemo(() => {
    if (!data) return -1;
    return all.map(t => compare(data, new Set([t.n])).gap).reduce((best, g, n, gs) => (g < gs[best] ? n : best), 0);
  }, [data, all]);
  const flip = n => setOff(o => { const next = new Set(o); if (!next.delete(n)) next.add(n); return next; });
  const star = all[key];
  const word = how === 'mean' ? 'averaged' : 'typically made';
  const label = how === 'mean' ? 'average' : 'typical';
  const left = all.length - off.size;
  return (
    <section id="hunt" aria-labelledby="hunt-title">
      <div className="half fear">
        <div className="wrap say">
          <h1 id="hunt-title">Does fear pay?</h1>
          <p>An index scores the crypto market’s mood every day, from fear to greed. These are 32 real traders and their daily profits. Each dot is one trader’s fear or greed day. Away from $0, each label is ten times the last.</p>
        </div>
        {now && <Beads data={data} mood="F" off={off} marker={now.fear} label={label} up />}
        {now && <div className="wrap figure"><span>Fear days {word}</span><strong>{usd(now.fear)}</strong></div>}
      </div>
      {!now ? <div className="wrap"><Waiting what="The trades" {...loading} /></div> : <>
        <div className="axis" aria-hidden="true">{TICKS.map(t => <span key={t} style={{left: `${at(t)}%`}}>{short(t)}</span>)}</div>
        <div className="half greed">
          <Beads data={data} mood="G" off={off} marker={now.greed} label={label} />
          <div className="wrap figure"><span>Greed days {word}</span><strong>{usd(now.greed)}</strong></div>
        </div>

        <div className="wrap hunt">
          <div className="hunt-say">
            <h2 className="title">One of these traders is holding up the answer</h2>
            <div role="status"><p className="verdict">
              {how === 'median' ? <>{off.size ? `With ${left} left, the` : 'The'} typical {now.gap > 0 ? 'fear' : 'greed'} day wins by <b>{usd(Math.abs(now.gap))}</b>.</>
                : off.size === 0 ? <>With all 32, fear days beat greed days by <b>{usd(now.gap)}</b>.</>
                  : now.gap > 0 ? <>With {left} left, fear days still lead by <b>{usd(now.gap)}</b>.</>
                    : <>With {left} left, greed days lead by <b>{usd(-now.gap)}</b>.</>}
            </p>
            {/* Always takes up its space, so finding the trader does not push the buttons down. */}
            <p style={{visibility: off.size === 1 && off.has(key) && how === 'mean' ? 'visible' : 'hidden'}}>Trader {key + 1} averaged {usd(star.fear)} over just {star.fearDays} fear days.</p></div>
          </div>
          <div>
            <p className="hint" id="hunt-hint">{left <= FEWEST ? `${FEWEST} traders is the fewest to compare. Tap one you left out to bring them back.` : 'Tap a trader to leave them out.'}</p>
            <div className="people" role="group" aria-labelledby="hunt-hint">
              {all.map(t => <button key={t.n} type="button" aria-pressed={!off.has(t.n)} aria-label={`Trader ${t.n + 1}`} disabled={!off.has(t.n) && left <= FEWEST} onClick={() => flip(t.n)}>{t.n + 1}</button>)}
            </div>
            <div className="hunt-tools">
              <SegmentedControl label="Compare" value={how} onChange={setHow}>
                <SegmentedControlItem value="mean" label="Average day" /><SegmentedControlItem value="median" label="Typical day" />
              </SegmentedControl>
              <Button label="Show me who" onClick={() => { setHow('mean'); setOff(new Set([key])); }} />
              <Button label="Bring everyone back" variant="ghost" onClick={() => setOff(new Set())} />
            </div>
            <p className="note">A typical day is the middle one: half the days did better and half did worse.</p>
          </div>
        </div>
      </>}
    </section>
  );
}
