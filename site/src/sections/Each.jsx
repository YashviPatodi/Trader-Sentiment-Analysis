import {useMemo} from 'react';
import {traders} from '../engine/mood.js';
import {squeeze, usd} from '../words.js';
import {Section, Waiting} from './Shared.jsx';

const LIMIT = 3.35;
const at = v => 50 + (squeeze(v) / LIMIT) * 50;
const days = n => `${n} day${n === 1 ? '' : 's'}`;
const close = t => Math.abs(at(t.fear) - at(t.greed)) < 4;
const TICKS = [-10000, 0, 10000, 100000];

export default function Each({data, ...loading}) {
  const list = useMemo(() => (data ? traders(data).filter(t => t.fear !== null && t.greed !== null).sort((a, b) => (b.fear - b.greed) - (a.fear - a.greed)) : null), [data]);
  if (!list) return <Section id="each" title="Now ask them one by one"><Waiting what="The trades" {...loading} /></Section>;
  const better = list.filter(t => t.fear > t.greed).length;
  return (
    <Section id="each" tone="lilac" title="Now ask them one by one" lede={`${list.length} of the 32 traded on both kinds of day. Only ${better} did better when the market was afraid.`}>
      <p className="key"><span><i className="ball f" />average fear day</span><span><i className="ball g" />average greed day</span></p>
      <div className="each-axis" aria-hidden="true"><span /><div>{TICKS.map(t => <em key={t} style={{left: `${at(t)}%`}}>{t ? `${t < 0 ? '−' : ''}$${Math.abs(t) / 1000}k` : '$0'}</em>)}</div></div>
      {[['Better on fear days', list.slice(0, better)], ['Better on greed days', list.slice(better)]].map(([name, group]) => (
        <div key={name} className="each-group">
          <h3>{name} <span>{group.length}</span></h3>
          <ul>{group.map(t => (
            <li key={t.n}>
              <span>Trader {t.n + 1}</span>
              <div className={`each-line ${close(t) ? 'close' : ''}`}><span className="sr">average fear day {usd(t.fear)} over {days(t.fearDays)}, average greed day {usd(t.greed)} over {days(t.greedDays)}</span>
                <i className={`bar ${t.fear > t.greed ? 'f' : 'g'}`} style={{left: `${Math.min(at(t.fear), at(t.greed))}%`, width: `${Math.abs(at(t.fear) - at(t.greed))}%`}} />
                <i className="ball g" style={{left: `${at(t.greed)}%`}} /><i className="ball f" style={{left: `${at(t.fear)}%`}} /></div>
              <small aria-hidden="true">{usd(t.fear)} <b>/</b> {usd(t.greed)}</small>
            </li>))}</ul>
        </div>))}
      <p className="note">Some of these averages rest on a handful of days, so a single trader’s result can be luck too. Distances are squeezed so that small and very large profits fit on one line.</p>
    </Section>
  );
}
