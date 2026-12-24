import {useMemo} from 'react';
import {consistency, openedLong} from '../engine/mood.js';
import {pct, usd} from '../words.js';
import {Section, Waiting} from './Shared.jsx';

const STAR = 13; // Trader 14, the one the headline rests on

const Pair = ({rows, max}) => (
  <dl className="pair">{rows.map(([name, v, text, tone]) => (
    <div key={name}><dt>{name}</dt><dd><i className={tone} style={{width: `calc((100% - 5.5em) * ${Math.abs(v) / max})`}} aria-hidden="true" /><b>{text}</b></dd></div>))}</dl>
);

export default function Broken({data, ...loading}) {
  const facts = useMemo(() => {
    if (!data) return null;
    const stuck = data.coins.filter(c => c[2] === 1).length;
    return {steady: consistency(data), without: consistency({...data, rows: data.rows.filter(r => r[0] !== STAR)}).later, opened: openedLong(data), stuck};
  }, [data]);
  if (!facts) return <Section id="broken" tone="orange" title="Three findings that needed another look"><Waiting what="The trades" {...loading} /></Section>;
  const {steady, opened, without} = facts;
  const price = c => `$${c[1] >= 1 ? Math.round(c[1]).toLocaleString('en-GB') : c[1].toPrecision(1)}`;
  const show = ['kPEPE', 'DOGE', 'HYPE', 'SOL', 'ETH', 'BTC'].map(c => data.coins.find(x => x[0] === c)).filter(Boolean);
  return (
    <Section id="broken" tone="orange" title="Three findings that needed another look" lede="The first version of this analysis reported more than the fear gap. Checked again, three of its findings came from how something was measured.">
      <article className="fix">
        <div><h3>“High-leverage traders profit more on fear days”</h3>
          <p>The data has no leverage column, so the analysis divided each trade’s dollars by the number of coins already held. Dollars over coins mostly tracks the <b>price of the coin</b>. For {facts.stuck} of the {data.coins.length} coins with enough trades to check, the median score sits at its minimum of 1. Bitcoin sits at the maximum of 100.</p>
          <p>So “high leverage” really meant “trades expensive coins”.</p></div>
        <div className="scroll" tabIndex={0} role="region" aria-label="Coin price against the leverage score">
          <table><thead><tr><th scope="col">Coin</th><th scope="col">Usual price</th><th scope="col">“Leverage”</th></tr></thead>
            <tbody>{show.map(c => <tr key={c[0]}><th scope="row">{c[0]}</th><td>{price(c)}</td><td><i style={{'--v': c[2]}} aria-hidden="true" /><b>{Math.round(c[2])}×</b></td></tr>)}</tbody></table>
        </div>
      </article>
      <article className="fix">
        <div><h3>“Consistent traders outperform by {usd(steady.same)} a day on fear days”</h3>
          <p>Consistent traders were picked by their profits, and then their profits were compared. That builds in a gap.</p>
          <p>A fair test picks them on the first half of each trader’s days and scores the second half. The advantage disappears. Leave out Trader {STAR + 1} and {usd(without)} of it comes back, so this data can’t settle it.</p></div>
        <Pair max={steady.same} rows={[['Picked and scored on the same days', steady.same, `+${usd(steady.same)}`, 'dark'], ['Picked first, scored later', steady.later, usd(steady.later), 'dark']]} />
      </article>
      <article className="fix">
        <div><h3>“Traders don’t adjust long bias”</h3>
          <p>A long is a bet on prices rising. The analysis looked only at closing trades and counted every buy as a long. About two thirds of those buys were really closing a bet on falling prices.</p>
          <p>Counting only newly opened positions, a larger share of a trader’s new money backs rising prices on fear days. That stays true whichever trader you leave out, but the wrong-dates test says it could still be chance. So we can’t yet tell whether they adjust.</p></div>
        <Pair max={1} rows={[['Backing a rise, fear days', opened.fear, pct(opened.fear), 'violet'], ['Backing a rise, greed days', opened.greed, pct(opened.greed), 'dark']]} />
      </article>
      <p className="fix-sum">What survives? In this data, the market’s mood says nothing reliable about who makes money. The trading rules built on it, such as capping leverage on fear days, need better evidence first.</p>
    </Section>
  );
}
