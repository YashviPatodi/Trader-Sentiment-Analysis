// The daily table is [trader, day, profit]. A mood is F for fear, G for greed or N for neutral.
const mean = xs => xs.reduce((s, v) => s + v, 0) / xs.length;
export const middle = xs => { const s = [...xs].sort((a, b) => a - b); const h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; };

/** Average or typical daily profit in each mood, leaving out the traders in `off`. */
export function compare({rows, mood}, off = new Set(), how = 'mean') {
  const pick = m => rows.filter(([n, d]) => mood[d] === m && !off.has(n)).map(r => r[2]);
  const of = how === 'mean' ? mean : middle;
  const [fear, greed] = [pick('F'), pick('G')];
  const out = {fear: of(fear), greed: of(greed), fearDays: fear.length, greedDays: greed.length};
  return {...out, gap: out.fear - out.greed};
}

/** Each trader's own averages in the two moods. */
export function traders({rows, mood}) {
  const count = Math.max(...rows.map(r => r[0])) + 1;
  return Array.from({length: count}, (_, n) => {
    const mine = rows.filter(r => r[0] === n);
    const pick = m => mine.filter(r => mood[r[1]] === m).map(r => r[2]);
    const [fear, greed] = [pick('F'), pick('G')];
    return {n, days: mine.length, total: mine.reduce((s, r) => s + r[2], 0), fearDays: fear.length, greedDays: greed.length,
      fear: fear.length ? mean(fear) : null, greed: greed.length ? mean(greed) : null};
  });
}

/** The gap for every way of sliding the mood calendar along the profits. Entry 0 is the true calendar. */
export function slides({rows, mood}) {
  const days = mood.length;
  const sum = Array(days).fill(0), count = Array(days).fill(0);
  for (const [, d, pnl] of rows) { sum[d] += pnl; count[d] += 1; }
  return Array.from({length: days}, (_, k) => {
    const t = {F: [0, 0], G: [0, 0], N: [0, 0]};
    for (let d = 0; d < days; d += 1) { const at = t[mood[(d - k + days) % days]]; at[0] += sum[d]; at[1] += count[d]; }
    return t.F[0] / t.F[1] - t.G[0] / t.G[1];
  });
}

function steady(byTrader) {
  const score = byTrader.map(xs => { const m = mean(xs); return m / Math.sqrt(xs.reduce((s, v) => s + (v - m) ** 2, 0) / (xs.length - 1)); });
  const cut = middle(score.filter(Number.isFinite));
  return score.map(s => s >= cut);
}

/**
 * How much more "consistent" traders make on fear days. `same` labels and scores them on the same
 * days, as the first version of the analysis did. `later` labels them on their first half and scores the second.
 */
export function consistency({rows, mood}) {
  const all = [];
  for (const [n, d, pnl] of rows) (all[n] ??= []).push([d, pnl]);
  const cut = all.map(xs => Math.ceil(xs.length / 2));
  const edge = (label, from) => {
    const on = [], out = [];
    all.forEach((xs, n) => xs.forEach(([d, pnl], i) => { if (i >= from[n] && mood[d] === 'F') (label[n] ? on : out).push(pnl); }));
    return mean(on) - mean(out);
  };
  return {
    same: edge(steady(all.map(xs => xs.map(x => x[1]))), all.map(() => 0)),
    later: edge(steady(all.map((xs, n) => xs.slice(0, cut[n]).map(x => x[1]))), cut),
  };
}

/** Average share of new money that opened long, in each mood, leaving out one trader if asked. */
export function openedLong({opened}, without = -1) {
  const pick = m => mean(opened.filter(r => r[1] === m && r[0] !== without).map(r => r[2]));
  return {fear: pick('F'), greed: pick('G')};
}
