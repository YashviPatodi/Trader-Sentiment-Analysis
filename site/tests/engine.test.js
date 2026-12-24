import {readFileSync} from 'node:fs';
import {expect, test} from 'vitest';
import {compare, consistency, openedLong, slides, traders} from '../src/engine/mood.js';

const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url)));
const data = read('../public/data/days.json');
const want = read('./fixtures/parity.json');

test('averages and typical days match pandas', () => {
  for (const how of ['mean', 'median']) {
    const got = compare(data, new Set(), how);
    expect(got.fear).toBeCloseTo(want[how].Fear, 1);
    expect(got.greed).toBeCloseTo(want[how].Greed, 1);
  }
  expect(Math.round(compare(data).gap)).toBe(1452); // the README's headline
});

test('leaving out each trader matches pandas, and only one of them flips the result', () => {
  want.without.forEach((gap, n) => expect(compare(data, new Set([n])).gap).toBeCloseTo(gap, 1));
  expect(want.without.filter(g => g < 0)).toHaveLength(1);
});

test('every slide of the calendar matches pandas', () => {
  const got = slides(data);
  expect(got).toHaveLength(want.slid.length);
  got.forEach((g, k) => expect(g).toBeCloseTo(want.slid[k], 1));
});

test('consistency and opening direction match pandas', () => {
  const c = consistency(data);
  expect(c.same).toBeCloseTo(want.steadySame, 0);
  expect(c.later).toBeCloseTo(want.steadyLater, 0);
  expect(openedLong(data).fear).toBeCloseTo(want.opened.Fear, 3);
  expect(openedLong(data).greed).toBeCloseTo(want.opened.Greed, 3);
  for (let n = 0; n < 32; n += 1) { const o = openedLong(data, n); expect(o.fear - o.greed).toBeGreaterThan(0.07); }
});

test('traders are complete and carry no wallet addresses', () => {
  const all = traders(data);
  expect(all).toHaveLength(32);
  expect(all.reduce((s, t) => s + t.days, 0)).toBe(data.rows.length);
  expect(JSON.stringify(data)).not.toMatch(/0x[0-9a-f]{6}/i);
});

test('the fair consistency test also turns on the headline trader', () => {
  const later = consistency({...data, rows: data.rows.filter(r => r[0] !== 13)}).later;
  expect(Math.round(later)).toBe(3323); // worked out separately in pandas
});
