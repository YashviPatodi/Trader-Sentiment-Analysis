export const usd = v => `${Math.round(v) < 0 ? '−' : ''}$${Math.abs(Math.round(v)).toLocaleString('en-GB')}`;
export const pct = v => `${Math.round(v * 100)}%`;
export const day = text => new Date(`${text}T00:00Z`).toLocaleDateString('en-GB', {timeZone: 'UTC', day: 'numeric', month: 'long', year: 'numeric'});
/** Dollars squeezed so that hundreds and hundreds of thousands fit on one line, on both sides of zero. */
export const squeeze = v => Math.sign(v) * Math.log10(1 + Math.abs(v) / 100);
export const MOOD = {F: 'Fear', G: 'Greed', N: 'Neutral'};
