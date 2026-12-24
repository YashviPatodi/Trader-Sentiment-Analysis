import {Link} from '@astryxdesign/core/Link';
import {REPO} from '../App.jsx';
import {Section} from './Shared.jsx';

export default function Limits() {
  return (
    <Section id="limits" title="Before you quote this">
      <dl className="limits">
        <div><dt>32 traders is a small group</dt><dd>Strictly, they are 32 accounts, and one person can hold several. They came ready-made with the data and most of them made money, so they aren’t typical. Another 32 could look different.</dd></div>
        <div><dt>Fear came in clumps</dt><dd>Only 96 of the 440 days were fear days, and more than half of those fell between February and April 2025. That is closer to a few long moods than 96 separate tests.</dd></div>
        <div><dt>Profit means closed trades</dt><dd>A position still open at the end of a day isn’t counted, and trading fees aren’t taken off.</dd></div>
        <div><dt>Days are in Indian time</dt><dd>The index follows a different clock. Lining them up in UTC moves about a quarter of the trades to another day and narrows the gap to about $950.</dd></div>
        <div><dt>Where it comes from</dt><dd>The daily Fear and Greed index and 211,224 trades on the Hyperliquid exchange, almost all from December 2023 to May 2025. Profits come from the 121,436 that closed a position or traded coins outright. Traders are numbered to keep the page readable. The original file lists their wallet addresses.</dd></div>
        <div><dt>This is not advice</dt><dd>It is a check on an analysis, not a reason to trade on fear or greed.</dd></div>
      </dl>
    </Section>
  );
}

export const Footer = () => (
  <footer className="footer"><div className="wrap">
    Built by <Link href="https://github.com/YashviPatodi" isExternalLink hasUnderline>Yashvi Patodi</Link>. The analysis and data are <Link href={REPO} isExternalLink hasUnderline>on GitHub</Link>.
  </div></footer>
);
