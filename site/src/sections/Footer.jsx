import {Link} from '@astryxdesign/core/Link';
import {REPO} from '../App.jsx';

export const Footer = () => (
  <footer className="footer"><div className="wrap">
    Built by <Link href="https://github.com/YashviPatodi" isExternalLink hasUnderline>Yashvi Patodi</Link>. The analysis and data are <Link href={REPO} isExternalLink hasUnderline>on GitHub</Link>. Trades are from Hyperliquid. Not investment advice.
  </div></footer>
);
