import {useCallback, useEffect, useRef, useState} from 'react';
import {AppShell} from '@astryxdesign/core/AppShell';
import {Button} from '@astryxdesign/core/Button';
import {TopNav, TopNavHeading, TopNavItem} from '@astryxdesign/core/TopNav';
import Hunt from './sections/Hunt.jsx';
import Each from './sections/Each.jsx';
import Slide from './sections/Slide.jsx';
import Broken from './sections/Broken.jsx';
import Limits, {Footer} from './sections/Limits.jsx';

export const REPO = 'https://github.com/YashviPatodi/Trader-Sentiment-Analysis';
const base = import.meta.env.BASE_URL;

export default function App() {
  const [data, setData] = useState(null);
  const [failed, setFailed] = useState(false);
  const [menu, setMenu] = useState(false);
  const moved = useRef(false);

  const load = useCallback(() => {
    setFailed(false);
    fetch(`${base}data/days.json`).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(setData).catch(() => setFailed(true));
  }, []);
  useEffect(load, [load]);
  // Fetch the phone menu's code now. Left alone, it is only fetched on the first tap, which feels broken on a slow connection.
  useEffect(() => { import('@astryxdesign/core/MobileNav').then(m => m.MobileNav, () => {}); }, []);
  useEffect(() => {
    const close = () => setMenu(false);
    const mark = () => { moved.current = true; };
    const kinds = ['wheel', 'touchmove', 'keydown', 'pointerdown'];
    // Choosing a link is a fresh request to go there, whatever happened before it.
    const follow = () => { moved.current = false; };
    const keep = () => sessionStorage.setItem('scroll', window.scrollY);
    window.addEventListener('popstate', close);
    window.addEventListener('hashchange', follow);
    window.addEventListener('pagehide', keep);
    kinds.forEach(k => window.addEventListener(k, mark, {passive: true}));
    return () => { window.removeEventListener('popstate', close); window.removeEventListener('hashchange', follow); window.removeEventListener('pagehide', keep); kinds.forEach(k => window.removeEventListener(k, mark)); };
  }, []);
  // Sections only have their height once the data is in, so places are found again then:
  // the section being retried, the spot before a reload, or the #section in the address.
  useEffect(() => {
    if (!data) return;
    const retried = document.activeElement?.closest('section[tabindex]');
    const spot = performance.getEntriesByType('navigation')[0]?.type === 'reload' ? Number(sessionStorage.getItem('scroll')) : 0;
    if (retried) retried.scrollIntoView();
    else if (moved.current) return;
    else if (spot) window.scrollTo({top: spot, behavior: 'instant'});
    else if (window.location.hash.length > 1) document.getElementById(window.location.hash.slice(1))?.scrollIntoView();
  }, [data]);

  const nav = (
    <TopNav label="Sections" heading={<TopNavHeading heading="Trader Sentiment" headingHref={base} />}
      endContent={<Button label="GitHub" size="sm" href={REPO} target="_blank" rel="noopener noreferrer" />}>
      <TopNavItem label="Find the trader" href="#hunt" />
      <TopNavItem label="One by one" href="#each" />
      <TopNavItem label="Wrong dates" href="#slide" />
      <TopNavItem label="Corrections" href="#broken" />
      <TopNavItem label="Limits" href="#limits" />
    </TopNav>
  );
  const state = {data, failed, onRetry: load};
  return (
    <>
      <AppShell topNav={nav} contentPadding={0} mobileNav={{breakpoint: 'lg', isOpen: menu, onOpenChange: setMenu}} height="auto" variant="section">
        <Hunt {...state} />
        <Each {...state} />
        <Slide {...state} />
        <Broken {...state} />
        <Limits />
      </AppShell>
      <Footer />
    </>
  );
}
