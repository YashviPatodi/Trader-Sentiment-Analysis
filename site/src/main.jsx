import {createRoot} from 'react-dom/client';
import {Theme} from '@astryxdesign/core/theme';
import {InternationalizationProvider} from '@astryxdesign/core/i18n';
import '@astryxdesign/core/reset.css';
import '@astryxdesign/core/astryx.css';
import '@fontsource-variable/sofia-sans-extra-condensed';
import '@fontsource-variable/sofia-sans';
import {moodTheme} from './theme/mood.js';
import './theme/mood.css';
import './styles.css';
import App from './App.jsx';

createRoot(document.getElementById('root')).render(
  <InternationalizationProvider locale="en-GB">
    <Theme theme={moodTheme} mode="light"><App /></Theme>
  </InternationalizationProvider>,
);
