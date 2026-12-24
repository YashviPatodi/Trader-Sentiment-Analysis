import {defineTheme} from '@astryxdesign/core/theme';
import {themePalette} from '@astryxdesign/core/palette';

export const colorModes = ['light'];

/** A poster torn between two moods: violet for fear, orange for greed, tall condensed type. */
export const moodTheme = defineTheme({
  name: 'mood',
  palette: themePalette({
    accent: '#4a22b8', neutral: '#6d6580', danger: '#b3261e', warning: '#9a4a00', success: '#1c6b4a',
    recipe: 'astryx-oklch-v2',
  }),
  typography: {
    scale: {base: 17, ratio: 1.2},
    body: {family: 'Sofia Sans Variable', fallbacks: 'system-ui, sans-serif'},
    heading: {family: 'Sofia Sans Extra Condensed Variable', fallbacks: 'Impact, sans-serif', weight: '800'},
    code: {family: 'ui-monospace', fallbacks: 'monospace'},
  },
  radius: {base: 14, multiplier: 1},
  tokens: {
    '--color-background-body': ['#ffffff', '#ffffff'],
    '--color-background-surface': ['#ffffff', '#ffffff'],
    '--color-text-primary': ['#1f0f45', '#1f0f45'],
    '--color-text-secondary': ['#574b75', '#574b75'],
    '--color-track': ['#cfc4ec', '#cfc4ec'],
    '--color-neutral': ['#4a22b81a', '#4a22b81a'],
  },
});
