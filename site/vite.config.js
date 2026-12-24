import {defineConfig} from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: '/Trader-Sentiment-Analysis/',
  plugins: [react()],
  test: {environment: 'node'},
});
