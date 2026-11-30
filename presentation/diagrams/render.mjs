#!/usr/bin/env node
// Render the deck's Mermaid diagrams to PNG.
//
//   node presentation/diagrams/render.mjs [name ...]
//
// Reads presentation/diagrams/<name>.mmd (+ shared _classes.mmd) and writes
// presentation/assets/fig/<name>.png at 3x, transparent background.
//
// Uses the headless Chrome + puppeteer that mermaid-cli installs, a pinned Mermaid 11.17.2
// (diagrams/vendor/; mmdc bundles a newer major that lays out differently), and the deck's own fonts, so the diagrams are measured and drawn with
// exactly the fonts the slides use. (mmdc's --cssFile can't do this: it scopes every
// rule to the diagram id, which breaks @font-face.)
//
// Setup (once):
//   npm i -g --prefix ~/.local @mermaid-js/mermaid-cli
//   npx @puppeteer/browsers install chrome-headless-shell@<version mmdc asks for> --path ~/.cache/puppeteer

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DECK = path.resolve(HERE, '..');
const OUT = path.join(DECK, 'assets', 'fig');
const MMDC = process.env.MMDC_HOME || path.join(os.homedir(), '.local/lib/node_modules/@mermaid-js/mermaid-cli');
const puppeteer = createRequire(path.join(MMDC, 'package.json'))('puppeteer');

const CONFIG = {
  startOnLoad: false,
  theme: 'base',
  securityLevel: 'loose',
  fontFamily: 'Newsreader, Georgia, serif',
  themeVariables: {
    fontFamily: 'Newsreader, Georgia, serif',
    fontSize: '26px',
    primaryColor: '#e4e7ee', primaryBorderColor: '#2b3a55', primaryTextColor: '#2a2522',
    lineColor: '#5b524a', textColor: '#2a2522',
    clusterBkg: 'transparent', clusterBorder: '#2b3a55', titleColor: '#2b3a55',
    edgeLabelBackground: '#fbf8f2',
  },
  flowchart: { curve: 'basis', htmlLabels: true, wrappingWidth: 420, padding: 16, nodeSpacing: 24, rankSpacing: 36,
               subGraphTitleMargin: { top: 8, bottom: 14 }, useMaxWidth: false },
};

// page CSS (in <head>, so it is not id-scoped like mmdc's --cssFile)
const CSS = `
  body { margin: 0; background: transparent; font-family: Newsreader, Georgia, serif; }
  .host { display: inline-block; padding: 6px; }
  svg p { margin: 0; line-height: 1.25; }
  svg b { font-weight: 650; }
  .mtab { display: inline-block; background: #8c2f2b; color: #fff !important; border-radius: 12px;
          padding: 2px 14px; font-style: italic; font-weight: 600; }
  .mtab-r { margin-left: 500px; }
  /* expert row in the MoE diagram: one node holding eight tags */
  .ex { display: inline-block; min-width: 54px; padding: 8px 10px; margin: 0 5px; border-radius: 7px;
        background: #ede4d3; border: 1.6px dashed #9a8f82; color: #4f473f; text-align: center; }
  .ex.sel { background: #2b3a55; border: 1.6px solid #2b3a55; color: #fff !important; font-weight: 650; }   /* push the "× L" pill off the incoming arrow */
  .edgeLabel, .labelBkg, .edgeLabel p, .edgeLabel span { background-color: #fbf8f2 !important; opacity: 1 !important; }
  .edgeLabel { color: #6f655c; }
  .edgeLabel p { padding: 1px 6px; white-space: nowrap; }
`;

const names = process.argv.slice(2).length
  ? process.argv.slice(2)
  : fs.readdirSync(HERE).filter(f => f.endsWith('.mmd') && !f.startsWith('_')).map(f => f.slice(0, -4)).sort();
const classes = fs.readFileSync(path.join(HERE, '_classes.mmd'), 'utf8');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'deck-mmd-'));
const page_html = path.join(tmp, 'page.html');
fs.writeFileSync(page_html, `<!DOCTYPE html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="${pathToFileURL(path.join(DECK, 'assets/fonts/fonts.css'))}">
<style>${CSS}</style>
<script src="${pathToFileURL(path.join(HERE, 'vendor/mermaid.min.js'))}"></script>
</head><body><div class="host" id="host"></div></body></html>`);

const browser = await puppeteer.launch({ headless: 'shell' });
let failed = 0;
try {
  const page = await browser.newPage();
  await page.setViewport({ width: 2400, height: 1600, deviceScaleFactor: 3 });
  await page.goto(pathToFileURL(page_html).href, { waitUntil: 'load' });
  await page.evaluate(async (cfg) => {
    await Promise.all(['400', 'italic 400', '700', 'italic 700'].map(v => document.fonts.load(`${v} 18px Newsreader`)));
    window.mermaid.initialize(cfg);
  }, CONFIG);

  fs.mkdirSync(OUT, { recursive: true });
  for (const name of names) {
    const src = fs.readFileSync(path.join(HERE, `${name}.mmd`), 'utf8') + '\n' + classes;
    const err = await page.evaluate(async (id, src) => {
      const host = document.getElementById('host');
      host.innerHTML = '';
      try {
        const { svg } = await window.mermaid.render(id, src, host);
        host.innerHTML = svg;
        return null;
      } catch (e) { return String(e && e.message || e); }
    }, `d_${name}`, src);
    if (err) { console.error(`FAIL ${name}: ${err}`); failed++; continue; }
    const el = await page.$('#host');
    const out = path.join(OUT, `${name}.png`);
    await el.screenshot({ path: out, omitBackground: true });
    console.log('wrote', path.relative(process.cwd(), out));
  }
} finally {
  await browser.close();
  fs.rmSync(tmp, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);
