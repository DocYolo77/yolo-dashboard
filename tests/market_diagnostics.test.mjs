import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {momentumRegimePanels,breadthPanels} from '../assets/market-diagnostics.mjs';
const data=JSON.parse(fs.readFileSync(new URL('../data/market_overview.json',import.meta.url)));

test('Momentum Regime shows market and QQQ measurements without trend labels or outcome tracking',()=>{
  const html=momentumRegimePanels(data.diagnostics);
  for(const label of ['QQQ · 1W','SPY · 1W','RSP vs. SPY · 1M','Nasdaq 100 · über SMA50','Nasdaq 100 · über SMA200','US-Sektoren · über SMA50'])assert.ok(html.includes(label),label);
  assert.doesNotMatch(html,/Momentum-Umfeld|Fortsetzung|Abwärtstrend|Aufwärtstrend|QQQ-Trend|QQQ zu SMA200|Vergleichsstand|Mischscore|Prognose|Export/);
  assert.doesNotMatch(html,/NaN|undefined/);
  assert.match(breadthPanels(data.diagnostics),/Nasdaq 100/);
});

test('zero, negative and missing measurements remain distinguishable',()=>{
  const d=structuredClone(data.diagnostics);
  d.qqq.return_5_pct=0;d.spy.return_5_pct=-2;d.rsp_vs_spy_1m_pp=null;
  const html=momentumRegimePanels(d);
  assert.match(html,/0,0 %/);assert.match(html,/-2,0 %/);assert.match(html,/class="metric-value negative"/);assert.match(html,/—/);
  assert.doesNotMatch(html,/NaN|undefined/);
  assert.match(momentumRegimePanels(null),/Nicht verfügbar/);
});
