import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {regimePanels,healthPanels,breadthPanels,momentumPanels,momentumLabel} from '../assets/market-diagnostics.mjs';
const data=JSON.parse(fs.readFileSync(new URL('../data/market_overview.json',import.meta.url)));

test('descriptive state, participation and legacy comparison are visibly separate',()=>{
  const d=data.diagnostics,regime=regimePanels(d,data.regime),health=healthPanels(d,data.health);
  assert.match(regime,/US-Sektoren über SMA50/);assert.match(regime,/Bisheriger Mischscore/);
  assert.match(health,/QQQ-Trend/);assert.match(health,/Veränderung/);assert.match(health,/Bisherige Health-Formel/);
  assert.match(breadthPanels(d),/keine vollständige US-Aktienbreite/);
  assert.equal(momentumLabel({status:'collecting_history'}),'Erfassung läuft');
  assert.doesNotMatch(momentumPanels(d.momentum),/NaN|undefined|100 %/);
});

test('incomplete outcomes never appear as a zero success rate',()=>{
  const html=momentumPanels({status:'incomplete_prices',archive_cohorts:2,horizons:{'5':{cohort_date:'2026-01-01',entry_date:'2026-01-02',exit_date:'2026-01-09',presets:{union:{status:'missing_prices',priced_count:1,selected_count:2,mean_return_pct:null,positive_share_pct:null,excess_spy_pp:null}}}}});
  assert.match(html,/Kursdaten fehlen/);assert.doesNotMatch(html,/0,0 %|NaN|undefined/);
});

test('untrusted state text is escaped and absent exports remain unavailable',()=>{
  const d=structuredClone(data.diagnostics);d.regime.label='<img src=x onerror=alert(1)>';
  assert.doesNotMatch(regimePanels(d,data.regime),/<img/);
  assert.match(healthPanels(null,null),/Nicht verfügbar/);
  assert.match(regimePanels(null,null),/Nicht verfügbar/);
});
