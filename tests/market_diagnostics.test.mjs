import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {momentumRegimePanels,breadthPanels,regimeScore} from '../assets/market-diagnostics.mjs';
const data=JSON.parse(fs.readFileSync(new URL('../data/market_overview.json',import.meta.url)));

test('Momentum Regime shows market and QQQ measurements without trend labels or outcome tracking',()=>{
  const html=momentumRegimePanels(data.diagnostics);
  for(const label of ['QQQ · 1W','SPY · 1W','RSP gegenüber SPY · 1M','Nasdaq 100 · über SMA50','Nasdaq 100 · über SMA200','Alle ETFs · über SMA50'])assert.ok(html.includes(label),label);
  assert.doesNotMatch(html,/Momentum-Umfeld|Fortsetzung|Abwärtstrend|Aufwärtstrend|QQQ-Trend|QQQ zu SMA200|Vergleichsstand|Mischscore|Prognose|Export/);
  assert.doesNotMatch(html,/NaN|undefined/);
  assert.match(breadthPanels(data.diagnostics),/Nasdaq 100/);
});

test('zero, negative and missing measurements remain distinguishable',()=>{
  const d=structuredClone(data.diagnostics);
  d.qqq.return_5_pct=0;d.spy.return_5_pct=-2;d.rsp_vs_spy_1m_pp=null;
  const html=momentumRegimePanels(d);
  assert.match(html,/0,0 %/);assert.match(html,/-2,0 %/);assert.match(html,/class="metric-value negative"/);assert.doesNotMatch(html,/RSP gegenüber SPY|—/);
  assert.doesNotMatch(html,/NaN|undefined/);
  assert.equal(momentumRegimePanels(null),'');
});

test('restored score uses the current ETF result and its three actual components',()=>{
  const r=data.regime,html=regimeScore(r);
  assert.equal(r.legacy_stock_selection_used,false);
  assert.match(html,/Punktestand/);assert.doesNotMatch(html,/>DEFENSIVE<|>RISK OFF<|>SELECTIVE</);
  assert.ok(html.includes(r.score.toLocaleString('de-DE',{minimumFractionDigits:1,maximumFractionDigits:1})));
  for(const [key,label] of [['breadth','Marktbreite'],['momentum','Marktdynamik'],['narrative_environment','Themenstärke']]){
    assert.ok(html.includes(`aria-label="${label}"`));
    assert.ok(html.includes(`aria-valuenow="${r.components[key].score}"`));
  }
  assert.match(html,/VIX/);assert.ok(html.includes(r.vix.price.toLocaleString('de-DE',{minimumFractionDigits:2,maximumFractionDigits:2})));
  assert.match(html,/Empfohlenes Vorgehen/);assert.match(html,/Taktisches Vorgehen/);
  assert.equal((html.match(/aria-current="true"/g)||[]).length,1);
  assert.doesNotMatch(html,/Eligible Universe|Vergleichsstand|Momentum-Umfeld|vs\. Vortag|Abwärtstrend|NaN|undefined/);
});

test('missing or invalid scores do not become zero, a regime state or a full bar',()=>{
  assert.doesNotMatch(regimeScore(null),/aria-valuenow|is-risk-off|Empfohlenes Vorgehen|NaN|undefined/);
  for(const value of [null,NaN,Infinity,-1,101,'80']){
    const r=structuredClone(data.regime);r.components.breadth.score=value;r.score=value;
    const html=regimeScore(r);
    assert.doesNotMatch(html,/regime-score-badge is-|aria-valuenow="(?:null|NaN|Infinity|-1|101)"/);
  }
  const r=structuredClone(data.regime);r.score=0;r.state='RISK OFF';
  for(const component of Object.values(r.components))component.score=0;
  assert.match(regimeScore(r),/>0,0</);assert.match(regimeScore(r),/is-risk-off/);assert.match(regimeScore(r),/width:0%/);
});

test('regime shows the complete theme basket and real coverage of each horizon',()=>{
  const html=regimeScore(data.regime);
  assert.match(html,/52 ETFs · 8 Markt-ETFs/);
  assert.match(html,/1M 52\/52 · 3M 52\/52 · 6M 51\/52/);
});

test('score delta is shown only with a valid previous score and source labels are escaped',()=>{
  const r=structuredClone(data.regime);r.prev_score=40;r.score_delta=5.5;r.vix.zone='<img src=x>';
  r.state='DEFENSIVE';
  assert.match(regimeScore(r),/is-defensive">Defensiv<.*Zum Vortag <strong class="positive">\+5,5 Pkt\./);
  assert.doesNotMatch(regimeScore(r),/<img/);assert.match(regimeScore(r),/&lt;img/);
  r.prev_score=null;assert.doesNotMatch(regimeScore(r),/Zum Vortag/);
  r.comparisons={'5':{date:'2026-12-09',score:52.5,delta:-7}};
  assert.match(regimeScore(r),/09\.12\.2026 · 52,5 Punkte">Zur Vorwoche \(5 Handelstage\) <strong class="negative">-7,0 Pkt\./);
});
