import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {selectGroups,validateMonitor,renderSummary} from '../assets/etf-monitor.mjs';
const data=JSON.parse(fs.readFileSync(new URL('../data/etf_monitor.json',import.meta.url)));
test('original universe has 92 products; comparisons are not duplicate theme rows',()=>{
  validateMonitor(data);
  assert.equal(selectGroups(data).length,45);
  const cyber=selectGroups(data,{query:'BUG'});assert.equal(cyber.length,1);assert.equal(cyber[0].primary,'HACK');
  assert.equal(selectGroups(data,{query:'SOXX'})[0].primary,'SOXX');
});
test('Bitcoin and Ethereum are macro references, never equity themes',()=>{
  assert.equal(selectGroups(data,{query:'Bitcoin'}).length,0);
  const btc=selectGroups(data,{category:'macro',query:'Bitcoin'});assert.equal(btc.length,1);assert.equal(btc[0].primary,'IBIT');assert.equal(btc[0].stock_group,false);
});
test('missing returns sort last while actual zero remains a valid value',()=>{
  const d=structuredClone(data),a=d.groups.find(g=>g.category==='theme'),b=d.groups.filter(g=>g.category==='theme')[1];
  d.products[a.primary].returns_pct['1m']=0;d.products[b.primary].returns_pct['1m']=-1;
  const rows=selectGroups(d);assert.equal(rows[0].primary,a.primary);assert.equal(rows[1].primary,b.primary);
});
test('mixed product dates cannot be displayed as one session',()=>{
  const d=structuredClone(data);d.products.HACK.as_of_date='1900-01-01';assert.throws(()=>validateMonitor(d));
});
test('overview summary uses ETF groups and never fabricates a legacy structural score',()=>{
  const body={innerHTML:''};renderSummary(data,body);assert.match(body.innerHTML,/SOXX/);assert.match(body.innerHTML,/HACK/);assert.match(body.innerHTML,/—/);assert.doesNotMatch(body.innerHTML,/narrative_structural_score/);
});
