import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {selectGroups,validateMonitor,renderSummary,renderMembers,momentumCell,monitorCategories} from '../assets/etf-monitor.mjs';
const data=JSON.parse(fs.readFileSync(new URL('../data/etf_monitor.json',import.meta.url)));

test('category navigation starts with all groups and uses the requested order',()=>{
  assert.deepEqual(monitorCategories.map(c=>c.name),['Alles','US Märkte','Sektoren','Narrative und Themen','Global','Weitere Märkte']);
  const all=selectGroups(data,{category:'all'});
  assert.equal(all.length,91);
  assert.equal(new Set(all.map(g=>g.primary)).size,91);
  assert.deepEqual(monitorCategories.slice(1).map(c=>selectGroups(data,{category:c.id}).length),[8,11,52,10,10]);
});
test('expanded universe has 100 products; comparisons are not duplicate theme rows',()=>{
  validateMonitor(data);
  assert.equal(selectGroups(data).length,52);
  const cyber=selectGroups(data,{query:'BUG'});assert.equal(cyber.length,1);assert.equal(cyber[0].primary,'HACK');
  assert.equal(selectGroups(data,{query:'SOXX'})[0].primary,'SOXX');
});
test('Bitcoin and Ethereum are macro references, never equity themes',()=>{
  assert.equal(selectGroups(data,{query:'Bitcoin'}).length,0);
  const btc=selectGroups(data,{category:'macro',query:'Bitcoin'});assert.equal(btc.length,1);assert.equal(btc[0].primary,'IBIT');assert.equal(btc[0].stock_group,false);
});
test('missing returns sort last while actual zero remains a valid value',()=>{
  const d=structuredClone(data),a=d.groups.find(g=>g.category==='theme'),b=d.groups.filter(g=>g.category==='theme')[1];
  for(const p of Object.values(d.products))p.returns_pct['1m']=null;
  d.products[a.primary].returns_pct['1m']=0;d.products[b.primary].returns_pct['1m']=-1;
  const rows=selectGroups(d);assert.equal(rows[0].primary,a.primary);assert.equal(rows[1].primary,b.primary);
});
test('mixed product dates cannot be displayed as one session',()=>{
  const d=structuredClone(data);d.products.HACK.as_of_date='1900-01-01';assert.throws(()=>validateMonitor(d));
});

test('expanded references preserve distinct assets and English theme search',()=>{
  assert.equal(selectGroups(data,{query:'Drones'})[0].primary,'DRNZ');
  assert.equal(selectGroups(data,{query:'Photonics'})[0].primary,'LYTE');
  const silver=selectGroups(data,{category:'macro',query:'Silver'});
  assert.equal(silver.length,1);assert.equal(silver[0].primary,'SLV');
  assert.equal(silver[0].stock_group,false);
  assert.equal(selectGroups(data,{query:'SIL'})[0].primary,'SIL');
});

test('missing holdings use a short status without internal history notes',()=>{
  const html=renderMembers({primary:'LYTE',scope_note:'Photonik & Optik',assessment:{history_note:'132 Handelssitzungen erforderlich.'}});
  assert.doesNotMatch(html,/132 Handelssitzungen/);
  assert.match(html,/Keine Bestandsdaten verfügbar/);
});

test('inconsistent declared category counts and duplicate references are rejected',()=>{
  const a=structuredClone(data);a.categories[0].expected_products++;assert.throws(()=>validateMonitor(a));
  const b=structuredClone(data);b.groups[1].primary=b.groups[0].primary;assert.throws(()=>validateMonitor(b));
});
test('overview summary uses ETF groups and never fabricates a legacy structural score',()=>{
  const body={innerHTML:''},d=structuredClone(data);for(const p of Object.values(d.products))p.returns_pct['1m']=null;renderSummary(d,body);assert.equal(body.innerHTML,'');assert.doesNotMatch(body.innerHTML,/narrative_structural_score/);
});

test('theme drill-down shows real dated holdings, gaps and sample coverage',()=>{
  const n=JSON.parse(fs.readFileSync(new URL('../data/etf_narratives.json',import.meta.url)));
  const h=n.groups.find(g=>g.primary==='HACK'),html=renderMembers(h);
  assert.match(html,/CRWD/);assert.match(html,/ETFIQ/);assert.ok(html.includes(h.holdings.as_of_date));
  assert.match(html,/RS-Score/);assert.doesNotMatch(html,/Verglichen wird derselbe ETF-Kreis/);assert.match(html,/Keine US-Kurshistorie/);
  assert.doesNotMatch(html,/Beauty \/ Cosmetics Products/);
  assert.match(renderMembers(n.groups.find(g=>g.primary==='AMLP')),/Keine Bestandsdaten verfügbar/);
});

test('ETF holdings sort by displayed values with missing numbers at the end',()=>{
  const bundle=JSON.parse(fs.readFileSync(new URL('../data/etf_narratives.json',import.meta.url)));
  const group={...bundle.groups.find(g=>g.primary==='HACK'),members:[
    {symbol:'LOW',name:'Zeta',returns_pct:{'1m':-12}},
    {symbol:'NODATA',name:'Alpha',returns_pct:{'1m':null}},
    {symbol:'HIGH',name:'Beta',returns_pct:{'1m':2}},
  ]};
  const tableOrder=options=>[...renderMembers(group,options).matchAll(/<tr><td><strong>(\w+)<\/strong>/g)].map(match=>match[1]);
  assert.deepEqual(tableOrder({key:'1m',descending:true}),['HIGH','LOW','NODATA']);
  assert.deepEqual(tableOrder({key:'1m',descending:false}),['LOW','HIGH','NODATA']);
  assert.deepEqual(tableOrder({key:'name',descending:false}),['NODATA','HIGH','LOW']);
  assert.match(renderMembers(group,{key:'1m',descending:false}),/aria-sort="ascending"><button[^>]+data-detail-sort="1m"/);
});

test('comparison products and sectors do not create extra theme score votes',()=>{
  const n=JSON.parse(fs.readFileSync(new URL('../data/etf_narratives.json',import.meta.url)));
  const d={...data,narrative_groups:Object.fromEntries(n.groups.map(g=>[g.id,g]))};
  assert.equal(selectGroups(d,{sort:'score'}).length,52);
  assert.equal(selectGroups(d,{sort:'score'}).filter(g=>g.primary==='HACK').length,1);
  const body={innerHTML:''};renderSummary(d,body);
  assert.equal((body.innerHTML.match(/<tr>/g)||[]).length,5);
  assert.equal((body.innerHTML.match(/<td/g)||[]).length,25);
});

test('momentum sorting highlights improving ranks, preserving zero and missing values',()=>{
  const d=structuredClone(data);d.narrative_groups={};const g=d.groups.filter(g=>g.category==='theme');
  d.narrative_groups[g[0].id]={assessment:{momentum_places:0}};
  d.narrative_groups[g[1].id]={assessment:{momentum_places:5}};
  d.narrative_groups[g[2].id]={assessment:{momentum_places:-2}};
  const result=selectGroups(d,{sort:'momentum'});
  assert.deepEqual(result.slice(0,3).map(g=>g.id),[g[1].id,g[0].id,g[2].id]);
  assert.match(momentumCell({momentum_places:5,momentum_per_session:1}),/\+5 Pl/);
  assert.match(momentumCell({momentum_places:-2,momentum_per_session:-0.4}),/negative/);
  assert.match(momentumCell({momentum_places:0,momentum_per_session:0}),/0 Pl/);
  assert.equal(momentumCell({momentum_places:null}),'');
});

test('medium-term rank momentum has its own value and never replaces the five-day measure',()=>{
  const a={momentum_places:2,momentum_per_session:.4,momentum_20_places:-4,momentum_20_per_session:-.2};
  assert.match(momentumCell(a),/\+2 Pl/);
  assert.match(momentumCell(a,20),/-4 Pl/);assert.match(momentumCell(a,20),/negative/);
  assert.equal(momentumCell({...a,momentum_20_places:null},20),'');
});
