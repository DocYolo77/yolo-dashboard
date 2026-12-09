import {test} from 'node:test';
import assert from 'node:assert/strict';
import {escapeHTML, format, selectBars} from '../assets/market-overview.mjs';
import {renderOverview} from '../assets/market-overview.mjs';
import fs from 'node:fs';

test('current overview HTML and real payload render every chart without the removed Opportunities table',()=>{
  const html=fs.readFileSync(new URL('../market-overview.html',import.meta.url),'utf8');
  const data=JSON.parse(fs.readFileSync(new URL('../data/market_overview.json',import.meta.url)));
  const element=()=>({innerHTML:'',textContent:'',className:'',clientWidth:600,clientHeight:260,
    attributes:{},listeners:{},classList:{toggle(){}},
    setAttribute(k,v){this.attributes[k]=v;},addEventListener(k,v){this.listeners[k]=v;},
    querySelector(){return this.svg??=element();}});
  const nodes=new Map([...html.matchAll(/id="([^"]+)"/g)].map(([,id])=>[id,element()]));
  const ranges=['1M','3M','6M','YTD','1Y'].map(range=>({...element(),dataset:{range}}));
  assert.equal(nodes.has('opportunities'),false);
  globalThis.document={getElementById:id=>nodes.get(id)??null,querySelectorAll:()=>ranges};
  globalThis.window={addEventListener(){}};
  try{
    renderOverview(data);
    for(const id of ['priceChart','breadthChart','mcoChart']){
      assert.match(nodes.get(id).innerHTML,/<svg/);
      assert.ok(nodes.get(id).svg.attributes['aria-label']);
    }
    const yearCaption=nodes.get('priceCaption').textContent;
    const yearCount=Number(yearCaption.match(/(\d+) Sitzungen/)[1]);
    assert.ok(yearCount>=240&&yearCount<=252);
    ranges[0].listeners.click();
    assert.notEqual(nodes.get('priceCaption').textContent,yearCaption);
    assert.ok(nodes.get('priceCaption').textContent.includes(data.meta.as_of_date));
    ranges[4].listeners.click();
    assert.equal(nodes.get('priceCaption').textContent,yearCaption);
    assert.match(nodes.get('structure').innerHTML,/Nasdaq 100/);
    assert.doesNotMatch(nodes.get('structure').innerHTML,/Dashboard-Universum|Aktien in dieser Auswahl|879 Titel/);
    assert.ok(data.leadership.length>0);
    for(const row of data.leadership)assert.ok(nodes.get('leadership').innerHTML.includes(escapeHTML(row.symbol)));
    assert.doesNotMatch(nodes.get('leadership').innerHTML,/stock-screener.html/);
    assert.doesNotMatch(html,/eligible YOLO|Dashboard-Universum|RS 3M/);
  }finally{delete globalThis.document;delete globalThis.window;}
});

test('missing values stay unavailable, including numeric-looking strings',()=>{
  for(const v of [null, undefined, NaN, Infinity, '42']) assert.equal(format(v),'—');
  assert.equal(format(0),'0,0');
});
test('untrusted labels cannot inject markup',()=>{
  assert.equal(escapeHTML('<img onerror="x">&'), '&lt;img onerror=&quot;x&quot;&gt;&amp;');
});
test('periods anchor to session date, exclude future and invalid candles',()=>{
  const bar=date=>({date,o:1,h:2,l:1,c:2,v:10});
  const bars=['2025-12-31','2026-01-02','2026-10-01','2026-11-18','2026-11-19'].map(bar);
  bars.push({...bar('2026-11-17'),c:null});
  assert.deepEqual(selectBars(bars,'1M','2026-11-18').map(b=>b.date),['2026-11-18']);
  assert.deepEqual(selectBars(bars,'YTD','2026-11-18').map(b=>b.date),['2026-01-02','2026-10-01','2026-11-18']);
  assert.equal(selectBars(bars,'1Y','invalid').length,0);
});
