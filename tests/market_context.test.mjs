import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {globalMarkets,sentimentPanels,priceStructure,benchmarkTable,optionalNumber} from '../assets/market-context.mjs';

test('empty sentiment cards vanish while zero and actual observations remain visible',()=>{
  assert.equal(sentimentPanels({fear_greed:null,put_call:null}),'');
  assert.equal(sentimentPanels({fear_greed:{score:'0'},put_call:NaN}),'');
  const html=sentimentPanels({fear_greed:{score:0,rating:'<test>'},put_call:0});
  assert.match(html,/Fear &amp; Greed|Fear & Greed/);assert.match(html,/Put\/Call Ratio/);
  assert.match(html,/>0<\/div>/);assert.match(html,/>0,00<\/div>/);assert.match(html,/&lt;test&gt;/);
  assert.doesNotMatch(html,/—|NaN|undefined/);
});

test('markets without quotes and entirely empty change columns are omitted',()=>{
  const html=globalMarkets({global:[{name:'CSI 300',price:null},{name:'Nikkei',price:100,d1_pct:0,w1_pct:-1,ytd_pct:null}],
    crypto:[{name:'<BTC>',price:200,d1_pct:2}],europe:[{name:'empty',price:Infinity}]});
  assert.doesNotMatch(html,/CSI 300|Europa|<th>YTD|—|NaN|undefined/);
  assert.match(html,/Nikkei/);assert.match(html,/0,0 %/);assert.match(html,/-1,0 %/);
  assert.match(html,/&lt;BTC&gt;/);
  assert.equal(globalMarkets({global:[{price:null}]}),'');
});

test('price structure and benchmark cells distinguish zero from missing data',()=>{
  const html=priceStructure({close:100,ema10:null,atr14:0,dist_ema10_pct:0,dist_ema20_pct:-2});
  assert.match(html,/Schlusskurs/);assert.match(html,/ATR14/);assert.match(html,/0,00 USD/);
  assert.doesNotMatch(html,/<p class="metric-description">EMA10<|—|NaN|undefined/);
  assert.match(html,/0,0 %/);assert.match(html,/-2,0 %/);
  assert.equal(priceStructure({close:null}),'');
  const table=benchmarkTable({SPY:{c:100,ema10:100},QQQ:{c:null,ema10:50}});
  assert.match(table,/SPY/);assert.match(table,/0,0 %/);assert.doesNotMatch(table,/QQQ|SMA200|—/);
});

test('optional numerical labels hide missing data without hiding genuine zero',()=>{
  for(const value of [null,undefined,NaN,Infinity,'0'])assert.equal(optionalNumber(value,{suffix:' %'}),'');
  assert.equal(optionalNumber(0,{suffix:' %'}),'0,0 %');
  assert.equal(optionalNumber(-2,{sign:true,suffix:' PP'}),'-2,0 PP');
});

test('rendered copy and visible FAQ omit the provider brand',()=>{
  const faq=fs.readFileSync(new URL('../assets/faq-tutorial.mjs',import.meta.url),'utf8');
  const page=fs.readFileSync(new URL('../stock-screener.html',import.meta.url),'utf8');
  assert.doesNotMatch(faq,/massive/i);assert.doesNotMatch(page,/massive/i);
  const data=JSON.parse(fs.readFileSync(new URL('../data/market_overview.json',import.meta.url),'utf8'));
  assert.doesNotMatch(globalMarkets(data.market_tables)+sentimentPanels(data.sentiment),/massive/i);
});
