import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {historyChart} from '../assets/dashboard-charts.mjs';
import {breadthSpecs} from '../assets/marktbreite.mjs';
import {breadthExplanations,helpButton} from '../assets/breadth-help.mjs';
import {calculatePosition,calculateTakeProfit,calculateTakeProfitPlan} from '../assets/trade-calculator.mjs';
test('breadth ranges preserve aligned dates, real zeros and gaps',()=>{
  const dates=Array.from({length:90},(_,i)=>`day-${i}`),values=dates.map((_,i)=>i===88?null:i===89?0:i);
  const chart=historyChart({dates,series:[{name:'test',values}],range:'1M'});
  assert.match(chart,/21 Sitzungen/);assert.match(chart,/day-69/);assert.doesNotMatch(chart,/day-0<|NaN|undefined/);
  assert.match(chart,/ M/);
  const mobile=historyChart({dates,series:[{values}],width:321});
  assert.match(mobile,/viewBox="0 0 321 235"/);assert.match(mobile,/day-89/);
  assert.match(historyChart({dates,series:[{values:[1,2]}]}),/Keine historischen Daten/);
});
test('Nasdaq and sector breadth panels contain aligned actual histories on the score day',()=>{
  const data=JSON.parse(fs.readFileSync(new URL('../data/market_overview.json',import.meta.url)));
  assert.equal(breadthSpecs.length,5);
  for(const spec of breadthSpecs){
    const source=spec.id==='sectors'?{...Object.fromEntries(spec.keys.map(k=>[k,data.diagnostics.sectors.history])),sector_dates:data.diagnostics.sectors.dates}:data.nasdaq;
    const dates=source[spec.dates];assert.ok(dates.length>63);assert.equal(dates.at(-1),data.meta.as_of_date);
    const series=spec.keys.map(key=>({name:key,values:spec.id==='averages'?source.kma_history[key]:source[key]}));
    for(const s of series)assert.equal(s.values.length,dates.length);
    assert.match(historyChart({...spec,dates,series}),/<svg/);
  }
  assert.ok(data.narrative_details.length>40);assert.ok(data.market_tables.futures.length>0);assert.equal(data.opportunities,undefined);
});
test('breadth help covers each chart and average and explains the displayed McClellan calculations',()=>{
  const info=breadthExplanations({high_low_sessions:21,minimum_coverage:.9});
  for(const spec of breadthSpecs)assert.ok(info[spec.id],spec.id);
  for(const key of ['sma5','ema10','ema21','sma50','sma200','summation_zscore_sma10'])assert.ok(info[key],key);
  assert.match(info.mco.join(' '),/19-Tage-EMA.*39-Tage-EMA|39-Tage-EMA.*19-Tage-EMA/);
  assert.match(info.mcsi.join(' '),/summiert.*200 Handelstage/);
  assert.match(info.averages.join(' '),/90 %/);
  assert.match(info.highlow.join(' '),/21-Tage-Hoch/);
  assert.match(helpButton(info.mco,'mco-help'),/popovertarget="mco-help"[\s\S]*id="mco-help" popover="auto"/);
});
test('position sizing honours currency conversion, rounding and stop allocations',()=>{
  const r=calculatePosition({equity:100000,riskPct:.5,entry:150,stop:142.5,fx:1.1});
  assert.equal(r.shares,73);assert.equal(r.stops[0].quantity+r.stops[1].quantity,73);
  assert.ok(r.stops.reduce((sum,s)=>sum-s.pnl,0)<=500);
  assert.equal(r.targets[1].price,165);
  const short=calculatePosition({equity:100000,riskPct:.5,entry:150,stop:157.5,fx:1,currency:'EUR',direction:'short',mode:'single'});
  assert.equal(short.shares,66);assert.equal(short.stops[0].pnl,-495);assert.equal(short.targets[0].price,142.5);
  assert.ok(Math.abs(r.stops.reduce((sum,s)=>sum+s.percent,0)-100)<1e-9);
});
test('invalid stops and nonfinite or negative risk cannot produce stale results',()=>{
  const input={equity:100000,riskPct:.5,entry:150,stop:142.5};
  for(const patch of [{stop:150},{stop:160},{equity:0},{fx:0},{riskPct:-1},{entry:NaN},{riskPct:101}])assert.throws(()=>calculatePosition({...input,...patch}));
});
test('take-profit targets respect direction, initial risk and whole-share exits',()=>{
  const input={entry:150,riskPerShare:7.5,shares:66,direction:'long',unit:'percent',target:10,exitPct:25};
  assert.deepEqual(calculateTakeProfit(input),{price:165,quantity:16,remaining:50});
  assert.deepEqual(calculateTakeProfit({...input,direction:'short',unit:'r',target:2,exitPct:100}),
    {price:135,quantity:66,remaining:0});
  assert.deepEqual(calculateTakeProfit({...input,direction:'short',target:10,exitPct:1}),
    {price:135,quantity:0,remaining:66});
  for(const patch of [{direction:'short',target:100},{target:NaN},{exitPct:0},{exitPct:101}]){
    assert.throws(()=>calculateTakeProfit({...input,...patch}));
  }
});
test('take-profit plans mix direct prices, percent and R against the same starting quantity',()=>{
  const position={entry:150,riskPerShare:7.5,shares:66,direction:'long'};
  const targets=[
    {unit:'price',target:'160.125',exitPct:'25'},
    {unit:'percent',target:'10',exitPct:'20'},
    {unit:'r',target:'3',exitPct:'35'},
  ];
  const plan=calculateTakeProfitPlan(position,targets);
  assert.deepEqual(plan.rows.map(row=>[row.result.price,row.result.quantity]),[[160.125,16],[165,13],[172.5,23]]);
  assert.equal(plan.remaining,14);
  const over=calculateTakeProfitPlan(position,[...targets,{unit:'price',target:'190',exitPct:'25'}]);
  assert.equal(over.overAllocated,true);
  assert.equal(over.remaining,null);
  const wrongSide=calculateTakeProfitPlan({...position,direction:'short'},targets.slice(0,1));
  assert.match(wrongSide.rows[0].error,/unter dem Einstieg/);
});
test('new navigation reaches every section and excludes Opportunities',()=>{
  const details=fs.readFileSync(new URL('../dashboard-details.html',import.meta.url),'utf8');
  for(const file of ['market-overview.html','stock-screener.html','marktbreite.html','dashboard-details.html','faq-tutorial.html']){
    const html=fs.readFileSync(new URL('../'+file,import.meta.url),'utf8');
    assert.doesNotMatch(html,/opportunities/i);
    assert.doesNotMatch(html,/track.?record|docs\.google\.com\/spreadsheets/i);
    const nav=html.match(/<nav[\s\S]*?<\/nav>/)[0];assert.equal((nav.match(/<a /g)||[]).length,9);
    assert.match(nav,/#momentum-regime/);
    assert.doesNotMatch(nav,/#market-regime|#qqq-health|QQQ Health|Market Regime/);
    assert.doesNotMatch(html,/Momentum-Umfeld|Fortsetzung nach|Vergleichsstand|Lokale Vorschau|kein Deployment|Betriebsabnahme/);
    for(const [,id] of nav.matchAll(/dashboard-details.html#([a-z-]+)/g))assert.ok(details.includes(`id="${id}"`),id);
  }
  assert.ok(details.includes('id="momentum-regime"'));
  assert.deepEqual([...details.matchAll(/data-rs-view="([^"]+)"/g)].map(match=>match[1]),['bubbles','leaders']);
  assert.doesNotMatch(details,/id="qqq-health"|id="market-regime"/);
  for(const label of ['Tradingsystem: Aktien','Aktuelle Indikatoren für Aktien'])assert.ok(details.includes(label));
});
