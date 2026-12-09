import test from 'node:test';
import assert from 'node:assert/strict';
import {renderTickerChart} from '../assets/ticker-hover-chart.mjs';
const options={symbol:'TEST',asOf:'2026-11-19',version:'revision'};
const fixture=()=>({symbol:'TEST',as_of_date:options.asOf,eod_version:options.version,bars:[
  {date:'2026-11-18',o:100,h:105,l:99,c:104,v:1000,ema10:101,ema20:100,sma50:99},
  {date:'2026-11-19',o:104,h:106,l:100,c:102,v:1200,ema10:102,ema20:101,sma50:100},
]});
test('renders real OHLC candles and the requested three moving averages',()=>{
  const markup=renderTickerChart(fixture(),options);
  for(const [key,color] of [['ema10','#ffffff'],['ema20','#ff9f43'],['sma50','#ff5b5b']]){
    assert.match(markup,new RegExp(`data-average="${key}"[^>]+stroke="${color}"`));
  }
  assert.match(markup,/fill="#f5f5f5"/);assert.match(markup,/fill="#080808"/);
  assert.match(markup,/class="negative"/);assert.match(markup,/102,00 USD/);
});
test('rejects mixed symbol, revision, session and stale last candle',()=>{
  for(const patch of [{symbol:'OTHER'},{as_of_date:'2026-11-18'},{eod_version:'old'}])
    assert.throws(()=>renderTickerChart({...fixture(),...patch},options));
  const stale=fixture();stale.bars.pop();assert.throws(()=>renderTickerChart(stale,options));
});
test('rejects malformed candles and out-of-order history',()=>{
  const bad=fixture();bad.bars[1].h=90;assert.throws(()=>renderTickerChart(bad,options));
  const order=fixture();order.bars[0].date=options.asOf;assert.throws(()=>renderTickerChart(order,options));
});
test('permits missing early averages without connecting through gaps',()=>{
  const data=fixture();data.bars[0].ema10=null;
  const markup=renderTickerChart(data,options);
  assert.match(markup,/data-average="ema10" d=" M/);
  assert.doesNotMatch(markup,/NaN|undefined/);
});
