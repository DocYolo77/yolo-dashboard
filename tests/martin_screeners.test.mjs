import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {selectMartinRows,martinCsv} from '../assets/martin-screen-results.mjs';

const data={meta:{eod_version:'v1',as_of_date:'2026-12-07'},presets:{leader:{symbols:['A','B']},potent:{symbols:['A']}},rows:[
  {symbol:'A',name:'Alpha',performance_1m_pct:2,near_either_ema:true,as_of_date:'2026-12-07'},
  {symbol:'B',name:'Beta',performance_1m_pct:8,near_either_ema:false,as_of_date:'2026-12-07'},
]};
test('Martin filters remain independent, sort by their own metrics, and preserve source',()=>{
  assert.deepEqual(selectMartinRows(data).map(r=>r.symbol),['B','A']);
  assert.deepEqual(selectMartinRows(data,{nearOnly:true}).map(r=>r.symbol),['A']);
  assert.deepEqual(selectMartinRows(data,{preset:'potent',query:'alpha'}).map(r=>r.symbol),['A']);
  assert.deepEqual(data.rows.map(r=>r.symbol),['A','B']);
});
test('CSV uses visible rows, dates and formula escaping',()=>{
  const csv=martinCsv([{...data.rows[0],name:'=BAD("x")'}],'leader');
  assert.equal(csv.split('\r\n').length,2);
  assert.ok(csv.includes("'=BAD"));assert.ok(csv.includes('2026-12-07'));assert.ok(!csv.includes('"B"'));
});
test('published data and controls expose exactly Leader and Potent',()=>{
  const payload=JSON.parse(readFileSync(new URL('../data/martin_screeners.json',import.meta.url),'utf8'));
  assert.deepEqual(Object.keys(payload.presets).sort(),['leader','potent']);
  assert.equal(payload.meta.methodology_id,'martin-massive-v2');
  assert.ok(payload.rows.every(r=>r.matched_presets.every(p=>['leader','potent'].includes(p))));
  const html=readFileSync(new URL('../stock-screener.html',import.meta.url),'utf8');
  assert.deepEqual([...html.matchAll(/data-martin-preset="([^"]+)"/g)].map(m=>m[1]),['leader','potent']);
});
