import {test} from 'node:test';
import assert from 'node:assert/strict';
import {selectMartinRows,martinCsv,usablePremarket} from '../assets/martin-screen-results.mjs';

const data={meta:{eod_version:'v1',as_of_date:'2026-12-07'},presets:{leader:{symbols:['A','B']},potent:{symbols:['A']},premarket:{symbols:['A','B']}},rows:[
  {symbol:'A',name:'Alpha',performance_1m_pct:2,near_either_ema:true,as_of_date:'2026-12-07'},
  {symbol:'B',name:'Beta',performance_1m_pct:8,near_either_ema:false,as_of_date:'2026-12-07'},
]};
test('Martin filters remain independent, sort by their own metrics, and preserve source',()=>{
  assert.deepEqual(selectMartinRows(data).map(r=>r.symbol),['B','A']);
  assert.deepEqual(selectMartinRows(data,{nearOnly:true}).map(r=>r.symbol),['A']);
  assert.deepEqual(selectMartinRows(data,{preset:'potent',query:'alpha'}).map(r=>r.symbol),['A']);
  assert.deepEqual(data.rows.map(r=>r.symbol),['A','B']);
});
test('premarket needs matching snapshots and accepts a zero change',()=>{
  const pm={meta:{status:'ready',eod_version:'v1',basis_as_of_date:'2026-12-07',as_of_date:'2026-12-08'},rows:[{symbol:'A',premarket_change_pct:0}]};
  assert.equal(usablePremarket(data,pm,'2026-12-08'),true);
  assert.equal(usablePremarket(data,pm,'2026-12-09'),false);
  assert.equal(usablePremarket(data,{...pm,meta:{...pm.meta,eod_version:'old'}},'2026-12-08'),false);
  assert.deepEqual(selectMartinRows(data,{preset:'premarket'},pm).map(r=>r.symbol),['A']);
  assert.equal(selectMartinRows(data,{preset:'premarket'}).length,0);
});
test('CSV uses visible rows, dates and formula escaping',()=>{
  const csv=martinCsv([{...data.rows[0],name:'=BAD("x")'}],'leader');
  assert.equal(csv.split('\r\n').length,2);
  assert.ok(csv.includes("'=BAD"));assert.ok(csv.includes('2026-12-07'));assert.ok(!csv.includes('"B"'));
});
