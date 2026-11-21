import {test} from 'node:test';
import assert from 'node:assert/strict';
import {selectRows,displayedHorizon,toCsv} from '../assets/stock-screener.mjs';

const rows=[
  {symbol:'A',name:'Alpha',as_of_date:'2026-11-19',close:100,near_ema10:true,near_ema20:false,near_either_ema:true,rs_rank:{'1w':99,'1m':95},outperformance_spy_pp:{'1w':2,'1m':8},matched_presets:['1w','1m']},
  {symbol:'B',name:'Beta',as_of_date:'2026-11-19',close:200,near_ema10:false,near_ema20:true,near_either_ema:true,rs_rank:{'1w':97,'1m':100},outperformance_spy_pp:{'1w':3,'1m':12},matched_presets:['1w','1m']},
  {symbol:'C',name:'Gamma',as_of_date:'2026-11-19',close:50,near_ema10:false,near_ema20:false,near_either_ema:false,rs_rank:{'1w':96,'1m':94},outperformance_spy_pp:{'1w':1,'1m':2},matched_presets:['1w','1m']},
];
const data={rows,union:{symbols:['A','B','C']},presets:{'1w':{symbols:['A','B','C']},'1m':{symbols:['A','B','C']}}};

test('checkbox off keeps every result; on limits either EMA',()=>{
  assert.equal(selectRows(data).length,3);
  assert.deepEqual(selectRows(data,{nearOnly:true}).map(r=>r.symbol),['B','A']);
  assert.equal(selectRows(data,{nearOnly:false,emaMode:'ema10'}).length,3);
});
test('individual EMA modes work in both individual and combined lists',()=>{
  for(const preset of ['1w','1m','union']){
    assert.deepEqual(selectRows(data,{preset,nearOnly:true,emaMode:'ema10'}).map(r=>r.symbol),['A']);
    assert.deepEqual(selectRows(data,{preset,nearOnly:true,emaMode:'ema20'}).map(r=>r.symbol),['B']);
  }
});
test('combined list uses the matching horizon for rank and SPY comparison',()=>{
  assert.equal(displayedHorizon(rows[0],'union'),'1w');
  assert.equal(displayedHorizon(rows[1],'union'),'1m');
  assert.equal(displayedHorizon(rows[0],'1m'),'1m');
  assert.deepEqual(selectRows(data,{sort:'outperformance'}).map(r=>r.symbol),['B','A','C']);
});
test('query and sort apply to current results without mutating source',()=>{
  assert.deepEqual(selectRows(data,{query:'gamma'}).map(r=>r.symbol),['C']);
  assert.deepEqual(selectRows(data,{sort:'close',descending:false}).map(r=>r.symbol),['C','A','B']);
  assert.deepEqual(data.rows.map(r=>r.symbol),['A','B','C']);
});
test('CSV exports exactly the selected rows and escapes spreadsheet formulas',()=>{
  const selected=selectRows(data,{nearOnly:true,emaMode:'ema10'});
  const csv=toCsv(selected,'union');
  assert.equal(csv.split('\r\n').length,2);
  assert.ok(csv.includes('"A"'));assert.ok(!csv.includes('"B"'));
  const dangerous=toCsv([{...rows[0],name:'=HYPERLINK("bad")'}],'union');
  assert.ok(dangerous.includes("'=HYPERLINK"));assert.ok(dangerous.includes('""bad""'));
});
