import {test} from 'node:test';
import assert from 'node:assert/strict';
import {rankedThemes,leaderPoints} from '../assets/leader-stalk.mjs';
test('ranked themes only, separate ETF and stock moves, retain zero and exclude missing prices',()=>{
  const a={category:'theme',id:'a',primary:'AAA',assessment:{rs_rank:2,rs_score:70},daily_pct:-1,
    members:[{symbol:'S',is_equity:true,daily_pct:0},{is_equity:true,daily_pct:null},{is_equity:false,daily_pct:4}]};
  const b={...a,id:'b',assessment:{rs_rank:1,rs_score:80}};
  const groups=rankedThemes({narrative_groups:{a,b,c:{...b,category:'sector'},d:{...b,assessment:null}}});
  assert.deepEqual(groups.map(g=>g.id),['b','a']);
  assert.deepEqual(leaderPoints(groups,'all','a').map(p=>p.value),[0,-1]);
  assert.deepEqual(leaderPoints(groups,'stocks').map(p=>p.rank),[1,2]);
  assert.equal(leaderPoints(groups,'etf').length,2);
});
import {leadersChart} from '../assets/leader-stalk.mjs';
test('rank one and strong quadrants sit on the right',()=>{
  const svg=leadersChart([{rank:1,symbol:'A',value:1,group:{name:'A'}}],51);
  assert.match(svg,/circle cx="1048"/);
  assert.match(svg,/x="1054".*?Starke Themen · ↑ 1/);
  assert.match(svg,/x="70" y="493"[^>]*>#51/);
});
