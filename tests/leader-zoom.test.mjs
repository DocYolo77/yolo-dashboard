import test from 'node:test';
import assert from 'node:assert/strict';
import {leadersChart} from '../assets/leader-stalk.mjs';
test('Leader Stalk labels two distinct leaders and weakest ticker, then adds names on zoom',()=>{
  const points=[8,8,7,3,2,-9,-10].map((value,i)=>({symbol:'AABCDEZ'[i],value,rank:i+1,group:{name:'Theme'}}));
  const names=z=>[...leadersChart(points,7,z).matchAll(/class="leader-name"[^>]*>(\w+)/g)].map(m=>m[1]);
  assert.deepEqual(names(1),['A','B','Z']);
  assert.equal(names(4).length,6);
  assert.match(leadersChart(points.slice(0,1),7),/leader-name/);
});
