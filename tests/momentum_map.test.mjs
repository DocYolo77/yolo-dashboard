import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {mapPoints,mapMarkup,axisDomain,quadrant,direction} from '../assets/momentum-map.mjs';
const monitor=JSON.parse(fs.readFileSync(new URL('../data/etf_monitor.json',import.meta.url)));
const narratives=JSON.parse(fs.readFileSync(new URL('../data/etf_narratives.json',import.meta.url)));
const data={...monitor,narrative_groups:Object.fromEntries(narratives.groups.map(g=>[g.id,g]))};
const groups=data.groups.filter(g=>g.category==='theme');

test('combined map includes all 91 primary groups without duplicating comparison ETFs',()=>{
  const points=mapPoints(data,data.groups);
  assert.equal(points.length,91);
  assert.equal(new Set(points.map(p=>p.symbol)).size,91);
  assert.ok(points.some(p=>p.symbol==='QQQ'));
  assert.ok(points.some(p=>p.symbol==='IBIT'));
  assert.ok(points.some(p=>p.symbol==='EWG'));
  assert.equal(points.find(p=>p.symbol==='IBIT').direction,'unknown');
});

test('all 52 real themes have exactly one point and use SPY outperformance in percentage points',()=>{
  const points=mapPoints(data,groups);assert.equal(points.length,52);assert.equal(new Set(points.map(p=>p.id)).size,52);
  const hack=points.find(p=>p.symbol==='HACK');
  assert.equal(hack.x,data.products.HACK.outperformance_spy_pp['1m']);
  assert.equal(hack.y,data.products.HACK.outperformance_spy_pp['3m']);
  const momentum=narratives.groups.find(g=>g.primary==='HACK').assessment.momentum_places;
  assert.equal(hack.direction,momentum>0?'rising':momentum<0?'falling':'steady');assert.equal(hack.momentum,momentum);
});

test('quadrants and directions include exact zero without treating missing observations as zero',()=>{
  assert.equal(quadrant(1,1),'leading');assert.equal(quadrant(-1,1),'weakening');
  assert.equal(quadrant(1,-1),'improving');assert.equal(quadrant(-1,-1),'lagging');assert.equal(quadrant(0,0),'leading');
  assert.equal(direction(0),'steady');assert.equal(direction(null),'unknown');assert.equal(direction(-1),'falling');
  const d=structuredClone(data);d.products.HACK.outperformance_spy_pp['1m']=0;
  assert.equal(mapPoints(d,groups).find(p=>p.symbol==='HACK').x,0);
  d.products.HACK.outperformance_spy_pp['1m']=null;
  assert.equal(mapPoints(d,groups).length,51);
});

test('axes include zero and all observations, with nonzero domain for empty and flat sets',()=>{
  for(const values of [[],[0,0],[1,2,3],[-30,-10],[-0.002,0.001]]){
    const d=axisDomain(values);assert.ok(d.min<d.max);assert.ok(d.min<=0&&d.max>=0);assert.ok(d.step>0);
    assert.ok(values.every(v=>d.min<=v&&v<=d.max));
  }
});

test('direction filters preserve chart axes and show only matching equal-size accessible points',()=>{
  const points=mapPoints(data,groups),all=mapMarkup(points,points),up=mapMarkup(points,points,'rising');
  assert.equal((all.match(/data-map-id=/g)||[]).length,52);
  assert.equal((up.match(/data-map-id=/g)||[]).length,points.filter(p=>p.direction==='rising').length);
  assert.ok(!up.includes('map-point falling'));
  assert.equal((all.match(/class="map-dot"[^>]*r="6"/g)||[]).length,52);
  assert.equal((all.match(/tabindex="0" role="button"/g)||[]).length,52);
  const zero=html=>html.match(/<line class="map-zero"[^>]+>/g);
  assert.deepEqual(zero(all),zero(up));
});

test('sector map is separate, untrusted labels are escaped, and empty filters have explicit state',()=>{
  assert.equal(mapPoints(data,data.groups.filter(g=>g.category==='sector')).length,11);
  const point={...mapPoints(data,groups)[0],name:'<img src=x onerror=alert(1)>',symbol:'<script>'};
  const html=mapMarkup([point],[point]);assert.ok(!html.includes('<img'));assert.ok(!html.includes('<script>'));
  assert.match(html,/&lt;img/);assert.match(mapMarkup([],[]),/Keine passenden Punkte/);
});
