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

test('QQQ and RSP rebase the current point and each dated trail observation',()=>{
  const instrument={returns_pct:{'1m':9,'3m':-3}};
  const products={HACK:{...instrument},QQQ:{returns_pct:{'1m':3,'3m':-4}},RSP:{returns_pct:{'1m':11,'3m':2}}};
  const dates=Array.from({length:6},(_,i)=>`2026-12-0${i+1}`);
  for(const p of Object.values(products)){
    p.map_returns=dates.map((date,i)=>({date,x:p.returns_pct['1m']-(5-i),y:p.returns_pct['3m']+2*(5-i)}));
  }
  products.QQQ.map_returns[0].x-=3;
  const sample={products,meta:{map_lookback_sessions:5,map_comparison_date:dates[0],as_of_date:dates[5]}};
  const group={id:'cyber',name:'Cybersecurity',primary:'HACK'};
  const [qqq]=mapPoints(sample,[group],'QQQ'),[rsp]=mapPoints(sample,[group],'RSP');
  assert.deepEqual([qqq.x,qqq.y,qqq.quadrant,qqq.trail[0].x],[6,1,'leading',9]);
  assert.deepEqual([rsp.x,rsp.y,rsp.quadrant,rsp.trail[0].y],[-2,-5,'lagging',-5]);
  const markup=mapMarkup([qqq],[qqq],'all',null,true,[],false,'ticker','QQQ');
  assert.match(markup,/data-map-benchmark="QQQ" aria-pressed="true"/);
  for(const label of ['Fallend ·','Outperformer ·','Underperformer ·','Aufsteigend ·','Stärker als QQQ','1M ggü. QQQ'])assert.ok(markup.includes(label),label);
  assert.doesNotMatch(markup,/gegenüber SPY|als SPY|ggü\. SPY/);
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

test('filtered points get ticker labels where there is room and all appear in the list',()=>{
  const points=mapPoints(data,groups);
  const filtered=mapMarkup(points,points,'all',null,true,[],true);
  assert.equal((filtered.match(/data-map-entry=/g)||[]).length,points.length);
  assert.match(filtered,/map-label-visible/);
  assert.match(filtered,/<strong>HACK<\/strong> <span>Cybersecurity<\/span>/);
  assert.doesNotMatch(mapMarkup(points,points),/map-label-visible|data-map-entry/);
  const subset=points.filter(p=>p.direction==='rising');
  const rising=mapMarkup(points,points,'rising');
  assert.equal((rising.match(/data-map-entry=/g)||[]).length,subset.length);
});

test('ticker list sorts by score and signed momentum, keeping unranked entries last',()=>{
  const sample=mapPoints(data,groups)[0];
  const points=[
    {...sample,id:'A',symbol:'A',score:40,momentum:12},
    {...sample,id:'B',symbol:'B',score:60,momentum:-16},
    {...sample,id:'C',symbol:'C',score:null,momentum:null},
    {...sample,id:'D',symbol:'D',score:50,momentum:0},
  ];
  const order=key=>{
    const markup=mapMarkup(points,points,'all',null,true,[],true,key);
    return [...markup.matchAll(/data-map-entry="([^"]+)"/g)].map(match=>match[1]);
  };
  assert.deepEqual(order('score-desc'),['B','D','A','C']);
  assert.deepEqual(order('score-asc'),['A','D','B','C']);
  assert.deepEqual(order('momentum-desc'),['A','D','B','C']);
  assert.deepEqual(order('momentum-asc'),['B','D','A','C']);
});

test('sector map is separate, untrusted labels are escaped, and empty filters have explicit state',()=>{
  assert.equal(mapPoints(data,data.groups.filter(g=>g.category==='sector')).length,11);
  const point={...mapPoints(data,groups)[0],name:'<img src=x onerror=alert(1)>',symbol:'<script>'};
  const html=mapMarkup([point],[point]);assert.ok(!html.includes('<img'));assert.ok(!html.includes('<script>'));
  assert.match(html,/&lt;img/);assert.match(mapMarkup([],[]),/Keine passenden Punkte/);
});

test('arrows use actual earlier map coordinates and omit incomplete or mismatched histories',()=>{
  const points=mapPoints(data,groups),hack=points.find(p=>p.symbol==='HACK');
  assert.equal(hack.trail.length,6);
  assert.equal(hack.trail[0].date,data.meta.map_comparison_date);
  assert.equal(hack.trail.at(-1).date,data.meta.as_of_date);
  assert.equal(hack.trail.at(-1).x,hack.x);assert.equal(hack.trail.at(-1).y,hack.y);
  assert.notDeepEqual([hack.trail[0].x,hack.trail[0].y],[hack.x,hack.y]);
  for(const change of [h=>h.pop(),h=>h[0].date='2099-01-01',h=>h[2].x=null,h=>h.at(-1).x+=1]){
    const d=structuredClone(data);change(d.products.HACK.map_history);
    const p=mapPoints(d,groups).find(p=>p.symbol==='HACK');
    assert.equal(p.trail.length,0);assert.equal(p.x,hack.x);assert.equal(p.y,hack.y);
  }
});

test('arrow head points toward the current bubble, origin is earlier, and static points get no fake arrow',()=>{
  const trail=Array.from({length:6},(_,i)=>({date:`2026-11-${String(10+i).padStart(2,'0')}`,x:-10+i*4,y:-15+i*7}));
  const p={id:'a',name:'Example',symbol:'A',x:10,y:20,direction:'rising',quadrant:'leading',score:50,momentum:1,trail};
  const html=mapMarkup([p]);
  assert.match(html,/map-trail-origin/);assert.match(html,/marker-end="url\(#map-arrow-rising\)"/);
  const arrow=html.match(/<line x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)" marker-end/).slice(1).map(Number);
  const dot=html.match(/class="map-dot" cx="([^"]+)" cy="([^"]+)"/).slice(1).map(Number);
  assert.ok(arrow[2]>arrow[0]);assert.ok(arrow[3]<arrow[1]);
  assert.ok(Math.hypot(dot[0]-arrow[2],dot[1]-arrow[3])>=8);
  const still={...p,trail:trail.map(t=>({...t,x:p.x,y:p.y}))};
  assert.doesNotMatch(mapMarkup([still]),/marker-end=/);
});

test('arrows can be hidden without moving axes, and at most six movements are featured',()=>{
  const points=mapPoints(data,data.groups),all=mapMarkup(points),off=mapMarkup(points,points,'all',null,false);
  assert.match(all,/data-map-trails checked/);assert.doesNotMatch(off,/data-map-trails checked|marker-end=/);
  const featured=(all.match(/class="map-trail featured"/g)||[]).length;
  assert.equal(featured,6);
  assert.equal((all.match(/data-map-id=/g)||[]).length,points.length);
  const zero=html=>html.match(/<line class="map-zero"[^>]+>/g);
  assert.deepEqual(zero(all),zero(off));
  assert.deepEqual(zero(all),zero(mapMarkup(points,points,'rising')));
  assert.ok(!all.includes('NaN'));assert.ok(!all.includes('undefined'));
});
import {biggestMoves,installMomentumMap} from '../assets/momentum-map.mjs';
test('largest absolute moves omit flat and unavailable ranks',()=>{
  assert.deepEqual(biggestMoves([null,0,1,-9,4,-3,8,2].map(momentum=>({momentum}))).map(p=>p.momentum),[-9,8,4,-3,2]);
});
test('table selection brings a single point forward and can be cleared',()=>{
  const root={addEventListener(){}},map=installMomentumMap(root,data,()=>{});
  map.update(groups,groups);
  for(const g of groups.slice(0,2)){
    map.select(g.id,true);
    assert.equal(root.innerHTML.match(/map-point \w+ selected/g).length,1);
    assert.equal([...root.innerHTML.matchAll(/data-map-id="([^"]+)"/g)].at(-1)[1],g.id);
  }
  map.select(groups[1].id,false);
  assert.doesNotMatch(root.innerHTML,/map-point \w+ selected/);
});

test('five winners and five losers are independent and ordered',()=>{
  const points=[1,2,3,4,5,6,-1,-2,-3,-4,-5,-6,0,null].map((momentum,i)=>({
    ...mapPoints(data,groups)[0],id:String(i),momentum
  }));
  assert.deepEqual([...mapMarkup(points).matchAll(/data-mover="(\d+)"/g)].map(m=>points[m[1]].momentum),[6,5,4,3,2,-6,-5,-4,-3,-2]);
});
test('hide all, enable one group, then restore all',()=>{
  const handlers={},root={addEventListener(k,v){handlers[k]=v;}};
  const click=key=>handlers.click({target:{closest:()=>({dataset:{[key]:''}})}});
  const map=installMomentumMap(root,data,()=>{});
  map.update(data.groups,data.groups);
  click('hideAll');
  assert.doesNotMatch(root.innerHTML,/data-map-id=|data-mover=/);
  map.toggle(groups[0].id);
  assert.equal(root.innerHTML.match(/data-map-id=/g).length,1);
  click('restoreAll');
  assert.equal(root.innerHTML.match(/data-map-id=/g).length,91);
});
