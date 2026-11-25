import {fmt,signed,escape} from './dashboard-charts.mjs?v=20261125b';

const finite=v=>typeof v==='number'&&Number.isFinite(v);
export function quadrant(x,y){return y>=0?(x>=0?'leading':'weakening'):(x>=0?'improving':'lagging');}
export function direction(value){return !finite(value)?'unknown':value>0?'rising':value<0?'falling':'steady';}
export function mapPoints(data,groups){
  return groups.flatMap(g=>{
    const p=data.products[g.primary],a=data.narrative_groups?.[g.id]?.assessment;
    const x=p?.outperformance_spy_pp?.['1m'],y=p?.outperformance_spy_pp?.['3m'];
    return finite(x)&&finite(y)?[{id:g.id,name:g.name,symbol:g.primary,x,y,quadrant:quadrant(x,y),
      direction:direction(a?.momentum_places),momentum:a?.momentum_places??null,score:a?.rs_score??null}]:[];
  });
}
export function axisDomain(values){
  const usable=values.filter(finite);
  if(!usable.length||usable.every(v=>v===0))return {min:-5,max:5,step:2.5};
  const lo=Math.min(0,...usable),hi=Math.max(0,...usable),span=hi-lo;
  const rough=span/5,power=10**Math.floor(Math.log10(rough));
  const step=[1,2,2.5,5,10].map(n=>n*power).find(n=>n>=rough);
  return {min:Math.floor((lo-span*.08)/step)*step,max:Math.ceil((hi+span*.08)/step)*step,step};
}
const labels={leading:['Führend','Stärker als SPY über 1M und 3M'],weakening:['Schwächer werdend','3M stärker, 1M schwächer als SPY'],improving:['Aufholend','1M stärker, 3M schwächer als SPY'],lagging:['Zurückbleibend','Schwächer als SPY über 1M und 3M']};
const directions={all:'Alle',rising:'Aufsteigend',falling:'Fallend',steady:'Unverändert',unknown:'Ohne Momentum'};

export function mapMarkup(points,domainPoints=points,filter='all',selected=null){
  const visible=filter==='all'?points:points.filter(p=>p.direction===filter);
  const W=1120,H=550,L=65,R=25,T=40,B=55,pw=W-L-R,ph=H-T-B;
  const xd=axisDomain(domainPoints.map(p=>p.x)),yd=axisDomain(domainPoints.map(p=>p.y));
  const sx=v=>L+(v-xd.min)/(xd.max-xd.min)*pw,sy=v=>T+(yd.max-v)/(yd.max-yd.min)*ph;
  const zx=sx(0),zy=sy(0);
  const rect=(key,x,y,w,h)=>`<rect class="map-quadrant ${key}" x="${x}" y="${y}" width="${Math.max(0,w)}" height="${Math.max(0,h)}"/>`;
  const qlabel=(key,x,y,anchor)=>`<text class="map-quadrant-label" x="${x}" y="${y}" text-anchor="${anchor}">${labels[key][0]} · ${visible.filter(p=>p.quadrant===key).length}<tspan class="map-quadrant-note" x="${x}" dy="16">${labels[key][1]}</tspan></text>`;
  const ticks=(d,vertical)=>{
    const out=[];
    for(let v=d.min,i=0;v<=d.max+d.step/100&&i<30;v+=d.step,i++){
      const n=Math.abs(v)<1e-9?0:v;
      out.push(vertical?`<line class="map-grid" x1="${L}" x2="${W-R}" y1="${sy(n)}" y2="${sy(n)}"/><text class="map-tick" x="${L-9}" y="${sy(n)+4}" text-anchor="end">${fmt(n,Number.isInteger(n)?0:1)}</text>`:`<line class="map-grid" x1="${sx(n)}" x2="${sx(n)}" y1="${T}" y2="${H-B}"/><text class="map-tick" x="${sx(n)}" y="${H-B+23}" text-anchor="middle">${fmt(n,Number.isInteger(n)?0:1)}</text>`);
    }
    return out.join('');
  };
  // Label a few isolated dots; hovering/focusing every dot reveals its full name.
  const labelCandidates=[...visible].sort((a,b)=>(b.score??-1)-(a.score??-1));
  const placed=[];const labelIds=new Set();
  for(const p of labelCandidates){
    const x=sx(p.x),y=sy(p.y);
    if(placed.length<4&&y>T+64&&y<H-B-54&&!placed.some(q=>Math.abs(q.x-x)<125&&Math.abs(q.y-y)<32)){
      placed.push({x,y});labelIds.add(p.id);
    }
  }
  const dots=visible.map(p=>{
    const x=sx(p.x),y=sy(p.y),right=x>W-160;
    const accessible=`${p.name} (${p.symbol}), 1M vs. SPY ${signed(p.x,' PP')}, 3M vs. SPY ${signed(p.y,' PP')}, ${p.momentum==null?'Momentum fehlt':signed(p.momentum,' Rangplätze in 5 Handelstagen')}. Gruppe in der Tabelle anzeigen.`;
    return `<g class="map-point ${p.direction}${p.id===selected?' selected':''}" data-map-id="${escape(p.id)}" tabindex="0" role="button" aria-label="${escape(accessible)}"><circle class="map-hit" cx="${x}" cy="${y}" r="12"/><circle class="map-dot" cx="${x}" cy="${y}" r="6"/>${labelIds.has(p.id)?`<text class="map-dot-label" x="${x+(right?-11:11)}" y="${y-9}" text-anchor="${right?'end':'start'}">${escape(p.symbol)}</text>`:''}</g>`;
  }).join('');
  return `<div class="map-filter" role="group" aria-label="Momentum-Map filtern">${Object.entries(directions).filter(([key])=>key==='all'||points.some(p=>p.direction===key)).map(([key,label])=>`<button type="button" data-map-filter="${key}" aria-pressed="${filter===key}"${filter===key?' class="selected"':''}>${key==='all'?'':`<i class="map-key ${key}" aria-hidden="true"></i>`}${label} <span>${key==='all'?points.length:points.filter(p=>p.direction===key).length}</span></button>`).join('')}</div><p class="map-axis-note">↑ 3M vs. SPY · Prozentpunkte</p><div class="map-scroll"><svg class="momentum-map-svg" viewBox="0 0 ${W} ${H}" role="group" aria-label="Momentum-Map: 1M gegen 3M Outperformance gegenüber SPY">${rect('weakening',L,T,zx-L,zy-T)}${rect('leading',zx,T,W-R-zx,zy-T)}${rect('lagging',L,zy,zx-L,H-B-zy)}${rect('improving',zx,zy,W-R-zx,H-B-zy)}${ticks(xd,false)}${ticks(yd,true)}<line class="map-zero" x1="${zx}" x2="${zx}" y1="${T}" y2="${H-B}"/><line class="map-zero" x1="${L}" x2="${W-R}" y1="${zy}" y2="${zy}"/>${qlabel('weakening',L+12,T+20,'start')}${qlabel('leading',W-R-12,T+20,'end')}${qlabel('lagging',L+12,H-B-34,'start')}${qlabel('improving',W-R-12,H-B-34,'end')}${dots}<text class="map-axis-title" x="${W-R}" y="${H-8}" text-anchor="end">1M vs. SPY · Prozentpunkte →</text></svg></div><p class="map-empty"${visible.length?' hidden':''}>Keine passenden Punkte für diesen Filter.</p><div class="map-tooltip" role="status" aria-live="polite">Punkt berühren oder mit Tab auswählen für Details. Klicken zeigt die Gruppe in der Tabelle.</div>`;
}

export function installMomentumMap(root,data,onSelect){
  let currentPoints=[],allPoints=[],filter='all',selected=null;
  function render(){root.innerHTML=mapMarkup(currentPoints,allPoints,filter,selected);}
  function show(point){
    const target=root.querySelector('.map-tooltip');
    if(!point||!target)return;
    target.innerHTML=`<strong>${escape(point.name)} · ${escape(point.symbol)}</strong><span>1M vs. SPY ${signed(point.x,' PP')} · 3M vs. SPY ${signed(point.y,' PP')} · RS-Score ${fmt(point.score)} · Momentum 5T ${signed(point.momentum,' Plätze')}</span>`;
  }
  function activate(id){selected=id;render();show(currentPoints.find(p=>p.id===id));onSelect(id);}
  root.addEventListener('click',event=>{
    const button=event.target.closest('[data-map-filter]');
    if(button){filter=button.dataset.mapFilter;render();return;}
    const dot=event.target.closest('[data-map-id]');if(dot)activate(dot.dataset.mapId);
  });
  root.addEventListener('keydown',event=>{const dot=event.target.closest('[data-map-id]');if(dot&&['Enter',' '].includes(event.key)){event.preventDefault();activate(dot.dataset.mapId);}});
  root.addEventListener('pointerover',event=>{const dot=event.target.closest('[data-map-id]');if(dot)show(currentPoints.find(p=>p.id===dot.dataset.mapId));});
  root.addEventListener('focusin',event=>{const dot=event.target.closest('[data-map-id]');if(dot)show(currentPoints.find(p=>p.id===dot.dataset.mapId));});
  return {update(groups,categoryGroups){currentPoints=mapPoints(data,groups);allPoints=mapPoints(data,categoryGroups);if(filter!=='all'&&!currentPoints.some(p=>p.direction===filter))filter='all';render();}};
}
