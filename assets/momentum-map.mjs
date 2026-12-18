import {fmt,signed,escape} from './dashboard-charts.mjs?v=20261125b';

const finite=v=>typeof v==='number'&&Number.isFinite(v);
const benchmarks=['SPY','QQQ','RSP'];
const difference=(own,index)=>finite(own)&&finite(index)?own-index:null;
export function quadrant(x,y){return y>=0?(x>=0?'leading':'weakening'):(x>=0?'improving':'lagging');}
export function direction(value){return !finite(value)?'unknown':value>0?'rising':value<0?'falling':'steady';}
export function mapPoints(data,groups,benchmark='SPY'){
  const index=data.products[benchmark];
  return groups.flatMap(g=>{
    const p=data.products[g.primary],a=data.narrative_groups?.[g.id]?.assessment;
    const relative=period=>benchmark==='SPY'?p?.outperformance_spy_pp?.[period]
      :difference(p?.returns_pct?.[period],index?.returns_pct?.[period]);
    const x=relative('1m'),y=relative('3m');
    const history=benchmark==='SPY'?p?.map_history:p?.map_returns?.map((own,i)=>{
      const peer=index?.map_returns?.[i];
      return peer?.date===own.date?{date:own.date,x:difference(own.x,peer.x),y:difference(own.y,peer.y)}
        :{date:own.date,x:null,y:null};
    });
    const validTrail=data.meta?.map_lookback_sessions===5&&Array.isArray(history)&&history.length===6&&
      history.every((point,i)=>finite(point.x)&&finite(point.y)&&/^\d{4}-\d{2}-\d{2}$/.test(point.date)&&(!i||point.date>history[i-1].date))&&
      history[0].date===data.meta.map_comparison_date&&history.at(-1).date===data.meta.as_of_date&&
      Math.abs(history.at(-1).x-x)<1e-6&&Math.abs(history.at(-1).y-y)<1e-6;
    return finite(x)&&finite(y)?[{id:g.id,name:g.name,symbol:g.primary,x,y,quadrant:quadrant(x,y),
      direction:direction(a?.momentum_places),momentum:a?.momentum_places??null,score:a?.rs_score??null,trail:validTrail?history:[]}]:[];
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
const labels={
  leading:['Outperformer',b=>`Stärker als ${b} über 1M und 3M`],
  weakening:['Fallend',b=>`3M stärker, 1M schwächer als ${b}`],
  improving:['Aufsteigend',b=>`1M stärker, 3M schwächer als ${b}`],
  lagging:['Underperformer',b=>`Schwächer als ${b} über 1M und 3M`],
};
const directions={all:'Alle',rising:'Aufsteigend',falling:'Fallend',steady:'Unverändert',unknown:'Ohne Momentum'};

export function biggestMoves(points){
  return points.filter(p=>finite(p.momentum)&&p.momentum!==0)
    .sort((a,b)=>Math.abs(b.momentum)-Math.abs(a.momentum)||a.name.localeCompare(b.name,'de')).slice(0,5);
}

function updates(points,active,hidden){
  const ranking=(title,sign)=>{
    const moves=biggestMoves(points.filter(p=>sign*p.momentum>0));
    const items=moves.map(p=>`<button data-mover="${escape(p.id)}" aria-pressed="${p===active}"><span>${escape(p.name)}</span><strong style="color:var(--${sign>0?'green':'red'})">${signed(p.momentum,' Pl.')}</strong></button>`).join('');
    return `<section><h4>${title}</h4>${items||'<small>Keine Treffer in dieser Auswahl.</small>'}</section>`;
  };
  return `<div class="map-actions">
    <button type="button" data-hide-all>Alle ausblenden</button>
    <button type="button" data-restore-all>Alle einblenden</button>
    ${active?`<button data-reset-map>Markierung aufheben</button><button data-hide-map="${escape(active.id)}">${escape(active.symbol)} ausblenden</button>`:''}
    ${hidden.length<=3?hidden.map(p=>`<button data-restore-map="${escape(p.id)}">+ ${escape(p.symbol)} einblenden</button>`).join(''):`<span>${hidden.length} ausgeblendet · Auswahl in der Tabelle ändern</span>`}
  </div><section class="map-updates"><h3>Update · RS-Rangänderungen <small>5 Handelstage</small></h3>
  <div>${ranking('Top 5 Aufsteiger',1)}${ranking('Top 5 Absteiger',-1)}</div></section>`;
}

function placeLabels(points, visible, sx, sy, {left,right,top,bottom}){
  const placed=new Map();
  const bubbles=visible.map(point=>({left:sx(point.x)-8,right:sx(point.x)+8,top:sy(point.y)-8,bottom:sy(point.y)+8}));
  const reserved=[
    {left,right:left+220,top,bottom:top+40},
    {left:right-220,right,top,bottom:top+40},
    {left,right:left+220,top:bottom-48,bottom:bottom-12},
    {left:right-220,right,top:bottom-48,bottom:bottom-12},
  ];
  const occupied=[...bubbles,...reserved];
  const overlaps=(a,b)=>a.left<b.right&&a.right>b.left&&a.top<b.bottom&&a.bottom>b.top;
  for(const point of points){
    const cx=sx(point.x),cy=sy(point.y);
    const width=point.symbol.length*7+6;
    const options=[
      [cx+11,cy-7,'start'],[cx-11,cy-7,'end'],
      [cx,cy-12,'middle'],[cx,cy+21,'middle'],
      [cx+11,cy+15,'start'],[cx-11,cy+15,'end'],
    ];
    for(const [x,y,anchor] of options){
      const start=x-(anchor==='end'?width:anchor==='middle'?width/2:0);
      const box={left:start-2,right:start+width+2,top:y-12,bottom:y+4};
      if(box.left<left||box.right>right||box.top<top||box.bottom>bottom||occupied.some(other=>overlaps(box,other)))continue;
      placed.set(point.id,{x,y,anchor});
      occupied.push(box);
      break;
    }
  }
  return placed;
}

const tickerOrders={
  ticker:'Ticker A–Z',
  'score-desc':'RS-Score absteigend',
  'score-asc':'RS-Score aufsteigend',
  'momentum-desc':'RS-Momentum (5T) absteigend',
  'momentum-asc':'RS-Momentum (5T) aufsteigend',
};

function tickerList(points,selected,order){
  if(!points.length)return '';
  const [metric,direction]=order.split('-');
  const alphabetical=(a,b)=>a.symbol.localeCompare(b.symbol,'de');
  const entries=[...points].sort((a,b)=>{
    if(metric==='ticker')return alphabetical(a,b);
    const av=a[metric],bv=b[metric];
    if(!finite(av))return finite(bv)?1:alphabetical(a,b);
    if(!finite(bv))return -1;
    return (direction==='asc'?av-bv:bv-av)||alphabetical(a,b);
  });
  const options=Object.entries(tickerOrders).map(([key,label])=>
    `<option value="${key}"${key===order?' selected':''}>${label}</option>`).join('');
  const displayValue=p=>{
    if(metric==='ticker')return '';
    const value=p[metric];
    const text=finite(value)?(metric==='score'?fmt(value):signed(value,' Pl.')):'–';
    return `<span class="map-ticker-value">${text}</span>`;
  };
  return `<section class="map-ticker-list" aria-label="Ticker der Auswahl">
    <div class="map-ticker-heading"><h3>Ticker der Auswahl <small>${entries.length}</small></h3><label>Sortieren <select data-map-order>${options}</select></label></div>
    <ul>${entries.map(p=>
      `<li><button type="button" data-map-entry="${escape(p.id)}"${p.id===selected?' aria-current="true"':''}><strong>${escape(p.symbol)}</strong> <span>${escape(p.name)}</span>${displayValue(p)}</button></li>`
    ).join('')}</ul></section>`;
}

export function mapMarkup(points,domainPoints=points,filter='all',selected=null,showTrails=true,hidden=[],scopeFiltered=false,listOrder='ticker',benchmark='SPY'){
  if(!benchmarks.includes(benchmark))benchmark='SPY';
  const visible=filter==='all'?points:points.filter(p=>p.direction===filter);
  const W=1120,H=550,L=65,R=25,T=40,B=55,pw=W-L-R,ph=H-T-B;
  const coordinates=domainPoints.flatMap(p=>[p,...(p.trail??[])]);
  const xd=axisDomain(coordinates.map(p=>p.x)),yd=axisDomain(coordinates.map(p=>p.y));
  const sx=v=>L+(v-xd.min)/(xd.max-xd.min)*pw,sy=v=>T+(yd.max-v)/(yd.max-yd.min)*ph;
  const zx=sx(0),zy=sy(0);
  const rect=(key,x,y,w,h)=>`<rect class="map-quadrant ${key}" x="${x}" y="${y}" width="${Math.max(0,w)}" height="${Math.max(0,h)}"/>`;
  const qlabel=(key,x,y,anchor)=>`<text class="map-quadrant-label" x="${x}" y="${y}" text-anchor="${anchor}">${labels[key][0]} · ${visible.filter(p=>p.quadrant===key).length}<tspan class="map-quadrant-note" x="${x}" dy="16">${labels[key][1](benchmark)}</tspan></text>`;
  const ticks=(d,vertical)=>{
    const out=[];
    for(let v=d.min,i=0;v<=d.max+d.step/100&&i<30;v+=d.step,i++){
      const n=Math.abs(v)<1e-9?0:v;
      out.push(vertical?`<line class="map-grid" x1="${L}" x2="${W-R}" y1="${sy(n)}" y2="${sy(n)}"/><text class="map-tick" x="${L-9}" y="${sy(n)+4}" text-anchor="end">${fmt(n,Number.isInteger(n)?0:1)}</text>`:`<line class="map-grid" x1="${sx(n)}" x2="${sx(n)}" y1="${T}" y2="${H-B}"/><text class="map-tick" x="${sx(n)}" y="${H-B+23}" text-anchor="middle">${fmt(n,Number.isInteger(n)?0:1)}</text>`);
    }
    return out.join('');
  };
  const movement=p=>p.trail?.length>=2?Math.hypot(sx(p.x)-sx(p.trail[0].x),sy(p.y)-sy(p.trail[0].y)):0;
  const featured=new Set([...visible].filter(p=>movement(p)>=18).sort((a,b)=>movement(b)-movement(a)||a.id.localeCompare(b.id)).slice(0,6).map(p=>p.id));
  const trailMarkup=p=>{
    if(!showTrails||movement(p)<18)return '';
    const from=p.trail[0],x=sx(p.x),y=sy(p.y),fx=sx(from.x),fy=sy(from.y),length=movement(p),dx=(x-fx)/length,dy=(y-fy)/length;
    const color=Object.hasOwn(directions,p.direction)?p.direction:'unknown';
    return `<g class="map-trail${featured.has(p.id)?' featured':''}" aria-hidden="true"><circle class="map-trail-origin" cx="${fx}" cy="${fy}" r="3"/><line x1="${fx+dx*3}" y1="${fy+dy*3}" x2="${x-dx*9}" y2="${y-dy*9}" marker-end="url(#map-arrow-${color})"/></g>`;
  };
  // Keep the largest moves visible; hover, focus and selection reveal other arrows.
  const active=visible.find(p=>p.id===selected);
  const filtered=scopeFiltered||filter!=='all'||hidden.length>0||points.length<domainPoints.length;
  const listed=filtered?visible:active?[active]:[];
  const labelOrder=[...listed].sort((a,b)=>Number(b===active)-Number(a===active)||a.symbol.localeCompare(b.symbol,'de'));
  const placed=placeLabels(labelOrder,visible,sx,sy,{left:L,right:W-R,top:T,bottom:H-B});
  const dots=[...visible].sort((a,b)=>Number(a===active)-Number(b===active)).map(p=>{
    const x=sx(p.x),y=sy(p.y),right=x>W-160;
    const label=placed.get(p.id);
    const previous=p.trail?.[0];
    const accessible=`${p.name} (${p.symbol}), 1M ggü. ${benchmark} ${signed(p.x,' PP')}, 3M ggü. ${benchmark} ${signed(p.y,' PP')}, ${p.momentum==null?'Momentum fehlt':signed(p.momentum,' Rangplätze in 5 Handelstagen')}.${previous?` Seit ${previous.date}: 1M ${signed(p.x-previous.x,' PP')}, 3M ${signed(p.y-previous.y,' PP')}.`:''} Gruppe in der Tabelle anzeigen.`;
    return `<g class="map-point ${p.direction}${p.id===selected?' selected':''}" data-map-id="${escape(p.id)}" data-ticker="${escape(p.symbol)}" tabindex="0" role="button" aria-label="${escape(accessible)}">${trailMarkup(p)}<circle class="map-hit" cx="${x}" cy="${y}" r="12"/><circle class="map-dot" cx="${x}" cy="${y}" r="6"/><circle class="map-preview-ring" cx="${x}" cy="${y}" r="10" aria-hidden="true"/><text class="map-dot-label${label?' map-label-visible':''}" aria-hidden="true" x="${label?.x??x+(right?-11:11)}" y="${label?.y??y-9}" text-anchor="${label?.anchor??(right?'end':'start')}">${escape(p.symbol)}</text></g>`;
  }).join('');
  const markers=['rising','falling','steady','unknown'].map(color=>`<marker id="map-arrow-${color}" viewBox="0 -4 9 8" refX="8" refY="0" markerWidth="8" markerHeight="8" orient="auto" markerUnits="userSpaceOnUse"><path class="map-arrow-head ${color}" d="M0 -3.5L8 0L0 3.5Z"/></marker>`).join('');
  const benchmarkControls=`<div class="map-filter map-benchmark" role="group" aria-label="Vergleichs-ETF">
    <span class="map-filter-caption">Vergleichs-ETF</span>
    ${benchmarks.map(symbol=>`<button type="button" data-map-benchmark="${symbol}" aria-pressed="${symbol===benchmark}"${symbol===benchmark?' class="selected"':''}>${symbol}</button>`).join('')}
  </div>`;
  return `${benchmarkControls}<div class="map-filter" role="group" aria-label="Nach Rangbewegung filtern"><span class="map-filter-caption">Rangbewegung · 5T</span>${Object.entries(directions).filter(([key])=>key==='all'||points.some(p=>p.direction===key)).map(([key,label])=>`<button type="button" data-map-filter="${key}" aria-pressed="${filter===key}"${filter===key?' class="selected"':''}>${key==='all'?'':`<i class="map-key ${key}" aria-hidden="true"></i>`}${label} <span>${key==='all'?points.length:points.filter(p=>p.direction===key).length}</span></button>`).join('')}<label class="map-trail-toggle"><input type="checkbox" data-map-trails${showTrails?' checked':''}> Pfeile · 5T</label></div><p class="map-axis-note">↑ 3M ggü. ${benchmark} · Prozentpunkte</p><div class="map-scroll"><svg class="momentum-map-svg${filtered?' map-filtered':''}" viewBox="0 0 ${W} ${H}" role="group" aria-label="Momentum-Map: 1M gegen 3M Renditedifferenz gegenüber ${benchmark}"><defs>${markers}</defs>${rect('weakening',L,T,zx-L,zy-T)}${rect('leading',zx,T,W-R-zx,zy-T)}${rect('lagging',L,zy,zx-L,H-B-zy)}${rect('improving',zx,zy,W-R-zx,H-B-zy)}${ticks(xd,false)}${ticks(yd,true)}<line class="map-zero" x1="${zx}" x2="${zx}" y1="${T}" y2="${H-B}"/><line class="map-zero" x1="${L}" x2="${W-R}" y1="${zy}" y2="${zy}"/>${qlabel('weakening',L+12,T+20,'start')}${qlabel('leading',W-R-12,T+20,'end')}${qlabel('lagging',L+12,H-B-34,'start')}${qlabel('improving',W-R-12,H-B-34,'end')}${dots}<text class="map-axis-title" x="${W-R}" y="${H-8}" text-anchor="end">1M ggü. ${benchmark} · Prozentpunkte →</text></svg></div><p class="map-empty"${visible.length?' hidden':''}>Keine passenden Punkte für diesen Filter.</p><div class="map-tooltip" role="status" aria-live="polite">Punkt berühren oder mit Tab auswählen für Details. Klicken zeigt die Gruppe in der Tabelle.</div>${tickerList(listed,selected,listOrder)}${updates(visible,active,hidden)}`;
}

export function installMomentumMap(root,data,onSelect,onHidden=()=>{}){
  let groups=[],categoryGroups=[],benchmark='SPY';
  let currentPoints=[],allPoints=[],filter='all',selected=null,showTrails=true,scopeFiltered=false;
  let listOrder='ticker', hoveredEntry=null, focusedEntry=null, previewDot=null;
  const excluded=new Set();
  function refreshPoints(){
    currentPoints=mapPoints(data,groups,benchmark);
    allPoints=mapPoints(data,categoryGroups,benchmark);
    render();
  }
  function render(){
    onHidden(excluded);
    const points=currentPoints.filter(p=>!excluded.has(p.id));
    if(!points.some(p=>p.direction===filter))filter='all';
    if(!points.some(p=>p.id===selected&&(filter==='all'||filter===p.direction)))selected=null;
    hoveredEntry=focusedEntry=previewDot=null;
    root.innerHTML=mapMarkup(points,allPoints,filter,selected,showTrails,allPoints.filter(p=>excluded.has(p.id)),scopeFiltered||excluded.size>0,listOrder,benchmark);
  }
  function select(id,enabled=selected!==id){
    if(!enabled){if(selected===id)selected=null;}
    else{
      excluded.delete(id);
      if(!currentPoints.some(p=>p.id===id&&p.direction===filter))filter='all';
      selected=id;
    }
    render();
  }
  function clear(){const target=root.querySelector('.map-tooltip');if(target)target.textContent='Punkt berühren oder mit Tab auswählen für Details. Klicken zeigt die Gruppe in der Tabelle.';}
  function show(point){
    const target=root.querySelector('.map-tooltip');
    if(!point||!target)return;
    const previous=point.trail?.[0];
    target.innerHTML=`<strong>${escape(point.name)} · ${escape(point.symbol)}</strong><span>1M ggü. ${benchmark} ${signed(point.x,' PP')} · 3M ggü. ${benchmark} ${signed(point.y,' PP')} · RS-Score ${fmt(point.score)} · Momentum 5T ${signed(point.momentum,' Plätze')}</span>${previous?`<span>Bewegung seit ${escape(previous.date)}: 1M ${signed(point.x-previous.x,' PP')} · 3M ${signed(point.y-previous.y,' PP')}</span>`:''}`;
  }
  function activate(id){select(id,true);onSelect(id);}
  root.addEventListener('click',event=>{
    const control=event.target.closest('button')?.dataset;
    if(control){
      if(benchmarks.includes(control.mapBenchmark)){
        benchmark=control.mapBenchmark;
        refreshPoints();
        root.querySelector(`[data-map-benchmark="${benchmark}"]`)?.focus({preventScroll:true});
        return;
      }
      if(control.mapEntry)return activate(control.mapEntry);
      if(control.mover)return select(control.mover);
      if(control.hideMap){excluded.add(control.hideMap);return render();}
      if(control.restoreMap){excluded.delete(control.restoreMap);return render();}
      if('hideAll' in control){data.groups.forEach(g=>excluded.add(g.id));return render();}
      if('restoreAll' in control){excluded.clear();filter='all';return render();}
      if('resetMap' in control){selected=null;return render();}
    }
    const button=event.target.closest('[data-map-filter]');
    if(button){filter=button.dataset.mapFilter;render();return;}
    const dot=event.target.closest('[data-map-id]');if(dot)activate(dot.dataset.mapId);
  });
  root.addEventListener('keydown',event=>{const dot=event.target.closest('[data-map-id]');if(dot&&['Enter',' '].includes(event.key)){event.preventDefault();activate(dot.dataset.mapId);}});
  root.addEventListener('change',event=>{
    const dropdown=event.target.closest('[data-map-order]');
    if(dropdown&&Object.hasOwn(tickerOrders,dropdown.value)){
      listOrder=dropdown.value;
      render();
      root.querySelector('[data-map-order]')?.focus({preventScroll:true});
      return;
    }
    const checkbox=event.target.closest('[data-map-trails]');
    if(checkbox){showTrails=checkbox.checked;render();root.querySelector('[data-map-trails]')?.focus({preventScroll:true});}
  });
  function previewEntry(){
    const id=hoveredEntry??focusedEntry;
    const dot=id?root.querySelector(`[data-map-id="${CSS.escape(id)}"]`):null;
    if(dot===previewDot)return;
    previewDot?.classList.remove('list-highlight');
    dot?.classList.add('list-highlight');
    previewDot=dot;
  }
  root.addEventListener('pointerover',event=>{
    const entry=event.target.closest('[data-map-entry]');
    if(entry&&event.pointerType!=='touch'){hoveredEntry=entry.dataset.mapEntry;previewEntry();}
  });
  root.addEventListener('pointerout',event=>{
    const entry=event.target.closest('[data-map-entry]');
    if(entry&&hoveredEntry===entry.dataset.mapEntry&&!entry.contains(event.relatedTarget)){
      hoveredEntry=null;
      previewEntry();
    }
  });
  root.addEventListener('focusin',event=>{
    const entry=event.target.closest('[data-map-entry]');
    if(entry){focusedEntry=entry.dataset.mapEntry;previewEntry();}
  });
  root.addEventListener('focusout',event=>{
    const entry=event.target.closest('[data-map-entry]');
    if(entry&&focusedEntry===entry.dataset.mapEntry&&!entry.contains(event.relatedTarget)){
      focusedEntry=null;
      previewEntry();
    }
  });
  root.addEventListener('pointerover',event=>{const dot=event.target.closest('[data-map-id]');if(dot)show(currentPoints.find(p=>p.id===dot.dataset.mapId));});
  root.addEventListener('pointerout',event=>{const dot=event.target.closest('[data-map-id]');if(dot&&!dot.contains(event.relatedTarget))clear();});
  root.addEventListener('focusin',event=>{const dot=event.target.closest('[data-map-id]');if(dot)show(currentPoints.find(p=>p.id===dot.dataset.mapId));});
  root.addEventListener('focusout',event=>{const dot=event.target.closest('[data-map-id]');if(dot&&!dot.contains(event.relatedTarget))clear();});
  return {
    select,
    toggle(id){if(excluded.has(id))excluded.delete(id);else excluded.add(id);render();},
    update(nextGroups,nextCategoryGroups,filtered=false){
      groups=nextGroups;
      categoryGroups=nextCategoryGroups;
      scopeFiltered=filtered;
      refreshPoints();
    },
  };
}
