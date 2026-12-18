import {escape,fmt,signed,tone} from './dashboard-charts.mjs?v=20261125b';

export function rankedThemes(data,category='theme'){
  return Object.values(data.narrative_groups).filter(g=>g.category===category&&Number.isFinite(g.assessment?.rs_rank)&&Number.isFinite(g.assessment.rs_score))
    .sort((a,b)=>a.assessment.rs_rank-b.assessment.rs_rank);
}

export function leaderPoints(groups,mode,id){
  return groups.filter(g=>!id||id===g.id).flatMap(g=>{
    const point=(symbol,value,etf,name)=>({symbol,value,etf,name,group:g,rank:g.assessment.rs_rank});
    const stocks=mode==='etf'?[]:g.members.filter(m=>m.is_equity&&Number.isFinite(m.daily_pct)).map(m=>point(m.symbol,m.daily_pct,false,m.name));
    if(mode!=='stocks'&&Number.isFinite(g.daily_pct))stocks.push(point(g.primary,g.daily_pct,true));
    return stocks;
  }).sort((a,b)=>Number(a.etf)-Number(b.etf));
}

function markPoint(p,i,px,py){
  const title=escape(p.symbol+' · '+signed(p.value,' %')+' · '+p.group.name+' · #'+p.rank);
  const shape=p.etf?`<rect x="${px-5}" y="${py-5}" width="10" height="10" stroke="#fff"/>`:`<circle cx="${px}" cy="${py}" r="3.6"/>`;
  return `<g data-point="${i}" data-ticker="${escape(p.symbol)}" fill="${p.value>0?'#62ce93':p.value<0?'#ed7979':'#aaa'}" aria-label="${title}" fill-opacity="${p.etf?1:.64}">${shape}</g>`;
}

const pointPreview='<circle class="leader-preview-ring" r="10" visibility="hidden" aria-hidden="true"/><text class="leader-hover"/>';

export function bestPerformers(points){
  const sorted=[...points].sort((a,b)=>b.value-a.value||a.symbol.localeCompare(b.symbol,'de'));
  const unique=new Map();
  for(const point of sorted)if(!unique.has(point.symbol))unique.set(point.symbol,point);
  return [...unique.values()].slice(0,20);
}

export function focusedLeadersChart(points,zoom=1){
  if(!points.length)return '<p>Für dieses Thema fehlen Tageskurse.</p>';
  const width=690*zoom,height=515,left=56,right=width-24,top=20,bottom=474;
  const min=Math.min(...points.map(p=>p.value)),max=Math.max(...points.map(p=>p.value));
  const span=Math.max(1,max-min),rough=span/7,base=10**Math.floor(Math.log10(rough));
  const step=[1,2,2.5,5,10].map(n=>n*base).find(n=>n>=rough);
  const low=Math.floor((min-span*.06)/step)*step,high=Math.ceil((max+span*.06)/step)*step;
  const y=value=>bottom-(value-low)/(high-low)*(bottom-top);
  const zero=Math.max(top,Math.min(bottom,y(0))),middle=(left+right)/2;
  const grid=Array.from({length:Math.round((high-low)/step)+1},(_,i)=>{
    const value=low+i*step,py=y(value);
    return `<path class="leader-focus-grid" d="M${left} ${py}H${right}"/><text x="${left-7}" y="${py+4}" text-anchor="end">${fmt(Math.abs(value)<1e-8?0:value)} %</text>`;
  }).join('');
  const lanes=Array.from({length:Math.floor((right-left)/24)},(_,i)=>i).flatMap(i=>i?[i*12,-i*12]:[0]);
  const laneEnds=new Map(),positions=new Map();
  const sorted=[...points].sort((a,b)=>b.value-a.value||a.symbol.localeCompare(b.symbol,'de'));
  for(const point of sorted){
    const py=y(point.value);
    const lane=lanes.find(offset=>!laneEnds.has(offset)||py-laneEnds.get(offset)>=12)??0;
    laneEnds.set(lane,py);
    positions.set(point,{x:middle+lane,y:py});
  }
  const pointsMarkup=points.map((point,index)=>{
    const pos=positions.get(point);
    return markPoint(point,index,pos.x,pos.y);
  }).join('');
  const preferred=[...new Set([...bestPerformers(points).slice(0,2),sorted.at(-1),...(zoom>=1.5?sorted:[])])];
  const labels=[];
  for(const point of preferred){
    if(labels.length>=3+Math.floor((zoom-1)*18))break;
    const {x:cx,y:cy}=positions.get(point),rightSide=cx<right-125;
    const offsets=labels.length<3?[4,-12,20,-28,36]:[4];
    const py=offsets.map(offset=>cy+offset).find(y=>y>=top+12&&y<=bottom&&labels.every(label=>Math.abs(label.py-y)>=16));
    if(py===undefined)continue;
    labels.push({py,html:`<text class="leader-name" x="${cx+(rightSide?9:-9)}" y="${py}" text-anchor="${rightSide?'start':'end'}">${escape(point.symbol)} ${signed(point.value,' %')}</text>`});
  }
  return `<div class="map-scroll"><svg class="leader-chart leader-focus-chart" style="width:${zoom*100}%;min-width:${zoom*310}px" viewBox="0 0 ${width} ${height}" role="img" aria-label="Tagesrenditen im Thema ${escape(points[0].group.name)}">
    <g fill="#ccc" font-size="12">
      <rect x="${left}" y="${top}" width="${right-left}" height="${zero-top}" fill="#56c48c" opacity=".06"/>
      <rect x="${left}" y="${zero}" width="${right-left}" height="${bottom-zero}" fill="#ef7272" opacity=".06"/>
      ${grid}${zero>top&&zero<bottom?`<path d="M${left} ${zero}H${right}" stroke="#888"/>`:''}
      ${pointsMarkup}${labels.map(label=>label.html).join('')}${pointPreview}
    </g></svg></div>`;
}

export function leadersChart(points,count,zoom=1){
  const span=978*zoom, right=70+span, mid=70+span/2;
  if(!points.length)return '<p>Für diese Auswahl fehlen Tageskurse.</p>';
  const magnitude=Math.max(5,...points.map(p=>Math.abs(p.value)));
  const step=Math.ceil(magnitude/4),x=r=>right-(r-1)*span/Math.max(1,count-1),y=v=>242-v*48/step;
  const quadrant=(strong,up)=>{
    const n=points.filter(p=>(p.rank<=count/2)===strong&&(up?p.value>0:p.value<0)).length;
    return `<text x="${strong?right+6:66}" y="${up?33:462}" text-anchor="${strong?'end':'start'}">${strong?'Starke':'Schwache'} Themen · ${up?'↑':'↓'} ${n}</text>`;
  };
  const labels=[];
  const dots=points.map((p,i)=>markPoint(p,i,x(p.rank),y(p.value)));
  const sorted=[...new Map(points.map(p=>[p.symbol,p])).values()].sort((a,b)=>b.value-a.value);
  const priority=new Set([...sorted.slice(0,2),sorted.at(-1)]);
  const rest=sorted.filter(p=>!priority.has(p)).sort((a,b)=>Math.abs(b.value)-Math.abs(a.value));
  for(const p of [...priority,...rest]){
    if(labels.length>=3+Math.floor((zoom-1)*18))break;
    const px=x(p.rank),left=px>right-135,tx=left?px-135:px+9;
    let py=y(p.value);
    const overlaps=()=>labels.some(l=>Math.abs(l.tx-tx)<144&&Math.abs(l.py-py)<18);
    if(!priority.has(p)&&overlaps())continue;
    while(overlaps())py+=18;
    labels.push({tx,py,html:`<text class="leader-name" x="${left?px-9:tx}" y="${py+4}" text-anchor="${left?'end':'start'}">${escape(p.symbol)} ${signed(p.value,' %')}</text>`});
  }
  return `<div class="map-scroll"><svg class="leader-chart" style="width:${(span+102)/10.8}%;min-width:${(span+102)*780/1080}px" viewBox="0 0 ${span+102} 515" aria-label="Tagesrendite nach Themenrang"><g fill="#ccc" font-size="12">
  <rect x="57" y="12" width="${span+26}" height="230" fill="#56c48c" opacity=".06"/><rect x="57" y="242" width="${span+26}" height="230" fill="#ef7272" opacity=".06"/>
  <rect x="57" y="12" width="${span/2+13}" height="460" fill="#fff" opacity=".025"/>
  <path d="M${mid} 12V472 M57 242H${right+13}" stroke="#888"/>
  ${Array.from({length:9},(_,i)=>`<path d="M57 ${50+i*48}h${span+26}" stroke="#ffffff16"/><text x="50" y="${54+i*48}" text-anchor="end">${(4-i)*step}%</text>`).join('')}
  ${[true,false].flatMap(a=>[true,false].map(b=>quadrant(a,b))).join('')}
  ${Array.from({length:count},(_,i)=>i===0||i===count-1||((i+1)%5===0&&i<count-3)?`<text x="${x(i+1)}" y="493" text-anchor="middle">#${i+1}</text>`:'').join('')}
  ${dots.join('')}${labels.map(l=>l.html).join('')}${pointPreview}</g></svg></div>`;
}

export function installLeaders(data){
  const groups=rankedThemes(data),panel=document.getElementById('leaders');
  const sectors=rankedThemes(data,'sector'),byId=new Map([...groups,...sectors].map(g=>[g.id,g]));
  const options=rows=>rows.map(g=>`<option value="${escape(g.id)}">#${fmt(g.assessment.rs_rank,Number.isInteger(g.assessment.rs_rank)?0:1)} · ${escape(g.name)} (${escape(g.primary)})</option>`).join('');
  const ranking=(title,rows)=>`<section class="card table-scroll"><h3>${title}</h3><table><thead><tr><th>#</th><th>Thema · ETF</th><th>RS</th><th>Trend 5T</th><th>Rang vor 5T</th></tr></thead><tbody>${rows.map(g=>{
    const a=g.assessment,m=a.momentum_places;
    return `<tr><td>${a.rs_rank}</td><td><button class="theme-toggle" data-leader="${escape(g.id)}">${escape(g.name)} · ${escape(g.primary)}</button></td><td>${fmt(a.rs_score,2)}</td><td style="color:${m>0?'#62ce93':m<0?'#ed7979':'inherit'}">${m==null?'—':m>0?'↑ Steigend':m<0?'↓ Fallend':'Stabil'}</td><td>${a.previous_rs_rank??'—'}</td></tr>`;
  }).join('')}</tbody></table></section>`;
  panel.innerHTML=`<article class="card"><h2 id="leaderHeading">Tagesrendite nach Themenrang · EOD</h2>
  <div class="leader-controls"><select aria-label="Wertpapiere"><option value="all">Aktien und ETFs</option><option value="stocks">Nur Aktien</option><option value="etf">Nur ETFs</option></select>
  <select aria-label="Thema oder Sektor"><option value="">Alle Themen mit RS-Rang</option><optgroup label="Themen">${options(groups)}</optgroup><optgroup label="US-Sektoren">${options(sectors)}</optgroup></select></div>
  <div class="leader-controls"><button data-zoom="-1" aria-label="Rauszoomen">−</button><output></output><button data-zoom="1" aria-label="Reinzoomen">+</button><button data-zoom="0">Zurücksetzen</button></div>
  <p class="small" id="leaderCount"></p><div id="leaderLayout"><div><div id="leaderPlot"></div><p id="leaderInfo" role="status"></p></div><aside class="leader-top-performers" id="leaderTopPerformers" aria-label="Top 20 nach Tagesrendite" hidden></aside></div></article>
  <div class="leader-ranks">${ranking('Top 10 · Relative Stärke',groups.slice(0,10))}${ranking('Bottom 5',groups.slice(-5))}</div>`;
  const [mode,theme]=panel.querySelectorAll('select'),plot=panel.querySelector('#leaderPlot'),info=panel.querySelector('#leaderInfo');
  const performers=panel.querySelector('#leaderTopPerformers'),layout=panel.querySelector('#leaderLayout');
  let zoom=1,frame=0,target=1;
  let points=[],pointerPoint=null,focusedPoint=null,infoHint='';

  function showPreview(){
    const index=pointerPoint??focusedPoint;
    const point=points[index],marker=point?plot.querySelector(`[data-point="${index}"]`):null;
    const ring=plot.querySelector('.leader-preview-ring'),label=plot.querySelector('.leader-hover');
    if(!ring||!label)return;
    if(!marker){
      ring.setAttribute('visibility','hidden');
      label.textContent='';
      info.textContent=infoHint;
      return;
    }
    const shape=marker.firstElementChild,box=shape.getBBox();
    const x=box.x+box.width/2,y=box.y+box.height/2;
    const left=x>shape.ownerSVGElement.viewBox.baseVal.width-160;
    ring.setAttribute('cx',x);
    ring.setAttribute('cy',y);
    ring.setAttribute('visibility','visible');
    label.setAttribute('x',x+(left?-13:13));
    label.setAttribute('y',y+4);
    label.setAttribute('text-anchor',left?'end':'start');
    label.textContent=point.symbol+' '+signed(point.value,' %');
    info.textContent=`${point.symbol} · ${signed(point.value,' %')} · #${point.rank} ${point.group.name} (${point.group.primary})`;
  }

  function bindPointerPreview(container,attribute){
    const selector=`[${attribute}]`;
    const enter=event=>{
      const item=event.target.closest(selector);
      if(!item||item.contains(event.relatedTarget))return;
      pointerPoint=Number(item.getAttribute(attribute));
      showPreview();
    };
    container.addEventListener('pointerover',enter);
    container.addEventListener('pointerout',event=>{
      const item=event.target.closest(selector);
      if(!item||item.contains(event.relatedTarget))return;
      pointerPoint=null;
      showPreview();
    });
    if(container===plot)container.addEventListener('click',enter);
  }
  bindPointerPreview(plot,'data-point');
  bindPointerPreview(performers,'data-leader-performer');
  performers.addEventListener('focusin',event=>{
    const row=event.target.closest('[data-leader-performer]');
    if(!row)return;
    focusedPoint=Number(row.dataset.leaderPerformer);
    showPreview();
  });
  performers.addEventListener('focusout',event=>{
    const row=event.target.closest('[data-leader-performer]');
    if(!row||row.contains(event.relatedTarget))return;
    focusedPoint=null;
    showPreview();
  });
  function scale(value,anchor){
    const old=plot.querySelector('.map-scroll');
    if(!old)return;
    const at=anchor??old.clientWidth/2;
    const fraction=(old.scrollLeft+at)/old.scrollWidth;
    zoom=target=Math.max(1,Math.min(16,value));
    draw();
    const next=plot.querySelector('.map-scroll');
    next.scrollLeft=zoom===1?0:fraction*next.scrollWidth-at;
  }
  plot.addEventListener('wheel',event=>{
    if(event.ctrlKey||event.metaKey||!event.deltaY||Math.abs(event.deltaX)>Math.abs(event.deltaY))return;
    const area=plot.querySelector('.map-scroll');
    if(!area)return;
    const delta=event.deltaY*(event.deltaMode===1?16:event.deltaMode===2?400:1);
    const next=Math.max(1,Math.min(16,target*Math.exp(-delta*.002)));
    if(next===target)return;
    event.preventDefault();
    target=next;
    const anchor=event.clientX-area.getBoundingClientRect().left;
    cancelAnimationFrame(frame);
    frame=requestAnimationFrame(()=>scale(target,anchor));
  },{passive:false});
  function draw(){
    panel.querySelector('output').textContent=Number(zoom.toFixed(2)).toLocaleString('de-DE')+'×';
    panel.querySelector('[data-zoom="-1"]').disabled=zoom===1;
    panel.querySelector('[data-zoom="1"]').disabled=zoom===16;
    const group=byId.get(theme.value);
    points=leaderPoints(group?[group]:groups,mode.value);
    pointerPoint=focusedPoint=null;
    panel.querySelector('#leaderHeading').textContent=group?`Tagesrenditen · ${group.name} (${group.primary})`:'Tagesrendite nach Themenrang · EOD';
    const counts=`● ${points.filter(p=>!p.etf).length} Aktienpositionen · ■ ${points.filter(p=>p.etf).length} ETFs`;
    panel.querySelector('#leaderCount').textContent=group?`${counts} · Ausschnitt an die Tagesrenditen angepasst`
      :`${counts} · Themen-RS von schwach nach stark · Rang 1 rechts · Mehrfachzugehörigkeit je Thema gezählt`;
    plot.innerHTML=group?focusedLeadersChart(points,zoom):leadersChart(points,groups.length,zoom);
    layout.classList.toggle('leader-focus-layout',Boolean(group));
    performers.hidden=!group;
    if(group){
      const top=bestPerformers(points);
      performers.innerHTML=`<h3>Top 20 nach Tagesrendite</h3>${top.length?`<table><thead><tr><th scope="col">#</th><th scope="col">Wert</th><th scope="col">1T</th></tr></thead><tbody>${top.map((p,i)=>
        `<tr data-leader-performer="${points.indexOf(p)}" tabindex="0"><td>${i+1}</td><td><strong>${escape(p.symbol)}</strong>${p.etf?'<small>ETF</small>':p.name&&p.name!==p.symbol?`<small>${escape(p.name)}</small>`:''}</td><td class="${tone(p.value)}">${signed(p.value,' %')}</td></tr>`).join('')}</tbody></table>`:'<p class="small">Keine Tagesrenditen für diese Auswahl.</p>'}`;
    }
    infoHint=group?'Punkt oder Wert in der Top-20-Liste berühren.':'Punkt berühren für Details. Thema in der Rangliste wählen, um die Grafik zu filtern.';
    info.textContent=infoHint;
  }
  function drawSelection(){
    cancelAnimationFrame(frame);
    zoom=target=1;
    draw();
  }
  panel.onchange=drawSelection;
  panel.onclick=e=>{
    const control=e.target.closest('[data-zoom]');
    if(control){
      cancelAnimationFrame(frame);
      const delta=Number(control.dataset.zoom);
      scale(delta?zoom*1.5**delta:1);
      return;
    }
    const button=e.target.closest('[data-leader]');
    if(button){theme.value=button.dataset.leader;drawSelection();panel.scrollIntoView({block:'start'});}
  };
  const tabs=document.querySelectorAll('[data-rs-view]');
  tabs.forEach(b=>b.onclick=()=>{
    panel.hidden=b.dataset.rsView!=='leaders';
    document.getElementById('bubbles').hidden=!panel.hidden;
    tabs.forEach(t=>{t.classList.toggle('selected',t===b);t.setAttribute('aria-pressed',String(t===b));});
    if(!panel.hidden)draw();
  });
}
