import {escape,fmt,signed} from './dashboard-charts.mjs?v=20261125b';

export function rankedThemes(data){
  return Object.values(data.narrative_groups).filter(g=>g.category==='theme'&&Number.isFinite(g.assessment?.rs_rank)&&Number.isFinite(g.assessment.rs_score))
    .sort((a,b)=>a.assessment.rs_rank-b.assessment.rs_rank);
}

export function leaderPoints(groups,mode,id){
  return groups.filter(g=>!id||id===g.id).flatMap(g=>{
    const point=(symbol,value,etf)=>({symbol,value,etf,group:g,rank:g.assessment.rs_rank});
    const stocks=mode==='etf'?[]:g.members.filter(m=>m.is_equity&&Number.isFinite(m.daily_pct)).map(m=>point(m.symbol,m.daily_pct,false));
    if(mode!=='stocks'&&Number.isFinite(g.daily_pct))stocks.push(point(g.primary,g.daily_pct,true));
    return stocks;
  }).sort((a,b)=>Number(a.etf)-Number(b.etf));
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
  const dots=points.map((p,i)=>{
    const title=escape(p.symbol+' · '+signed(p.value,' %')+' · '+p.group.name+' · #'+p.rank);
    const px=x(p.rank),py=y(p.value);
    const shape=p.etf?`<rect x="${px-5}" y="${py-5}" width="10" height="10" stroke="#fff"/>`:`<circle cx="${px}" cy="${py}" r="3.6"/>`;
    return `<g data-point="${i}" data-ticker="${escape(p.symbol)}" fill="${p.value>0?'#62ce93':p.value<0?'#ed7979':'#aaa'}" aria-label="${title}" fill-opacity="${p.etf?1:.64}">${shape}</g>`;
  });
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
  ${dots.join('')}${labels.map(l=>l.html).join('')}<text class='leader-hover'/></g></svg></div>`;
}

export function installLeaders(data){
  const groups=rankedThemes(data),panel=document.getElementById('leaders');
  const ranking=(title,rows)=>`<section class="card table-scroll"><h3>${title}</h3><table><thead><tr><th>#</th><th>Thema · ETF</th><th>RS</th><th>Trend 5T</th><th>Rang vor 5T</th></tr></thead><tbody>${rows.map(g=>{
    const a=g.assessment,m=a.momentum_places;
    return `<tr><td>${a.rs_rank}</td><td><button class="theme-toggle" data-leader="${escape(g.id)}">${escape(g.name)} · ${escape(g.primary)}</button></td><td>${fmt(a.rs_score,2)}</td><td style="color:${m>0?'#62ce93':m<0?'#ed7979':'inherit'}">${m==null?'—':m>0?'↑ Steigend':m<0?'↓ Fallend':'Stabil'}</td><td>${a.previous_rs_rank??'—'}</td></tr>`;
  }).join('')}</tbody></table></section>`;
  panel.innerHTML=`<article class="card"><h2>Tagesrendite nach Themenrang · EOD</h2>
  <div class="leader-controls"><select aria-label="Wertpapiere"><option value="all">Aktien und ETFs</option><option value="stocks">Nur Aktien</option><option value="etf">Nur ETFs</option></select>
  <select aria-label="Thema"><option value="">Alle Themen mit RS-Rang</option>${groups.map(g=>`<option value="${escape(g.id)}">#${g.assessment.rs_rank} · ${escape(g.name)} (${escape(g.primary)})</option>`).join('')}</select></div>
  <div class="leader-controls"><button data-zoom="-1" aria-label="Rauszoomen">−</button><output></output><button data-zoom="1" aria-label="Reinzoomen">+</button><button data-zoom="0">Zurücksetzen</button></div>
  <p class="small" id="leaderCount"></p><div id="leaderPlot"></div><p id="leaderInfo" role="status"></p></article>
  <div class="leader-ranks">${ranking('Top 10 · Relative Stärke',groups.slice(0,10))}${ranking('Bottom 5',groups.slice(-5))}</div>`;
  const [mode,theme]=panel.querySelectorAll('select'),plot=panel.querySelector('#leaderPlot'),info=panel.querySelector('#leaderInfo');
  let zoom=1,frame=0,target=1;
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
    const points=leaderPoints(groups,mode.value,theme.value);
    panel.querySelector('#leaderCount').textContent=`● ${points.filter(p=>!p.etf).length} Aktienpositionen · ■ ${points.filter(p=>p.etf).length} Themen-ETFs · Themen-RS von schwach nach stark · Rang 1 rechts · Mehrfachzugehörigkeit je Thema gezählt`;
    plot.innerHTML=leadersChart(points,groups.length,zoom);
    info.textContent='Punkt berühren für Details. Thema in der Rangliste wählen, um die Grafik zu filtern.';
    const label=plot.querySelector('.leader-hover');
    plot.onpointerout=()=>{if(label)label.textContent='';};
    plot.onpointerover=plot.onclick=e=>{
      const p=points[e.target.closest('[data-point]')?.dataset.point];
      if(!p)return;
      const shape=e.target.closest('[data-point]').firstElementChild;
      const b=shape.getBBox(),cx=b.x+b.width/2,left=cx>shape.ownerSVGElement.viewBox.baseVal.width-160;
      label.setAttribute('x',cx+(left?-9:9));
      label.setAttribute('y',b.y+b.height/2+4);
      label.setAttribute('text-anchor',left?'end':'start');
      label.textContent=p.symbol+' '+signed(p.value,' %');
      info.textContent=`${p.symbol} · ${signed(p.value,' %')} · #${p.rank} ${p.group.name} (${p.group.primary})`;
    };
  }
  panel.onchange=draw;
  panel.onclick=e=>{
    const control=e.target.closest('[data-zoom]');
    if(control){
      cancelAnimationFrame(frame);
      const delta=Number(control.dataset.zoom);
      scale(delta?zoom*1.5**delta:1);
      return;
    }
    const button=e.target.closest('[data-leader]');
    if(button){theme.value=button.dataset.leader;draw();panel.scrollIntoView({block:'start'});}
  };
  const tabs=document.querySelectorAll('[data-rs-view]');
  tabs.forEach(b=>b.onclick=()=>{
    panel.hidden=b.dataset.rsView!=='leaders';
    document.getElementById('bubbles').hidden=!panel.hidden;
    tabs.forEach(t=>{t.classList.toggle('selected',t===b);t.setAttribute('aria-pressed',String(t===b));});
    if(!panel.hidden)draw();
  });
}
