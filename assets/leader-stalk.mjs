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

export function leadersChart(points,count){
  if(!points.length)return '<p>Für diese Auswahl fehlen Tageskurse.</p>';
  const magnitude=Math.max(5,...points.map(p=>Math.abs(p.value)));
  const step=Math.ceil(magnitude/4),x=r=>1048-(r-1)*978/Math.max(1,count-1),y=v=>242-v*48/step;
  const quadrant=(strong,up)=>{
    const n=points.filter(p=>(p.rank<=count/2)===strong&&(up?p.value>0:p.value<0)).length;
    return `<text x="${strong?1054:66}" y="${up?33:462}" text-anchor="${strong?'end':'start'}">${strong?'Starke':'Schwache'} Themen · ${up?'↑':'↓'} ${n}</text>`;
  };
  const labels=[];
  const dots=points.map((p,i)=>{
    const title=escape(p.symbol+' · '+signed(p.value,' %')+' · '+p.group.name+' · #'+p.rank);
    const px=x(p.rank),py=y(p.value);
    const shape=p.etf?`<rect x="${px-5}" y="${py-5}" width="10" height="10" stroke="#fff"/>`:`<circle cx="${px}" cy="${py}" r="3.6"/>`;
    return `<g data-point="${i}" data-ticker="${escape(p.symbol)}" fill="${p.value>0?'#62ce93':p.value<0?'#ed7979':'#aaa'}" aria-label="${title}" fill-opacity="${p.etf?1:.64}">${shape}</g>`;
  });
  for(const p of [...points].sort((a,b)=>Math.abs(b.value)-Math.abs(a.value))){
    if(labels.length>=10)break;
    const px=x(p.rank),py=y(p.value),left=px>920,tx=left?px-125:px+9;
    if(labels.some(l=>Math.abs(l.tx-tx)<125&&Math.abs(l.py-py)<18))continue;
    labels.push({tx,py,html:`<text x="${left?px-9:tx}" y="${py+4}" text-anchor="${left?'end':'start'}" style="pointer-events:none;paint-order:stroke;stroke:#141414;stroke-width:3px">${escape(p.symbol)} ${signed(p.value,' %')}</text>`});
  }
  return `<div class="map-scroll"><svg class="leader-chart" viewBox="0 0 1080 515" aria-label="Tagesrendite nach Themenrang"><g fill="#ccc" font-size="12">
  <rect x="57" y="12" width="1004" height="230" fill="#56c48c" opacity=".06"/><rect x="57" y="242" width="1004" height="230" fill="#ef7272" opacity=".06"/>
  <rect x="57" y="12" width="502" height="460" fill="#fff" opacity=".025"/>
  <path d="M559 12V472 M57 242H1061" stroke="#888"/>
  ${Array.from({length:9},(_,i)=>`<path d="M57 ${50+i*48}h1004" stroke="#ffffff16"/><text x="50" y="${54+i*48}" text-anchor="end">${(4-i)*step}%</text>`).join('')}
  ${[true,false].flatMap(a=>[true,false].map(b=>quadrant(a,b))).join('')}
  ${Array.from({length:count},(_,i)=>i===0||i===count-1||((i+1)%5===0&&i<count-3)?`<text x="${x(i+1)}" y="493" text-anchor="middle">#${i+1}</text>`:'').join('')}
  ${dots.join('')}${labels.map(l=>l.html).join('')}</g></svg></div>`;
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
  <p class="small" id="leaderCount"></p><div id="leaderPlot"></div><p id="leaderInfo" role="status"></p></article>
  <div class="leader-ranks">${ranking('Top 10 · Relative Stärke',groups.slice(0,10))}${ranking('Bottom 5',groups.slice(-5))}</div>`;
  const [mode,theme]=panel.querySelectorAll('select'),plot=panel.querySelector('#leaderPlot'),info=panel.querySelector('#leaderInfo');
  function draw(){
    const points=leaderPoints(groups,mode.value,theme.value);
    panel.querySelector('#leaderCount').textContent=`● ${points.filter(p=>!p.etf).length} Aktienpositionen · ■ ${points.filter(p=>p.etf).length} Themen-ETFs · Themen-RS von schwach nach stark · Rang 1 rechts · Mehrfachzugehörigkeit je Thema gezählt`;
    plot.innerHTML=leadersChart(points,groups.length);
    info.textContent='Punkt berühren für Details. Thema in der Rangliste wählen, um die Grafik zu filtern.';
    plot.onpointerover=plot.onclick=e=>{
      const p=points[e.target.closest('[data-point]')?.dataset.point];
      if(p)info.textContent=`${p.symbol} · ${signed(p.value,' %')} · #${p.rank} ${p.group.name} (${p.group.primary})`;
    };
  }
  panel.onchange=draw;
  panel.onclick=e=>{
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
