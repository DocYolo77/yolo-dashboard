import {escape,fmt,signed,tone} from './dashboard-charts.mjs?v=20261208d';

const price=value=>Number.isFinite(value)?value.toLocaleString('de-DE',{minimumFractionDigits:2,maximumFractionDigits:6}):'—';
const setups={
  'inside-day':{
    title:'Inside Day',
    key:'inside_day',
    description:'Das Tageshoch liegt unter dem Hoch des vorherigen Handelstags und das Tagestief über dessen Tief.',
    columns:['Tagestief','Tageshoch','Tief Vortag','Hoch Vortag'],
    cells:row=>['low','high','previous_low','previous_high'].map(key=>price(row[key])),
  },
  pullback:{
    title:'Pullback',
    key:'pullback',
    description:'Erste Berührung der EMA10 nach mindestens fünf aufeinanderfolgenden Handelstagen ohne Berührung. Gezählt wird, wenn die EMA10 zwischen Tagestief und Tageshoch liegt.',
    columns:['EMA10','Tagestief','Tageshoch','Tage ohne Berührung','Richtung'],
    cells:row=>[price(row.ema10),price(row.low),price(row.high),(row.exact_streak?'':'≥ ')+fmt(row.untouched_sessions,0),row.direction==='above'?'Von oben':'Von unten'],
  },
};

function installPanel(panel,spec){
  panel.innerHTML=`<article class="card relative-setup-card">
    <h2>${spec.title}</h2><p class="small">${spec.description}</p>
    <div class="leader-controls">
      <label class="setup-search">Ticker oder Name <input type="search" placeholder="z. B. SOXX"></label>
      <label>Wertpapierart <select><option value="all">Aktien und ETFs</option><option value="stock">Nur Aktien</option><option value="etf">Nur ETFs</option></select></label>
    </div>
    <p class="data-status-small" role="status">Signale werden geladen…</p>
    <div class="table-scroll"><table class="setup-table">
      <thead><tr>${['Ticker / Name','Typ','Schlusskurs USD','Tagesrendite',...spec.columns].map(name=>`<th scope="col">${name}</th>`).join('')}</tr></thead>
      <tbody></tbody>
    </table></div>
  </article>`;
  const search=panel.querySelector('input'),type=panel.querySelector('select');
  const status=panel.querySelector('[role=status]'),table=panel.querySelector('table'),body=table.tBodies[0];
  const render=data=>{
    const all=data[spec.key],term=search.value.trim().toLocaleLowerCase('de');
    const rows=all.filter(row=>(type.value==='all'||type.value===row.kind)&&
      (!term||`${row.symbol} ${row.name}`.toLocaleLowerCase('de').includes(term)));
    table.hidden=!rows.length;
    status.textContent=`${data.meta.as_of_date.split('-').reverse().join('.')} · ${rows.length} von ${all.length} Treffern · Datenbestand: ${fmt(data.meta.stock_universe,0)} Aktien und ${fmt(data.meta.etf_universe,0)} ETFs`;
    body.innerHTML=rows.map(row=>`<tr>
      <td><strong>${escape(row.symbol)}</strong><small>${escape(row.name)}</small></td>
      <td>${row.kind==='etf'?'ETF':'Aktie'}</td><td>${price(row.close)}</td>
      <td class="${tone(row.daily_pct)}">${signed(row.daily_pct,' %')}</td>
      ${spec.cells(row).map(value=>`<td>${escape(value)}</td>`).join('')}
    </tr>`).join('');
  };
  return {
    show(data){
      search.oninput=type.onchange=()=>render(data);
      render(data);
    },
    error(){
      table.hidden=true;
      status.textContent='Die Signale konnten nicht geladen werden.';
    },
  };
}

export function installRelativeSetups(containers){
  const panels=Object.fromEntries(Object.entries(setups).map(([key,spec])=>[key,installPanel(containers[key],spec)]));
  let request;
  return view=>{
    const panel=panels[view];
    if(!panel)return;
    request??=Promise.all(['data/relative_setups.json','release.json'].map(async path=>{
      const response=await fetch(path,{cache:'no-cache'});
      if(!response.ok)throw new Error('Setup data unavailable');
      return response.json();
    })).then(([data,release])=>{
      if(!Array.isArray(data.inside_day)||!Array.isArray(data.pullback)||
          data.meta?.as_of_date!==release.as_of_date||data.meta?.eod_version!==release.eod_version){
        throw new Error('Mixed setup and release versions');
      }
      return data;
    });
    request.then(data=>panel.show(data)).catch(()=>{request=null;panel.error();});
  };
}
