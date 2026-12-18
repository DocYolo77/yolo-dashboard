import {escape,fmt,signed,tone} from './dashboard-charts.mjs?v=20261208d';
import {sortRows} from './table-sort.mjs?v=202612r5';

const price=value=>Number.isFinite(value)?value.toLocaleString('de-DE',{minimumFractionDigits:2,maximumFractionDigits:6}):'—';
const sizeLabels={reported:'Marktkapitalisierung',estimated:'Marktkapitalisierung, aus Referenzkurs hochgerechnet',
  cached:'Zuletzt abgerufene Marktkapitalisierung',aum:'Fondsvermögen laut ETFIQ / Fondsanbieter'};
function sizeCell(row){
  if(!Number.isFinite(row.size_usd))return '—';
  const size=row.size_usd,display=size>=1e9?fmt(size/1e9,2)+' Mrd.':fmt(size/1e6,2)+' Mio.';
  const date=row.size_date?.split('-').reverse().join('.');
  const title=[sizeLabels[row.size_basis],date].filter(Boolean).join(' · ');
  return `<span title="${escape(title)}">${row.size_basis==='estimated'?'≈ ':''}${display}</span>`;
}
const sharedColumns=[
  {key:'symbol',label:'Ticker / Name',text:true,cell:r=>`<strong>${escape(r.symbol)}</strong><small>${escape(r.name)}</small>`},
  {key:'kind',label:'Typ',text:true,cell:r=>r.kind==='etf'?'ETF':'Aktie'},
  {key:'close',label:'Schlusskurs USD',cell:r=>price(r.close)},
  {key:'size_usd',label:'Marktkap. / Fondsvermögen (USD)',cell:sizeCell},
  {key:'daily_pct',label:'Tagesrendite',colored:true,cell:r=>signed(r.daily_pct,' %')},
  {key:'weekly_pct',label:'Wochenrendite (5T)',colored:true,cell:r=>signed(r.weekly_pct,' %')},
  {key:'rs_rank',label:'RS-Rang (3M)',cell:r=>fmt(r.rs_rank)},
];
const setups={
  'inside-day':{
    title:'Inside Day',
    key:'inside_day',
    description:'Das Tageshoch liegt unter dem Hoch des vorherigen Handelstags und das Tagestief über dessen Tief.',
    columns:[],
  },
  pullback:{
    title:'Pullback',
    key:'pullback',
    description:'Erste Berührung der EMA10 nach mindestens fünf aufeinanderfolgenden Handelstagen ohne Berührung. Gezählt wird, wenn die EMA10 zwischen Tagestief und Tageshoch liegt.',
    columns:[
      {key:'ema10',label:'EMA10',cell:r=>price(r.ema10)},
      {key:'untouched_sessions',label:'Tage ohne Berührung',cell:r=>(r.exact_streak?'':'≥ ')+fmt(r.untouched_sessions,0)},
      {key:'direction',label:'Richtung',text:true,cell:r=>r.direction==='above'?'Von oben':'Von unten'},
    ],
  },
};

function installPanel(panel,spec){
  const columns=[...sharedColumns,...spec.columns];
  let order=columns.find(c=>c.key==='daily_pct'),descending=true;
  panel.innerHTML=`<article class="card relative-setup-card">
    <h2>${spec.title}</h2><p class="small">${spec.description}</p>
    <div class="leader-controls">
      <label class="setup-search">Ticker oder Name <input type="search" placeholder="z. B. SOXX"></label>
      <label>Wertpapierart <select><option value="all">Aktien und ETFs</option><option value="stock">Nur Aktien</option><option value="etf">Nur ETFs</option></select></label>
    </div>
    <p class="data-status-small" role="status">Signale werden geladen…</p>
    <p class="small">RS-Rang von 0 bis 100 nach 3-Monats-Rendite, jeweils unter Aktien oder ETFs.</p>
    <div class="table-scroll"><table class="setup-table">
      <thead><tr>${columns.map(column=>`<th scope="col"><button type="button" data-setup-sort="${column.key}">${column.label}</button></th>`).join('')}</tr></thead>
      <tbody></tbody>
    </table></div>
  </article>`;
  const search=panel.querySelector('input'),type=panel.querySelector('select');
  const status=panel.querySelector('[role=status]'),table=panel.querySelector('table'),body=table.tBodies[0];
  let data;
  const render=()=>{
    if(!data)return;
    const all=data[spec.key],term=search.value.trim().toLocaleLowerCase('de');
    const filtered=all.filter(row=>(type.value==='all'||type.value===row.kind)&&
      (!term||`${row.symbol} ${row.name}`.toLocaleLowerCase('de').includes(term)));
    const rows=sortRows(filtered,{value:row=>row[order.key],text:order.text},descending);
    table.hidden=!rows.length;
    status.textContent=`${data.meta.as_of_date.split('-').reverse().join('.')} · ${rows.length} von ${all.length} Treffern · Datenbestand: ${fmt(data.meta.stock_universe,0)} Aktien und ${fmt(data.meta.etf_universe,0)} ETFs`;
    for(const button of table.querySelectorAll('[data-setup-sort]')){
      const th=button.parentElement;
      if(button.dataset.setupSort===order.key)th.setAttribute('aria-sort',descending?'descending':'ascending');
      else th.removeAttribute('aria-sort');
    }
    body.innerHTML=rows.map(row=>`<tr>${columns.map(({key,cell,colored})=>
      `<td${colored?` class="${tone(row[key])}"`:''}>${cell(row)}</td>`).join('')}</tr>`).join('');
  };
  search.oninput=type.onchange=render;
  table.tHead.addEventListener('click',event=>{
    const button=event.target.closest('[data-setup-sort]');
    if(!button)return;
    const column=columns.find(c=>c.key===button.dataset.setupSort);
    descending=column===order?!descending:!column.text;
    order=column;
    render();
  });
  return {
    show(payload){
      data=payload;
      render();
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
