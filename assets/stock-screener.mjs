import {installTickerHover} from './ticker-hover-chart.mjs?v=20261129b';
import {installMartinScreeners} from './martin-screen-results.mjs?v=20261208b';
const finite=v=>typeof v==='number'&&Number.isFinite(v);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(v,d=2)=>finite(v)?v.toLocaleString('de-DE',{minimumFractionDigits:d,maximumFractionDigits:d}):'—';
const labels={'1w':'1W','1m':'1M','3m':'3M','6m':'6M'};

export function displayedHorizon(row,preset){
  if(preset!=='union')return preset;
  return [...(row.matched_presets??[])].sort((a,b)=>(row.rs_rank?.[b]??-1)-(row.rs_rank?.[a]??-1))[0];
}

export function selectRows(data,{preset='union',nearOnly=false,emaMode='either',query='',sort='rank',descending=true}={}){
  const selected=preset==='union'?data.union:data.presets?.[preset];
  const symbols=new Set(selected?.symbols??[]);
  const needle=query.trim().toLocaleLowerCase('de');
  const flag={either:'near_either_ema',ema10:'near_ema10',ema20:'near_ema20'}[emaMode];
  const rows=(data.rows??[]).filter(row=>symbols.has(row.symbol)
    &&(!nearOnly||Boolean(flag&&row[flag]))
    &&(!needle||`${row.symbol} ${row.name??''}`.toLocaleLowerCase('de').includes(needle)));
  const value=row=>sort==='rank'?row.rs_rank?.[displayedHorizon(row,preset)]
    :sort==='outperformance'?row.outperformance_spy_pp?.[displayedHorizon(row,preset)]:row[sort];
  return rows.sort((a,b)=>{
    const av=value(a),bv=value(b);
    if(!finite(av))return finite(bv)?1:a.symbol.localeCompare(b.symbol);
    if(!finite(bv))return -1;
    return (descending?bv-av:av-bv)||a.symbol.localeCompare(b.symbol);
  });
}

export function toCsv(rows,preset){
  const cell=v=>{
    let text=String(v??'');
    if(typeof v==='string'&&/^[=+\-@]/.test(text))text="'"+text;
    return '"'+text.replaceAll('"','""')+'"';
  };
  const header=['Ticker','Unternehmen','Handelstag','Kurs USD','ADTV20 USD','ADR20 %','RS-Rang','RS-Zeitfenster','vs SPY Prozentpunkte','EMA10 Abstand %','EMA20 Abstand %','50-SMA (D) - ATR ext.','Treffer in'];
  return '\uFEFF'+[header,...rows.map(r=>{const h=displayedHorizon(r,preset);return [r.symbol,r.name,r.as_of_date,r.close,r.adtv20_usd,r.adr20,r.rs_rank?.[h],h,r.outperformance_spy_pp?.[h],r.ema10_distance_pct,r.ema20_distance_pct,r.atr_extension,(r.matched_presets??[]).join(', ')];})].map(r=>r.map(cell).join(';')).join('\r\n');
}

if(typeof document!=='undefined'){
  const $=id=>document.getElementById(id);
  let data, visible=[],state={preset:'union',nearOnly:false,emaMode:'either',query:'',sort:'rank',descending:true};
  const hover=installTickerHover({container:$('screenerRows'),popover:$('tickerChartPopover'),getMeta:()=>data?.meta});
  let dateLabel='Daten werden geladen…';
  let martinDateLabel='Daten werden geladen…';
  const martinResults=installMartinScreeners({onDate:label=>{martinDateLabel=label;if(location.hash==='#martin-luk')$('screenerDate').textContent=label;}});
  function activateSource(){
    const martin=location.hash==='#martin-luk';
    $('yoloScreenerPanel').hidden=martin;$('martinLukScreenerPanel').hidden=!martin;
    $('screenerTitle').textContent=martin?'Martin Luk Screener':'Stock Screener';
    $('screenerIntro').textContent=martin?'Premarket, Leader und Potent · eigene Vorauswahl aus Massive-Kursdaten.':'Vier Zeitfenster mit gemeinsamer Vorfilterung. Alle Treffer auch in einer Liste ohne Dopplungen.';
    $('screenerDate').textContent=martin?martinDateLabel:dateLabel;
    document.title=(martin?'Martin Luk Screener':'Stock Screener')+' · YOLO Dashboard 2.0';
    document.querySelectorAll('[data-screener-source]').forEach(button=>{
      const active=button.dataset.screenerSource===(martin?'martin-luk':'yolo');
      button.classList.toggle('selected',active);button.setAttribute('aria-pressed',String(active));
    });
    hover.hide();
    martinResults.hide();
  }
  document.querySelectorAll('[data-screener-source]').forEach(button=>button.addEventListener('click',()=>{location.hash=button.dataset.screenerSource;activateSource();}));
  window.addEventListener('hashchange',activateSource);activateSource();
  document.querySelector('.result-card .table-scroll').addEventListener('scroll',hover.hide);
  function render(){
    hover.hide();
    if(!data)return;
    visible=selectRows(data,state);
    const total=(state.preset==='union'?data.union:data.presets[state.preset]).count;
    $('resultCount').textContent=`${visible.length} von ${total} Treffern`;
    $('filterExplanation').textContent=state.nearOnly?`EMA-Filter an · ${state.emaMode==='either'?'EMA10 oder EMA20':state.emaMode.toUpperCase()} innerhalb ±4 %`:'EMA-Filter aus · alle Screener-Treffer sichtbar';
    $('emaMode').disabled=!state.nearOnly;
    document.querySelectorAll('[data-preset]').forEach(b=>{const active=b.dataset.preset===state.preset;b.classList.toggle('selected',active);b.setAttribute('aria-pressed',String(active));});
    document.querySelectorAll('[data-sort]').forEach(b=>b.parentElement.setAttribute('aria-sort',b.dataset.sort===state.sort?(state.descending?'descending':'ascending'):'none'));
    const distance=(v,near)=>`<span class="${near?'near-flag ':''}${finite(v)?v<0?'negative':v>0?'positive':'':''}">${fmt(v)} %</span>`;
    $('screenerRows').innerHTML=visible.length?visible.map(r=>{
      const horizon=displayedHorizon(r,state.preset);
      return `<tr><td><button type="button" class="stock-symbol" data-ticker="${esc(r.symbol)}" aria-haspopup="dialog" aria-controls="tickerChartPopover" aria-expanded="false">${esc(r.symbol)}</button><span class="stock-name" title="${esc(r.name)}">${esc(r.name)}</span></td><td>${fmt(r.close)}</td><td>${fmt(r.adtv20_usd/1e6,1)} Mio.</td><td>${fmt(r.adr20)} %</td><td><span class="rank">${fmt(r.rs_rank?.[horizon],1)}</span> <span class="muted">${labels[horizon]??''}</span></td><td class="positive">+${fmt(r.outperformance_spy_pp?.[horizon])} PP</td><td>${distance(r.ema10_distance_pct,r.near_ema10)}</td><td>${distance(r.ema20_distance_pct,r.near_ema20)}</td><td>${fmt(r.atr_extension)}</td><td>${(r.matched_presets??[]).map(h=>`<span class="preset-label">${labels[h]}</span>`).join('')}</td></tr>`;
    }).join(''):'<tr><td colspan="10" class="empty-row">Keine Treffer mit diesen Filtern. Entferne den EMA-Filter oder passe die Suche an.</td></tr>';
    $('copyTickers').disabled=!visible.length;$('exportCsv').disabled=!visible.length;
  }
  document.querySelectorAll('[data-preset]').forEach(b=>b.addEventListener('click',()=>{state.preset=b.dataset.preset;render();}));
  document.querySelectorAll('[data-sort]').forEach(b=>b.addEventListener('click',()=>{state.descending=state.sort===b.dataset.sort?!state.descending:true;state.sort=b.dataset.sort;render();}));
  $('nearEmaOnly').addEventListener('change',event=>{state.nearOnly=event.target.checked;render();});
  $('emaMode').addEventListener('change',event=>{state.emaMode=event.target.value;render();});
  $('tickerSearch').addEventListener('input',event=>{state.query=event.target.value;render();});
  $('copyTickers').addEventListener('click',async()=>{
    try{await navigator.clipboard.writeText(visible.map(r=>r.symbol).join(', '));$('copyTickers').textContent=`${visible.length} Ticker kopiert`;}
    catch{$('copyTickers').textContent='Kopieren nicht möglich';}
    setTimeout(()=>$('copyTickers').textContent='Ticker kopieren',2000);
  });
  $('exportCsv').addEventListener('click',()=>{
    const url=URL.createObjectURL(new Blob([toCsv(visible,state.preset)],{type:'text/csv;charset=utf-8'}));
    const a=document.createElement('a');a.href=url;a.download=`yolo-${state.preset}-${data.meta.as_of_date}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  fetch('data/fixed_screeners.json',{cache:'no-cache'}).then(r=>{if(!r.ok)throw new Error('Data unavailable');return r.json();}).then(payload=>{
    if(!payload.meta?.eod_version||!payload.meta?.as_of_date||!payload.union||!payload.presets||!Array.isArray(payload.rows))throw new Error('Invalid payload');
    data=payload;
    dateLabel=`Daten: ${new Date(data.meta.as_of_date+'T12:00:00Z').toLocaleDateString('de-DE',{day:'numeric',month:'short',year:'numeric'})} · EOD`;
    activateSource();
    document.querySelectorAll('[data-preset]').forEach(b=>{const p=b.dataset.preset==='union'?data.union:data.presets[b.dataset.preset];b.querySelector('span').textContent=p?.count??'—';});
    render();
  }).catch(()=>{
    dateLabel='Daten nicht verfügbar';activateSource();$('screenerError').hidden=false;$('screenerError').textContent='Die Ergebnislisten konnten nicht geladen werden.';
    $('resultCount').textContent='Keine Daten geladen';$('copyTickers').disabled=true;$('exportCsv').disabled=true;
  });
}
