import {installTickerHover} from './ticker-hover-chart.mjs?v=20261129b';
const finite=v=>typeof v==='number'&&Number.isFinite(v);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(v,d=2)=>finite(v)?v.toLocaleString('de-DE',{minimumFractionDigits:d,maximumFractionDigits:d}):'—';
const defaultSort={leader:'performance_1m_pct',potent:'change_pct',premarket:'premarket_change_pct'};
export const martinRules={
  premarket:['Marktkapitalisierung > 100 Mio. USD','Ø Volumen 10T > 500.000','Kurs × Volumen > 50 Mio. USD','Volatilität 1W > 3,5 %'],
  leader:['Marktkapitalisierung > 100 Mio. USD','Ø Volumen 10T > 500.000','Kurs × Volumen 1W > 300 Mio. USD'],
  potent:['Marktkapitalisierung > 100 Mio. USD','Kurs > EMA50','Kurs ≥ EMA21','Kurs × Volumen > 50 Mio. USD','Volatilität 1W > 3,5 %','Seit Eröffnung < −0,5 % oder > +0,5 %','Alle Branchen'],
};
export function usablePremarket(data,premarket,today){
  return premarket?.meta?.status==='ready'&&premarket.meta.eod_version===data?.meta?.eod_version
    &&premarket.meta.basis_as_of_date===data.meta.as_of_date&&premarket.meta.as_of_date===today;
}
export function selectMartinRows(data,{preset='leader',query='',nearOnly=false,sort=defaultSort[preset],descending=true}={},premarket){
  const symbols=new Set(data.presets?.[preset]?.symbols??[]),pm=new Map((premarket?.rows??[]).map(r=>[r.symbol,r]));
  const needle=query.trim().toLocaleLowerCase('de');
  return (data.rows??[]).filter(r=>symbols.has(r.symbol)&&(!nearOnly||r.near_either_ema)
    &&(!needle||`${r.symbol} ${r.name??''}`.toLocaleLowerCase('de').includes(needle))
    &&(preset!=='premarket'||pm.has(r.symbol))).map(r=>({...r,...(preset==='premarket'?pm.get(r.symbol):{})})).sort((a,b)=>{
      const av=a[sort],bv=b[sort];if(!finite(av))return finite(bv)?1:a.symbol.localeCompare(b.symbol);if(!finite(bv))return -1;
      return (descending?bv-av:av-bv)||a.symbol.localeCompare(b.symbol);
    });
}
const columns={
  close:['Kurs EOD USD','price'],market_cap_usd:['Marktkap. USD','million'],avg_volume_10d:['Ø Volumen 10T','volume'],
  turnover_day_usd:['Kurs × Volumen','million'],turnover_week_usd:['Kurs × Volumen 1W','million'],
  performance_1m_pct:['Perf. 1M','signed'],volatility_1w_pct:['Volatilität 1W','pct'],
  change_from_open_pct:['Seit Eröffnung','signed'],change_pct:['Veränderung 1T','signed'],
  premarket_price:['Vorbörse USD','price'],premarket_change_pct:['Vorbörse %','signed'],
  ema10_distance_pct:['Abstand EMA10','signed'],ema20_distance_pct:['Abstand EMA20','signed'],
};
const viewColumns={
  leader:['close','market_cap_usd','avg_volume_10d','turnover_week_usd','performance_1m_pct','ema10_distance_pct','ema20_distance_pct'],
  potent:['close','market_cap_usd','turnover_day_usd','volatility_1w_pct','change_from_open_pct','change_pct','ema10_distance_pct','ema20_distance_pct'],
  premarket:['close','premarket_price','premarket_change_pct','avg_volume_10d','turnover_day_usd','volatility_1w_pct','ema10_distance_pct','ema20_distance_pct'],
};
export function martinCsv(rows,preset){
  const cell=v=>'"'+String(typeof v==='string'&&/^[=+\-@]/.test(v)?"'"+v:v??'').replaceAll('"','""')+'"';
  const keys=viewColumns[preset];
  return '\uFEFF'+[['Ticker','Unternehmen','EOD Handelstag','Snapshot-Zeitstempel',...keys.map(k=>columns[k][0])],
    ...rows.map(r=>[r.symbol,r.name,r.as_of_date,r.snapshot_updated_at??'',...keys.map(k=>r[k])])].map(r=>r.map(cell).join(';')).join('\r\n');
}
function valueCell(value,type){
  if(!finite(value))return '—';
  if(type==='million')return fmt(value/1e6,1)+' Mio.';
  if(type==='volume')return fmt(value/1e6,2)+' Mio.';
  if(type==='signed')return `<span class="${value<0?'negative':value>0?'positive':''}">${value>0?'+':''}${fmt(value)} %</span>`;
  return fmt(value)+(type==='pct'?' %':'');
}
export function installMartinScreeners({onDate=()=>{}}={}){
  const $=id=>document.getElementById(id);
  let data,premarket,visible=[],state={preset:'leader',query:'',nearOnly:false,sort:defaultSort.leader,descending:true};
  const today=()=>new Intl.DateTimeFormat('sv-SE',{timeZone:'America/New_York'}).format(new Date());
  const hover=installTickerHover({container:$('martinRows'),popover:$('martinChartPopover'),getMeta:()=>data?.meta});
  $('martinScroll').addEventListener('scroll',hover.hide);
  const activePm=()=>usablePremarket(data,premarket,today())?premarket:undefined;
  function render(){
    hover.hide();if(!data)return;
    const pm=activePm(),preset=state.preset;
    visible=selectMartinRows(data,state,pm);
    $('martinRules').innerHTML=martinRules[preset].map(r=>`<span>${esc(r)}</span>`).join('');
    document.querySelectorAll('[data-martin-preset]').forEach(button=>{
      const p=button.dataset.martinPreset,active=p===preset;
      button.classList.toggle('selected',active);button.setAttribute('aria-pressed',String(active));
      button.querySelector('span').textContent=p==='premarket'?(pm?.rows?.length??'—'):data.presets[p].count;
    });
    const keys=viewColumns[preset];
    $('martinHead').innerHTML='<tr><th>Ticker / Unternehmen</th>'+keys.map(k=>`<th aria-sort="${state.sort===k?(state.descending?'descending':'ascending'):'none'}"><button data-martin-sort="${k}">${columns[k][0]}</button></th>`).join('')+'</tr>';
    $('martinRows').innerHTML=visible.length?visible.map(r=>`<tr><td><button type="button" class="stock-symbol" data-ticker="${esc(r.symbol)}" aria-haspopup="dialog" aria-controls="martinChartPopover" aria-expanded="false">${esc(r.symbol)}</button><span class="stock-name" title="${esc(r.name)}">${esc(r.name)}</span></td>${keys.map(k=>`<td>${valueCell(r[k],columns[k][1])}</td>`).join('')}</tr>`).join(''):`<tr><td class="empty-row" colspan="${keys.length+1}">${preset==='premarket'&&!pm?'Für die heutige Vorbörse ist noch kein passender Abruf verfügbar.':'Keine Treffer mit diesen Filtern.'}</td></tr>`;
    const total=preset==='premarket'?(pm?.rows.length??0):data.presets[preset].count;
    $('martinCount').textContent=`${visible.length} von ${total} Treffern`;
    const date=preset==='premarket'&&pm?`Vorbörse ${pm.meta.as_of_date} · EOD-Basis ${data.meta.as_of_date}`:`Daten: ${data.meta.as_of_date} · EOD`;
    $('martinDate').textContent=date;onDate(date);
    const notes=[];
    if(preset==='premarket'){
      if(pm)notes.push(`Massive · verzögert · ${pm.meta.phase==='completed'?'Vorbörse abgeschlossen':'Vorbörse'} · ${pm.meta.available_count}/${pm.meta.candidate_count} Kandidaten mit Vorbörsendaten. Abruf ${new Date(pm.meta.fetched_at).toLocaleTimeString('de-DE',{timeZone:'Europe/Berlin',hour:'2-digit',minute:'2-digit'})} Uhr.`);
      else notes.push(`${data.presets.premarket.count} Kandidaten aus der EOD-Vorfilterung. Die Trefferliste benötigt Vorbörsendaten des folgenden US-Handelstags.`);
    }else notes.push('Standard-Sortierung: '+(preset==='leader'?'Monatsperformance':'Tagesveränderung')+' · absteigend.');
    if(preset==='potent')notes.push('Alle Branchen. Die genaue Branchenauswahl der Vorlage ist nicht veröffentlicht.');
    if(data.meta.missing_reference_count)notes.push(`${data.meta.missing_reference_count} Kandidaten ohne aktuelle Marktkapitalisierung ausgeschlossen.`);
    if(data.meta.unreported_cap_count)notes.push(`${data.meta.unreported_cap_count} Kandidaten ohne von Massive ausgewiesene Marktkapitalisierung ausgeschlossen.`);
    $('martinStatus').textContent=notes.join(' ');
    $('martinCopy').disabled=!visible.length;$('martinCsv').disabled=!visible.length;
    $('martinMethod').innerHTML=`<p>${preset==='leader'?'Kurs × Volumen 1W = letzter Schlusskurs × bisheriges Gesamtvolumen der laufenden Kalenderwoche. Monatsperformance = Veränderung gegenüber der Eröffnung des Handelstags an oder vor dem Datum vor 30 Kalendertagen.':preset==='potent'?'EMA21 und EMA50 werden aus den splitbereinigten Schlusskursen berechnet. Seit Eröffnung = (Schlusskurs / Eröffnung − 1) × 100.':'Die Pflichtfilter werden auf den letzten abgeschlossenen Handelstag angewendet; sortiert wird nach der separat abgerufenen Vorbörsenveränderung zum Vortagesschluss.'} Volatilität 1W = Mittel der täglichen Spanne (Hoch − Tief) / Tief über die letzten sieben Kalendertage. Kein zusätzlicher YOLO-RS-, ADR20- oder SMA200-Filter.</p>`;
  }
  document.querySelectorAll('[data-martin-preset]').forEach(button=>button.addEventListener('click',()=>{state.preset=button.dataset.martinPreset;state.sort=defaultSort[state.preset];state.descending=true;render();}));
  $('martinHead').addEventListener('click',event=>{const b=event.target.closest('[data-martin-sort]');if(!b)return;state.descending=state.sort===b.dataset.martinSort?!state.descending:true;state.sort=b.dataset.martinSort;render();});
  $('martinSearch').addEventListener('input',event=>{state.query=event.target.value;render();});
  $('martinNearEma').addEventListener('change',event=>{state.nearOnly=event.target.checked;render();});
  $('martinCopy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(visible.map(r=>r.symbol).join(', '));$('martinCopy').textContent=`${visible.length} Ticker kopiert`;}catch{$('martinCopy').textContent='Kopieren nicht möglich';}setTimeout(()=>$('martinCopy').textContent='Ticker kopieren',2000);});
  $('martinCsv').addEventListener('click',()=>{const url=URL.createObjectURL(new Blob([martinCsv(visible,state.preset)],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download=`martin-${state.preset}-${data.meta.as_of_date}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
  Promise.all([fetch('data/martin_screeners.json',{cache:'no-cache'}).then(async r=>{if(!r.ok)throw Error('Missing screener data');return r.json();}),fetch('data/martin_premarket.json',{cache:'no-cache'}).then(r=>r.ok?r.json():null).catch(()=>null)])
    .then(([screen,pm])=>{if(screen.meta?.methodology_id!=='martin-massive-v1'||!Array.isArray(screen.rows)||!['leader','potent','premarket'].every(p=>screen.presets?.[p]))throw Error('Invalid screener data');data=screen;premarket=pm;render();})
    .catch(()=>{$('martinError').hidden=false;$('martinError').textContent='Die Martin-Luk-Ergebnislisten konnten nicht geladen werden.';$('martinCount').textContent='Keine Daten geladen';});
  return {hide:hover.hide};
}
