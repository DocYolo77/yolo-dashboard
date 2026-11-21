import {fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261121d';

export function validateMonitor(data){
  if(data?.meta?.selection_id!=='original-92-v1'||data.meta.product_count!==92||!Array.isArray(data.groups)||!data.products)throw new Error('Ungültige ETF-Auswahl');
  const symbols=data.groups.flatMap(g=>[g.primary,...g.comparisons]);
  if(new Set(symbols).size!==92||symbols.length!==92||symbols.some(s=>!data.products[s]||data.products[s].as_of_date!==data.meta.as_of_date))throw new Error('Gemischte ETF-Auswahl oder Handelstage');
  return data;
}
export async function fetchMonitor(){
  const response=await fetch('data/etf_monitor.json',{cache:'no-cache'});
  if(!response.ok)throw new Error('ETF-Daten nicht verfügbar');
  return validateMonitor(await response.json());
}
export function selectGroups(data,{category='theme',query='',sort='1m',descending=true}={}){
  const needle=query.trim().toLocaleLowerCase('de');
  const value=g=>sort==='name'?g.name:sort==='close'?data.products[g.primary].close:data.products[g.primary].returns_pct?.[sort];
  return data.groups.filter(g=>(category==='all'||g.category===category)&&(!needle||`${g.name} ${g.primary} ${g.comparisons.join(' ')}`.toLocaleLowerCase('de').includes(needle))).sort((a,b)=>{
    const av=value(a),bv=value(b);
    if(sort==='name')return av.localeCompare(bv,'de')*(descending?-1:1);
    if(av==null)return bv==null?a.name.localeCompare(b.name,'de'):1;
    if(bv==null)return -1;
    return (av-bv)*(descending?-1:1)||a.name.localeCompare(b.name,'de');
  });
}
export function renderSummary(data,body){
  const available=data.groups.filter(g=>g.category==='theme');
  const ready=selectGroups(data).filter(g=>data.products[g.primary].returns_pct?.['1m']!=null);
  body.innerHTML=(ready.length?ready:available).slice(0,5).map(g=>`<tr><td>${escape(g.name)}</td><td>${escape(g.primary)}</td><td class="${tone(data.products[g.primary].returns_pct['1m'])}">${signed(data.products[g.primary].returns_pct['1m'],' %')}</td></tr>`).join('');
}

export function installEtfMonitor(){
  const $=id=>document.getElementById(id);
  const state={category:'theme',query:'',sort:'1m',descending:true};
  fetchMonitor().then(data=>{
    $('etfCoverage').textContent=`92 Referenzprodukte · 11 Sektoren · 45 Branchen-/Themengruppen · Stand ${data.meta.as_of_date}`;
    $('etfDataStatus').textContent=`${data.meta.quotes_available}/92 Schlusskurse verfügbar · ${data.meta.ready_histories}/92 bereinigte Historien verfügbar. Fehlende Renditen bleiben „—“; sie werden beim nächsten vollständigen EOD-Builder-Lauf ergänzt.`;
    $('etfCategories').innerHTML=data.categories.map(c=>`<button type="button" data-etf-category="${c.id}" aria-pressed="${c.id==='theme'}">${escape(c.name)} <span>${c.expected_products}</span></button>`).join('');
    function productCells(symbol){const p=data.products[symbol];return `<td>${escape(symbol)}</td><td>${fmt(p.close,2)}</td>${['1w','1m','3m','6m'].map(h=>`<td class="${tone(p.returns_pct[h])}">${signed(p.returns_pct[h],' %')}</td>`).join('')}<td class="${tone(p.outperformance_spy_pp['1m'])}">${signed(p.outperformance_spy_pp['1m'],' PP')}</td>`;}
    function render(){
      const rows=selectGroups(data,state),total=data.groups.filter(g=>g.category===state.category).length;
      $('narrativeCount').textContent=`${rows.length} von ${total} Gruppen · Rendite des primären Referenzprodukts. Vergleichsprodukte zählen nicht als zusätzliche Gruppe.`;
      document.querySelectorAll('[data-etf-category]').forEach(b=>{const selected=b.dataset.etfCategory===state.category;b.classList.toggle('selected',selected);b.setAttribute('aria-pressed',String(selected));});
      document.querySelectorAll('[data-etf-sort]').forEach(b=>b.parentElement.setAttribute('aria-sort',b.dataset.etfSort===state.sort?(state.descending?'descending':'ascending'):'none'));
      $('narrativeRows').innerHTML=rows.map(g=>`<tr><td><strong>${escape(g.name)}</strong>${g.comparisons.length?`<details class="etf-comparisons"><summary>${g.comparisons.length} ${g.comparisons.length===1?'Vergleichsprodukt':'Vergleichsprodukte'}</summary><div class="table-scroll"><table aria-label="Vergleichsprodukte ${escape(g.name)}"><thead><tr><th>Referenz</th><th>Kurs USD</th><th>1W</th><th>1M</th><th>3M</th><th>6M</th><th>vs. SPY 1M</th></tr></thead><tbody>${g.comparisons.map(s=>'<tr>'+productCells(s)+'</tr>').join('')}</tbody></table></div></details>`:''}</td>${productCells(g.primary)}</tr>`).join('')||'<tr><td colspan="8">Keine passenden Gruppen.</td></tr>';
    }
    $('etfCategories').addEventListener('click',event=>{const button=event.target.closest('[data-etf-category]');if(button){state.category=button.dataset.etfCategory;render();}});
    $('narrativeSearch').addEventListener('input',event=>{state.query=event.target.value;render();});
    document.querySelectorAll('[data-etf-sort]').forEach(b=>b.addEventListener('click',()=>{state.descending=state.sort===b.dataset.etfSort?!state.descending:true;state.sort=b.dataset.etfSort;render();}));
    render();
  }).catch(()=>{$('etfDataStatus').textContent='Die ETF-Daten konnten nicht geladen werden.';$('narrativeRows').innerHTML='<tr><td colspan="8">Keine ETF-Ergebnisse verfügbar.</td></tr>';});
}
