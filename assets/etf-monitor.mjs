import {fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261128b';
import {installMomentumMap} from './momentum-map.mjs?v=20261128b';

export const monitorCategories=[
  {id:'all',name:'Alles'},
  {id:'market',name:'US Märkte'},
  {id:'sector',name:'Sektoren'},
  {id:'theme',name:'Narrative und Themen'},
  {id:'international',name:'Global'},
  {id:'macro',name:'Weitere Märkte'},
];

export function validateMonitor(data){
  if(!/^[a-z][a-z0-9-]*-v[1-9][0-9]*$/.test(data?.meta?.selection_id??'')||!Number.isInteger(data.meta.product_count)||!Array.isArray(data.groups)||!Array.isArray(data.categories)||!data.products)throw new Error('Ungültige ETF-Auswahl');
  const symbols=data.groups.flatMap(g=>[g.primary,...g.comparisons]);
  const categories=new Set(data.categories.map(c=>c.id));
  if(new Set(symbols).size!==data.meta.product_count||symbols.length!==data.meta.product_count||Object.keys(data.products).length!==symbols.length||data.meta.group_count!==data.groups.length||new Set(data.groups.map(g=>g.id)).size!==data.groups.length||categories.size!==data.categories.length||data.groups.some(g=>!categories.has(g.category))||data.categories.some(c=>data.groups.filter(g=>g.category===c.id).reduce((n,g)=>n+1+g.comparisons.length,0)!==c.expected_products)||symbols.some(s=>!data.products[s]||data.products[s].as_of_date!==data.meta.as_of_date))throw new Error('Gemischte ETF-Auswahl oder Handelstage');
  return data;
}
export async function fetchMonitor(){
  const responses=await Promise.all(['data/etf_monitor.json','data/etf_narratives.json'].map(url=>fetch(url,{cache:'no-cache'})));
  if(responses.some(r=>!r.ok))throw new Error('ETF-Daten nicht verfügbar');
  const [data,narratives]=await Promise.all(responses.map(r=>r.json()));
  validateMonitor(data);
  if(narratives.meta?.legacy_memberships_used!==false||narratives.meta?.methodology_id!=='etf-relative-strength-v4'||narratives.meta.as_of_date!==data.meta.as_of_date||narratives.meta.eod_version!==data.meta.eod_version||narratives.meta.selection_id!==data.meta.selection_id||narratives.meta.selection_hash!==data.meta.selection_hash||narratives.groups.length!==data.groups.length||data.groups.some(g=>!narratives.groups.some(n=>n.id===g.id&&n.primary===g.primary)))throw new Error('Gemischte Narrative-Versionen');
  return {...data,narrative_groups:Object.fromEntries(narratives.groups.map(g=>[g.id,g])),scoring:narratives.scoring,scoring_coverage:narratives.scoring_coverage,environment:narratives.environment};
}
export function selectGroups(data,{category='theme',query='',sort='1m',descending=true}={}){
  const needle=query.trim().toLocaleLowerCase('de');
  const value=g=>sort==='name'?g.name:sort==='momentum'?data.narrative_groups?.[g.id]?.assessment?.momentum_places:sort==='momentum20'?data.narrative_groups?.[g.id]?.assessment?.momentum_20_places:sort==='score'?data.narrative_groups?.[g.id]?.assessment?.rs_score:sort==='close'?data.products[g.primary].close:data.products[g.primary].returns_pct?.[sort];
  return data.groups.filter(g=>(category==='all'||g.category===category)&&(!needle||`${g.name} ${g.primary} ${g.comparisons.join(' ')} ${(g.aliases??[]).join(' ')}`.toLocaleLowerCase('de').includes(needle))).sort((a,b)=>{
    const av=value(a),bv=value(b);
    if(sort==='name')return av.localeCompare(bv,'de')*(descending?-1:1);
    if(av==null)return bv==null?a.name.localeCompare(b.name,'de'):1;
    if(bv==null)return -1;
    return (av-bv)*(descending?-1:1)||a.name.localeCompare(b.name,'de');
  });
}
export function momentumCell(a,lookback=5){
  const places=lookback===20?a?.momentum_20_places:a?.momentum_places;
  const speed=lookback===20?a?.momentum_20_per_session:a?.momentum_per_session;
  if(places==null)return '<span class="muted">—</span>';
  const n=places,digits=Number.isInteger(n)?0:1;
  return `<span class="${tone(n)}">${n>0?'+':''}${fmt(n,digits)} Pl.</span><small>${signed(speed,' / Handelstag')}</small>`;
}
export function renderMembers(group){
  const scope=group?.scope_note?`<p class="section-note">${escape(group.scope_note)}</p>`:'';
  const history=group?.assessment?.history_note?`<p class="section-note">${escape(group.assessment.history_note)}</p>`:'';
  if(!group?.holdings)return scope+history+'<p class="section-note">Für diese Gruppe liegt noch keine datierte Bestandsliste vor. Alte Aktien-Zuordnungen werden nicht verwendet.</p>';
  const h=group.holdings,a=group.assessment;
  const missingYear=group.members.filter(m=>m.structural_rs!=null&&!m.structural_rs_horizons?.includes('12m')).length;
  const safeLink=(url,label)=>/^https:\/\//.test(url??'')?`<a href="${escape(url)}" target="_blank" rel="noopener noreferrer">${escape(label)}</a>`:escape(label);
  const diagnostics=a?`<div class="theme-assessment"><p><strong>ETF-RS-Score: ${fmt(a.rs_score)} / 100</strong> · Rang ${fmt(a.rs_rank,Number.isInteger(a.rs_rank)?0:1)} von ${a.peer_count} · Momentum: ${momentumCell(a)}</p><p>RS-Ränge je Zeitraum: 1M ${fmt(a.horizon_percentiles['1m'])} × 40 % · 3M ${fmt(a.horizon_percentiles['3m'])} × 30 % · 6M ${fmt(a.horizon_percentiles['6m'])} × 30 %.</p><p>Rang vor ${a.momentum_lookback_sessions} Handelstagen (${escape(a.momentum_comparison_date)}): ${fmt(a.previous_rs_rank,Number.isInteger(a.previous_rs_rank)?0:1)}. Positive Rangveränderung bedeutet aufgestiegen. Verglichen wird derselbe ETF-Kreis mit derselben Formel.</p><p>Der ETF-Score ist unabhängig von Anzahl, Gewichtung und Kursabdeckung der unten aufgeführten Aktien.</p>${missingYear?`<p>Bei ${missingYear} Aktien fehlt die 12M-Rendite. Ihr separater Aktien-RS verwendet 1M/3M/6M mit normierten Gewichten; er fließt nicht in den ETF-Score ein.</p>`:''}</div>`:'';
  return `<div class="theme-members"><h3>Positionen des primären ETFs ${escape(group.primary)}</h3>${scope}${history}<p>Bestand: ${escape(h.as_of_date)}${h.fresh?'':' · Älterer Bestand, nur Zusatzinformation'} · ${group.members.length} Positionen einschließlich ausgewiesener Kasse/Nebenpositionen. Daten: ${safeLink(h.provider_url,'ETFIQ')} nach ${safeLink(h.issuer_url,h.issuer??'ETF-Anbieter')}. Separate Bestandsquelle, nicht Massive.</p>${diagnostics}<div class="table-scroll"><table class="theme-member-table"><thead><tr><th>Ticker / Titel</th><th>ETF-Gewicht</th><th>Kurs USD</th><th>1M</th><th>3M</th><th>6M</th><th>Aktien-RS</th><th>Abstand EMA10</th><th>Abstand EMA20</th><th>Daten</th></tr></thead><tbody>${group.members.map(m=>`<tr><td><strong>${escape(m.symbol)}</strong><small>${escape(m.name)}</small></td><td>${fmt(m.weight_pct,2)} %</td><td>${fmt(m.close,2)}</td>${['1m','3m','6m'].map(h=>`<td class="${tone(m.returns_pct?.[h])}">${signed(m.returns_pct?.[h],' %')}</td>`).join('')}<td>${fmt(m.structural_rs)}</td><td class="${tone(m.ema10_distance_pct)}">${signed(m.ema10_distance_pct,' %')}</td><td class="${tone(m.ema20_distance_pct)}">${signed(m.ema20_distance_pct,' %')}</td><td>${!m.is_equity?'Nebenposition':m.price_status==='available'?escape(m.as_of_date):'Keine US-Kurshistorie'}</td></tr>`).join('')}</tbody></table></div><p>ETF-Gewichte zeigen die Fondspositionen. Die Titelliste ist Zusatzinformation und beeinflusst den ETF-RS-Score nicht. Ausländische Börsenkürzel werden nicht automatisch auf US-Ticker umgebogen.</p></div>`;
}
export function renderSummary(data,body){
  const available=data.groups.filter(g=>g.category==='theme');
  const scored=selectGroups(data,{sort:'score'}).filter(g=>data.narrative_groups?.[g.id]?.assessment?.rs_score!=null);
  const ready=selectGroups(data).filter(g=>data.products[g.primary].returns_pct?.['1m']!=null);
  body.innerHTML=(scored.length?scored:ready.length?ready:available).slice(0,5).map(g=>`<tr><td>${escape(g.name)}</td><td>${escape(g.primary)}</td><td class="${tone(data.products[g.primary].returns_pct['1m'])}">${signed(data.products[g.primary].returns_pct['1m'],' %')}</td><td>${fmt(data.narrative_groups?.[g.id]?.assessment?.rs_score)}</td><td>${momentumCell(data.narrative_groups?.[g.id]?.assessment)}</td></tr>`).join('');
}

export function installEtfMonitor(){
  const $=id=>document.getElementById(id);
  const state={category:'all',query:'',sort:'score',descending:true};
  const openGroups=new Set();
  fetchMonitor().then(data=>{
    const sectors=data.groups.filter(g=>g.category==='sector').length,themes=data.scoring_coverage;
    $('etfCoverage').textContent=`${data.meta.product_count} Referenzprodukte · ${sectors} Sektoren · ${themes.total_themes} Branchen-/Themengruppen · Stand ${data.meta.as_of_date}`;
    $('etfDataStatus').textContent=`${data.meta.quotes_available}/${data.meta.product_count} Schlusskurse · ${data.meta.ready_histories}/${data.meta.product_count} bereinigte Historien · ${themes.ready_themes}/${themes.total_themes} Themen mit ETF-RS-Score.${themes.pending_history.length?' Noch nicht genügend Historie: '+themes.pending_history.join(', ')+'.':''} Thema anklicken für Titel, Bestandsdatum und Datenabdeckung. Fehlende Werte bleiben „—“.`;
    $('etfCategories').innerHTML=monitorCategories.map(c=>`<button type="button" data-etf-category="${c.id}" aria-pressed="${c.id==='all'}">${escape(c.name)} <span>${data.groups.filter(g=>c.id==='all'||g.category===c.id).length}</span></button>`).join('');
    const map=installMomentumMap($('momentumMap'),data,id=>{
      openGroups.add(id);render();
      const row=document.querySelector(`[data-group-id="${id}"]`);
      const target=row?.querySelector('[data-theme-id]')??row;
      target?.focus({preventScroll:true});
      row?.scrollIntoView({block:'start',behavior:window.matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});
    });
    function productCells(symbol){const p=data.products[symbol];return `<td>${escape(symbol)}</td><td>${fmt(p.close,2)}</td>${['1w','1m','3m','6m'].map(h=>`<td class="${tone(p.returns_pct[h])}">${signed(p.returns_pct[h],' %')}</td>`).join('')}<td class="${tone(p.outperformance_spy_pp['1m'])}">${signed(p.outperformance_spy_pp['1m'],' PP')}</td>`;}
    function render(){
      const rows=selectGroups(data,state),categoryGroups=data.groups.filter(g=>state.category==='all'||g.category===state.category),total=categoryGroups.length;
      $('momentumMapCard').hidden=false;
      map.update(rows,categoryGroups);
      $('narrativeCount').textContent=`${rows.length} von ${total} Gruppen · Rendite des primären Referenzprodukts. Vergleichsprodukte zählen nicht als zusätzliche Gruppe.`;
      document.querySelectorAll('[data-etf-category]').forEach(b=>{const selected=b.dataset.etfCategory===state.category;b.classList.toggle('selected',selected);b.setAttribute('aria-pressed',String(selected));});
      document.querySelectorAll('[data-etf-sort]').forEach(b=>b.parentElement.setAttribute('aria-sort',b.dataset.etfSort===state.sort?(state.descending?'descending':'ascending'):'none'));
      $('narrativeRows').innerHTML=rows.map(g=>{
        const detail=data.narrative_groups[g.id],expandable=['theme','sector'].includes(g.category),open=openGroups.has(g.id);
        return `<tr data-group-id="${g.id}" tabindex="-1"><td>${expandable?`<button class="theme-toggle" data-theme-id="${g.id}" aria-expanded="${open}" aria-controls="members-${g.id}">${open?'▾':'▸'} ${escape(g.name)}</button>`:`<strong>${escape(g.name)}</strong>`}${g.comparisons.length?`<details class="etf-comparisons"><summary>${g.comparisons.length} ${g.comparisons.length===1?'Vergleichsprodukt':'Vergleichsprodukte'}</summary><div class="table-scroll"><table aria-label="Vergleichsprodukte ${escape(g.name)}"><thead><tr><th>Referenz</th><th>Kurs USD</th><th>1W</th><th>1M</th><th>3M</th><th>6M</th><th>vs. SPY 1M</th></tr></thead><tbody>${g.comparisons.map(s=>'<tr>'+productCells(s)+'</tr>').join('')}</tbody></table></div></details>`:''}</td>${productCells(g.primary)}<td>${fmt(detail?.assessment?.rs_score)}${detail?.assessment?.status==='insufficient_history'?'<small>Historie noch zu kurz</small>':detail?.assessment?`<small>Rang ${fmt(detail.assessment.rs_rank,Number.isInteger(detail.assessment.rs_rank)?0:1)} / ${detail.assessment.peer_count}</small>`:''}</td><td>${momentumCell(detail?.assessment)}</td><td>${momentumCell(detail?.assessment,20)}</td></tr>${expandable?`<tr id="members-${g.id}" class="theme-member-row" ${open?'':'hidden'}><td colspan="11">${open?renderMembers(detail):''}</td></tr>`:''}`;
      }).join('')||'<tr><td colspan="11">Keine passenden Gruppen.</td></tr>';
    }
    $('etfCategories').addEventListener('click',event=>{const button=event.target.closest('[data-etf-category]');if(button){state.category=button.dataset.etfCategory;render();}});
    $('narrativeSearch').addEventListener('input',event=>{state.query=event.target.value;render();});
    $('narrativeRows').addEventListener('click',event=>{const button=event.target.closest('[data-theme-id]');if(button){const id=button.dataset.themeId;const open=button.getAttribute('aria-expanded')!=='true';button.setAttribute('aria-expanded',String(open));const panel=$('members-'+id);panel.hidden=!open;if(open){openGroups.add(id);panel.firstElementChild.innerHTML=renderMembers(data.narrative_groups[id]);}else{openGroups.delete(id);}button.textContent=(open?'▾ ':'▸ ')+data.narrative_groups[id].name;}});
    document.querySelectorAll('[data-etf-sort]').forEach(b=>b.addEventListener('click',()=>{state.descending=state.sort===b.dataset.etfSort?!state.descending:true;state.sort=b.dataset.etfSort;render();}));
    render();
  }).catch(()=>{$('etfDataStatus').textContent='Die ETF-Daten konnten nicht geladen werden.';$('momentumMap').textContent='Die Momentum-Map konnte nicht geladen werden.';$('narrativeRows').innerHTML='<tr><td colspan="11">Keine ETF-Ergebnisse verfügbar.</td></tr>';});
}
