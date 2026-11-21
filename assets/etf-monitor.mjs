import {fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261121e';

export function validateMonitor(data){
  if(data?.meta?.selection_id!=='original-92-v1'||data.meta.product_count!==92||!Array.isArray(data.groups)||!data.products)throw new Error('Ungültige ETF-Auswahl');
  const symbols=data.groups.flatMap(g=>[g.primary,...g.comparisons]);
  if(new Set(symbols).size!==92||symbols.length!==92||symbols.some(s=>!data.products[s]||data.products[s].as_of_date!==data.meta.as_of_date))throw new Error('Gemischte ETF-Auswahl oder Handelstage');
  return data;
}
export async function fetchMonitor(){
  const responses=await Promise.all(['data/etf_monitor.json','data/etf_narratives.json'].map(url=>fetch(url,{cache:'no-cache'})));
  if(responses.some(r=>!r.ok))throw new Error('ETF-Daten nicht verfügbar');
  const [data,narratives]=await Promise.all(responses.map(r=>r.json()));
  validateMonitor(data);
  if(narratives.meta?.legacy_memberships_used!==false||narratives.meta?.methodology_id!=='etf-holdings-structural-v2'||narratives.meta.as_of_date!==data.meta.as_of_date||narratives.meta.eod_version!==data.meta.eod_version)throw new Error('Gemischte Narrative-Versionen');
  return {...data,narrative_groups:Object.fromEntries(narratives.groups.map(g=>[g.id,g])),scoring:narratives.scoring,environment:narratives.environment};
}
export function selectGroups(data,{category='theme',query='',sort='1m',descending=true}={}){
  const needle=query.trim().toLocaleLowerCase('de');
  const value=g=>sort==='name'?g.name:sort==='score'?data.narrative_groups?.[g.id]?.assessment?.structural_score:sort==='close'?data.products[g.primary].close:data.products[g.primary].returns_pct?.[sort];
  return data.groups.filter(g=>(category==='all'||g.category===category)&&(!needle||`${g.name} ${g.primary} ${g.comparisons.join(' ')}`.toLocaleLowerCase('de').includes(needle))).sort((a,b)=>{
    const av=value(a),bv=value(b);
    if(sort==='name')return av.localeCompare(bv,'de')*(descending?-1:1);
    if(av==null)return bv==null?a.name.localeCompare(b.name,'de'):1;
    if(bv==null)return -1;
    return (av-bv)*(descending?-1:1)||a.name.localeCompare(b.name,'de');
  });
}
const reasonLabels={incomplete_holdings:'Bestandsliste unvollständig',stale_holdings:'Bestandsliste zu alt',too_few_members:'Zu wenige auswertbare Titel',insufficient_member_coverage:'Titelabdeckung unter 80 %',insufficient_weight_coverage:'Gewichtsabdeckung unter 80 %',missing_etf_history:'ETF-Historie fehlt'};
export function renderMembers(group){
  if(!group?.holdings)return '<p class="section-note">Für diese Gruppe liegt noch keine datierte Bestandsliste vor. Alte Aktien-Zuordnungen werden nicht verwendet.</p>';
  const h=group.holdings,a=group.assessment;
  const missingYear=group.members.filter(m=>m.structural_rs!=null&&!m.structural_rs_horizons?.includes('12m')).length;
  const safeLink=(url,label)=>/^https:\/\//.test(url??'')?`<a href="${escape(url)}" target="_blank" rel="noopener noreferrer">${escape(label)}</a>`:escape(label);
  const diagnostics=a?`<div class="theme-assessment"><p><strong>Struktureller Score: ${fmt(a.structural_score)} / 100</strong> · ${a.valid_equities}/${a.total_equities} Aktien auswertbar · Titelabdeckung ${fmt(a.member_coverage_pct)} % · Gewichtsabdeckung ${fmt(a.weight_coverage_pct)} %${a.small_sample?' · Kleine Stichprobe':''}</p>${a.reasons.length?`<p>${a.reasons.map(r=>escape(reasonLabels[r]??r)).join(' · ')}</p>`:''}<p>Teilwerte: ETF-Kursstärke ${fmt(a.components.price_strength)} · Trend ${fmt(a.components.trend_participation)} · Leadership ${fmt(a.components.leadership)} · Positive Monatsrendite ${fmt(a.components.positive_month)}. Die drei Aktien-Anteile enthalten den Ausgleich für kleine Gruppen.</p>${missingYear?`<p>Bei ${missingYear} ausgewerteten Titeln fehlt die 12M-Rendite. Ihr struktureller RS verwendet die verfügbaren 1M-/3M-/6M-Ränge mit normierten Gewichten.</p>`:''}<p>Ungeglättet: Trend ${fmt(a.raw_shares_pct.trend_participation)} % · Leadership ${fmt(a.raw_shares_pct.leadership)} % · Positive Monatsrendite ${fmt(a.raw_shares_pct.positive_month)} %.</p></div>`:'';
  return `<div class="theme-members"><h3>Positionen des primären ETFs ${escape(group.primary)}</h3><p>Bestand: ${escape(h.as_of_date)}${h.fresh?'':' · Veraltet, nicht für den Score verwendet'} · ${group.members.length} Positionen einschließlich ausgewiesener Kasse/Nebenpositionen. Daten: ${safeLink(h.provider_url,'ETFIQ')} nach ${safeLink(h.issuer_url,h.issuer??'ETF-Anbieter')}. Separate Bestandsquelle, nicht Massive.</p>${diagnostics}<div class="table-scroll"><table class="theme-member-table"><thead><tr><th>Ticker / Titel</th><th>ETF-Gewicht</th><th>Kurs USD</th><th>1M</th><th>3M</th><th>6M</th><th>Strukt. RS</th><th>Abstand EMA10</th><th>Abstand EMA20</th><th>Daten</th></tr></thead><tbody>${group.members.map(m=>`<tr><td><strong>${escape(m.symbol)}</strong><small>${escape(m.name)}</small></td><td>${fmt(m.weight_pct,2)} %</td><td>${fmt(m.close,2)}</td>${['1m','3m','6m'].map(h=>`<td class="${tone(m.returns_pct?.[h])}">${signed(m.returns_pct?.[h],' %')}</td>`).join('')}<td>${fmt(m.structural_rs)}</td><td class="${tone(m.ema10_distance_pct)}">${signed(m.ema10_distance_pct,' %')}</td><td class="${tone(m.ema20_distance_pct)}">${signed(m.ema20_distance_pct,' %')}</td><td>${!m.is_equity?'Nebenposition':m.price_status==='available'?escape(m.as_of_date):'Keine US-Kurshistorie'}</td></tr>`).join('')}</tbody></table></div><p>ETF-Gewichte zeigen die Fondspositionen. Die drei Aktien-Anteile im Score zählen auswertbare Aktien gleichgewichtet; Kasse und Nebenpositionen zählen nicht. Ausländische Börsenkürzel werden nicht automatisch auf US-Ticker umgebogen.</p></div>`;
}
export function renderSummary(data,body){
  const available=data.groups.filter(g=>g.category==='theme');
  const scored=selectGroups(data,{sort:'score'}).filter(g=>data.narrative_groups?.[g.id]?.assessment?.structural_score!=null);
  const ready=selectGroups(data).filter(g=>data.products[g.primary].returns_pct?.['1m']!=null);
  body.innerHTML=(scored.length?scored:ready.length?ready:available).slice(0,5).map(g=>`<tr><td>${escape(g.name)}</td><td>${escape(g.primary)}</td><td class="${tone(data.products[g.primary].returns_pct['1m'])}">${signed(data.products[g.primary].returns_pct['1m'],' %')}</td><td>${fmt(data.narrative_groups?.[g.id]?.assessment?.structural_score)}</td></tr>`).join('');
}

export function installEtfMonitor(){
  const $=id=>document.getElementById(id);
  const state={category:'theme',query:'',sort:'score',descending:true};
  const openGroups=new Set();
  fetchMonitor().then(data=>{
    $('etfCoverage').textContent=`92 Referenzprodukte · 11 Sektoren · 45 Branchen-/Themengruppen · Stand ${data.meta.as_of_date}`;
    $('etfDataStatus').textContent=`${data.meta.quotes_available}/92 Schlusskurse · ${data.meta.ready_histories}/92 bereinigte Historien · ${data.environment.ready_themes}/45 Themen mit auswertbarem strukturellem Score. Thema anklicken für Titel, Bestandsdatum und Datenabdeckung. Fehlende Werte bleiben „—“.`;
    $('etfCategories').innerHTML=data.categories.map(c=>`<button type="button" data-etf-category="${c.id}" aria-pressed="${c.id==='theme'}">${escape(c.name)} <span>${c.expected_products}</span></button>`).join('');
    function productCells(symbol){const p=data.products[symbol];return `<td>${escape(symbol)}</td><td>${fmt(p.close,2)}</td>${['1w','1m','3m','6m'].map(h=>`<td class="${tone(p.returns_pct[h])}">${signed(p.returns_pct[h],' %')}</td>`).join('')}<td class="${tone(p.outperformance_spy_pp['1m'])}">${signed(p.outperformance_spy_pp['1m'],' PP')}</td>`;}
    function render(){
      const rows=selectGroups(data,state),total=data.groups.filter(g=>g.category===state.category).length;
      $('narrativeCount').textContent=`${rows.length} von ${total} Gruppen · Rendite des primären Referenzprodukts. Vergleichsprodukte zählen nicht als zusätzliche Gruppe.`;
      document.querySelectorAll('[data-etf-category]').forEach(b=>{const selected=b.dataset.etfCategory===state.category;b.classList.toggle('selected',selected);b.setAttribute('aria-pressed',String(selected));});
      document.querySelectorAll('[data-etf-sort]').forEach(b=>b.parentElement.setAttribute('aria-sort',b.dataset.etfSort===state.sort?(state.descending?'descending':'ascending'):'none'));
      $('narrativeRows').innerHTML=rows.map(g=>{
        const detail=data.narrative_groups[g.id],expandable=['theme','sector'].includes(g.category),open=openGroups.has(g.id);
        return `<tr><td>${expandable?`<button class="theme-toggle" data-theme-id="${g.id}" aria-expanded="${open}" aria-controls="members-${g.id}">${open?'▾':'▸'} ${escape(g.name)}</button>`:`<strong>${escape(g.name)}</strong>`}${g.comparisons.length?`<details class="etf-comparisons"><summary>${g.comparisons.length} ${g.comparisons.length===1?'Vergleichsprodukt':'Vergleichsprodukte'}</summary><div class="table-scroll"><table aria-label="Vergleichsprodukte ${escape(g.name)}"><thead><tr><th>Referenz</th><th>Kurs USD</th><th>1W</th><th>1M</th><th>3M</th><th>6M</th><th>vs. SPY 1M</th></tr></thead><tbody>${g.comparisons.map(s=>'<tr>'+productCells(s)+'</tr>').join('')}</tbody></table></div></details>`:''}</td>${productCells(g.primary)}<td>${fmt(detail?.assessment?.structural_score)}</td></tr>${expandable?`<tr id="members-${g.id}" class="theme-member-row" ${open?'':'hidden'}><td colspan="9">${open?renderMembers(detail):''}</td></tr>`:''}`;
      }).join('')||'<tr><td colspan="9">Keine passenden Gruppen.</td></tr>';
    }
    $('etfCategories').addEventListener('click',event=>{const button=event.target.closest('[data-etf-category]');if(button){state.category=button.dataset.etfCategory;render();}});
    $('narrativeSearch').addEventListener('input',event=>{state.query=event.target.value;render();});
    $('narrativeRows').addEventListener('click',event=>{const button=event.target.closest('[data-theme-id]');if(button){const id=button.dataset.themeId;const open=button.getAttribute('aria-expanded')!=='true';button.setAttribute('aria-expanded',String(open));const panel=$('members-'+id);panel.hidden=!open;if(open){openGroups.add(id);panel.firstElementChild.innerHTML=renderMembers(data.narrative_groups[id]);}else{openGroups.delete(id);}button.textContent=(open?'▾ ':'▸ ')+data.narrative_groups[id].name;}});
    document.querySelectorAll('[data-etf-sort]').forEach(b=>b.addEventListener('click',()=>{state.descending=state.sort===b.dataset.etfSort?!state.descending:true;state.sort=b.dataset.etfSort;render();}));
    render();
  }).catch(()=>{$('etfDataStatus').textContent='Die ETF-Daten konnten nicht geladen werden.';$('narrativeRows').innerHTML='<tr><td colspan="8">Keine ETF-Ergebnisse verfügbar.</td></tr>';});
}
