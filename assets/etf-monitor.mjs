import {installTickerHover} from './ticker-hover-chart.mjs?v=20261216e';
import {installLeaders} from './leader-stalk.mjs?v=202612r4';
import {installRelativeSetups} from './relative-setups.mjs?v=202612r4';
import {fmt as formatNumber,signed as signedNumber,tone,escape} from './dashboard-charts.mjs?v=20261208d';
import {finite,optionalNumber} from './market-context.mjs?v=20261208d';
const fmt=(value,digits=1)=>finite(value)?formatNumber(value,digits):'';
const signed=(value,suffix='')=>finite(value)?signedNumber(value,suffix):'';
import {installMomentumMap} from './momentum-map.mjs?v=202612r1';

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
  if(!finite(places))return '';
  const n=places,digits=Number.isInteger(n)?0:1;
  return `<span class="${tone(n)}">${n>0?'+':''}${fmt(n,digits)} Pl.</span><small>${signed(speed,' / Handelstag')}</small>`;
}

const memberDate=m=>!m.is_equity?'Nebenposition':m.price_status==='available'?(m.as_of_date??''):'Keine US-Kurshistorie';
const memberColumns=[
  {key:'symbol',label:'Ticker',value:m=>m.symbol,text:true},
  {key:'name',label:'Titel',value:m=>m.name,text:true},
  {key:'weight',label:'ETF-Gewicht',value:m=>m.weight_pct},
  {key:'close',label:'Kurs USD',value:m=>m.close},
  ...['1m','3m','6m'].map(key=>({key,label:key.toUpperCase(),value:m=>m.returns_pct?.[key]})),
  {key:'rs',label:'Aktien-RS',value:m=>m.structural_rs},
  {key:'ema10',label:'Abstand EMA10',value:m=>m.ema10_distance_pct},
  {key:'ema20',label:'Abstand EMA20',value:m=>m.ema20_distance_pct},
  {key:'date',label:'Daten',value:memberDate,text:true},
];
const productColumns=[
  {key:'symbol',label:'Referenz',value:p=>p.symbol,text:true},
  {key:'close',label:'Kurs USD',value:p=>p.close},
  ...['1w','1m','3m','6m'].map(key=>({key,label:key.toUpperCase(),value:p=>p.returns_pct?.[key]})),
  {key:'spy',label:'vs. SPY 1M',value:p=>p.outperformance_spy_pp?.['1m']},
];

export function sortDetailRows(rows,column,descending){
  if(!column)return rows;
  const {value,text}=column, direction=descending?-1:1;
  const present=v=>text?typeof v==='string'&&v.trim().length>0:finite(v);
  return [...rows].sort((a,b)=>{
    const av=value(a),bv=value(b);
    if(!present(av))return present(bv)?1:0;
    if(!present(bv))return -1;
    return direction*(text?av.localeCompare(bv,'de',{numeric:true}):av-bv);
  });
}

function detailHeaders(columns,order){
  return columns.map(({key,label})=>`<th scope="col"${order?.key===key?` aria-sort="${order.descending?'descending':'ascending'}"`:''}><button type="button" data-detail-sort="${key}">${label}</button></th>`).join('');
}

function memberRows(members,order){
  const column=memberColumns.find(c=>c.key===order?.key);
  return sortDetailRows(members,column,order?.descending).map(m=>`<tr><td><strong>${escape(m.symbol)}</strong></td><td>${escape(m.name)}</td><td>${optionalNumber(m.weight_pct,{digits:2,suffix:" %"})}</td><td>${fmt(m.close,2)}</td>${['1m','3m','6m'].map(h=>`<td class="${tone(m.returns_pct?.[h])}">${signed(m.returns_pct?.[h],' %')}</td>`).join('')}<td>${fmt(m.structural_rs)}</td><td class="${tone(m.ema10_distance_pct)}">${signed(m.ema10_distance_pct,' %')}</td><td class="${tone(m.ema20_distance_pct)}">${signed(m.ema20_distance_pct,' %')}</td><td>${escape(memberDate(m))}</td></tr>`).join('');
}

export function renderMembers(group,order){
  if(!group?.holdings)return '<p>Keine Bestandsdaten verfügbar.</p>';
  const h=group.holdings,a=group.assessment;
  const safeLink=(url,label)=>/^https:\/\//.test(url??'')?`<a href="${escape(url)}" target="_blank" rel="noopener noreferrer">${escape(label)}</a>`:escape(label);
  const diagnostics=finite(a?.rs_score)?`<div class="theme-assessment"><p><strong>RS-Score: ${fmt(a.rs_score)}</strong> · Rang ${fmt(a.rs_rank,Number.isInteger(a.rs_rank)?0:1)} / ${a.peer_count} · ${momentumCell(a)}</p></div>`:'';
  return `<div class="theme-members"><h3>Positionen des primären ETFs ${escape(group.primary)}</h3><p>Bestand: ${escape(h.as_of_date)}${h.fresh?'':' · älterer Bestand'} · ${group.members.length} Positionen · Quelle: ${safeLink(h.provider_url,'ETFIQ')} nach ${safeLink(h.issuer_url,h.issuer??'ETF-Anbieter')}.</p>${diagnostics}<div class="table-scroll"><table class="theme-member-table" data-detail-kind="members" data-detail-group="${escape(group.id)}"><thead><tr>${detailHeaders(memberColumns,order)}</tr></thead><tbody>${memberRows(group.members,order)}</tbody></table></div></div>`;
}
export function renderSummary(data,body){
  const scored=selectGroups(data,{sort:'score'}).filter(g=>data.narrative_groups?.[g.id]?.assessment?.rs_score!=null);
  const ready=selectGroups(data).filter(g=>data.products[g.primary].returns_pct?.['1m']!=null);
  body.innerHTML=(scored.length?scored:ready).slice(0,5).map(g=>`<tr><td>${escape(g.name)}</td><td>${escape(g.primary)}</td><td class="${tone(data.products[g.primary].returns_pct['1m'])}">${signed(data.products[g.primary].returns_pct['1m'],' %')}</td><td>${fmt(data.narrative_groups?.[g.id]?.assessment?.rs_score)}</td><td>${momentumCell(data.narrative_groups?.[g.id]?.assessment)}</td></tr>`).join('');
  const card=body.closest?.('.card');if(card)card.hidden=!body.innerHTML;
}

export function installEtfMonitor(){
  const $=id=>document.getElementById(id);
  const state={category:'all',query:'',sort:'score',descending:true};
  const openGroups=new Set();
  const memberOrders=new Map(), comparisonOrders=new Map();
  const panels={bubbles:$('bubbles'),leaders:$('leaders'),'inside-day':$('relative-inside-day'),pullback:$('relative-pullback')};
  const showSetup=installRelativeSetups(panels);
  const tabs=[...document.querySelectorAll('[data-rs-view]')];
  let view='bubbles',drawLeaders;
  for(const tab of tabs)tab.addEventListener('click',()=>{
    view=tab.dataset.rsView;
    for(const [key,panel] of Object.entries(panels))panel.hidden=key!==view;
    for(const button of tabs){
      const selected=button===tab;
      button.classList.toggle('selected',selected);
      button.setAttribute('aria-pressed',String(selected));
    }
    if(view==='leaders')drawLeaders?.();
    else showSetup(view);
  });
  fetchMonitor().then(data=>{
    drawLeaders=installLeaders(data);
    if(view==='leaders')drawLeaders();
    const popover=document.createElement('aside');
    popover.className='ticker-chart-popover bubble-chart';
    popover.hidden=true;
    document.body.append(popover);
    installTickerHover({container:$('narratives'),popover,getMeta:()=>data.meta,compact:true});
    const sectors=data.groups.filter(g=>g.category==='sector').length,themes=data.scoring_coverage;
    $('etfCoverage').textContent=`${sectors} Sektoren · ${themes.total_themes} Themen`;
    $('etfDataStatus').textContent=`${themes.ready_themes}/${themes.total_themes} Themen mit RS-Score`;
    $('etfCategories').innerHTML=monitorCategories.map(c=>`<button type="button" data-etf-category="${c.id}" aria-pressed="${c.id==='all'}">${escape(c.name)} <span>${data.groups.filter(g=>c.id==='all'||g.category===c.id).length}</span></button>`).join('');
    let excluded=new Set();
    function syncHidden(ids){
      excluded=ids;
      $('narrativeRows').querySelectorAll('[data-toggle-map]').forEach(box=>{
        box.checked=!ids.has(box.dataset.toggleMap);
      });
    }
    const map=installMomentumMap($('momentumMap'),data,id=>{
      openGroups.add(id);render();
      const row=document.querySelector(`[data-group-id="${id}"]`);
      const target=row?.querySelector('[data-theme-id]')??row;
      target?.focus({preventScroll:true});
      row?.scrollIntoView({block:'start',behavior:window.matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});
    },syncHidden);
    function productCells(symbol){const p=data.products[symbol];return `<td>${escape(symbol)}</td><td>${fmt(p.close,2)}</td>${['1w','1m','3m','6m'].map(h=>`<td class="${tone(p.returns_pct[h])}">${signed(p.returns_pct[h],' %')}</td>`).join('')}<td class="${tone(p.outperformance_spy_pp['1m'])}">${signed(p.outperformance_spy_pp['1m'],' PP')}</td>`;}
    function comparisonRows(group,order){
      const column=productColumns.find(c=>c.key===order?.key);
      return sortDetailRows(group.comparisons.map(symbol=>data.products[symbol]),column,order?.descending)
        .map(p=>`<tr>${productCells(p.symbol)}</tr>`).join('');
    }
    function sortDetailTable(button){
      const table=button.closest('[data-detail-kind]'),id=table.dataset.detailGroup;
      const members=table.dataset.detailKind==='members';
      const columns=members?memberColumns:productColumns;
      const orders=members?memberOrders:comparisonOrders;
      const key=button.dataset.detailSort,column=columns.find(c=>c.key===key);
      const previous=orders.get(id);
      const order={key,descending:previous?.key===key?!previous.descending:!column.text};
      orders.set(id,order);
      for(const th of table.tHead.rows[0].cells)th.removeAttribute('aria-sort');
      button.parentElement.setAttribute('aria-sort',order.descending?'descending':'ascending');
      table.tBodies[0].innerHTML=members?memberRows(data.narrative_groups[id].members,order)
        :comparisonRows(groupsById.get(id),order);
    }
    const groupsById=new Map(data.groups.map(group=>[group.id,group]));
    function render(){
      const rows=selectGroups(data,state),categoryGroups=data.groups.filter(g=>state.category==='all'||g.category===state.category),total=categoryGroups.length;
      $('momentumMapCard').hidden=false;
      map.update(rows,categoryGroups,state.category!=='all'||Boolean(state.query.trim()));
      $('narrativeCount').textContent=`${rows.length} von ${total} Gruppen`;
      document.querySelectorAll('[data-etf-category]').forEach(b=>{const selected=b.dataset.etfCategory===state.category;b.classList.toggle('selected',selected);b.setAttribute('aria-pressed',String(selected));});
      document.querySelectorAll('[data-etf-sort]').forEach(b=>b.parentElement.setAttribute('aria-sort',b.dataset.etfSort===state.sort?(state.descending?'descending':'ascending'):'none'));
      $('narrativeRows').innerHTML=rows.map(g=>{
        const detail=data.narrative_groups[g.id],comparisonOrder=comparisonOrders.get(g.id),expandable=['theme','sector'].includes(g.category),open=openGroups.has(g.id);
        return `<tr data-group-id="${g.id}" tabindex="-1"><td><input type="checkbox" class="map-visible" data-toggle-map="${escape(g.id)}" aria-label="${escape(g.name)} in der Map anzeigen" title="In der Map anzeigen">${expandable?`<button class="theme-toggle" data-theme-id="${g.id}" aria-expanded="${open}" aria-controls="members-${g.id}">${open?'▾':'▸'} ${escape(g.name)}</button>`:`<strong>${escape(g.name)}</strong>`}${g.comparisons.length?`<details class="etf-comparisons"><summary>${g.comparisons.length} ${g.comparisons.length===1?'Vergleichsprodukt':'Vergleichsprodukte'}</summary><div class="table-scroll"><table data-detail-kind="comparison" data-detail-group="${escape(g.id)}" aria-label="Vergleichsprodukte ${escape(g.name)}"><thead><tr>${detailHeaders(productColumns,comparisonOrder)}</tr></thead><tbody>${comparisonRows(g,comparisonOrder)}</tbody></table></div></details>`:''}</td>${productCells(g.primary)}<td>${fmt(detail?.assessment?.rs_score)}${detail?.assessment?.status==='insufficient_history'?'<small>Historie noch zu kurz</small>':detail?.assessment?`<small>Rang ${fmt(detail.assessment.rs_rank,Number.isInteger(detail.assessment.rs_rank)?0:1)} / ${detail.assessment.peer_count}</small>`:''}</td><td>${momentumCell(detail?.assessment)}</td><td>${momentumCell(detail?.assessment,20)}</td></tr>${expandable?`<tr id="members-${g.id}" class="theme-member-row" ${open?'':'hidden'}><td colspan="11">${open?renderMembers(detail,memberOrders.get(g.id)):''}</td></tr>`:''}`;
      }).join('')||'<tr><td colspan="11">Keine passenden Gruppen.</td></tr>';
      syncHidden(excluded);
    }
    $('etfCategories').addEventListener('click',event=>{const button=event.target.closest('[data-etf-category]');if(button){state.category=button.dataset.etfCategory;render();}});
    $('narrativeSearch').addEventListener('input',event=>{state.query=event.target.value;render();});
    $('narrativeRows').addEventListener('click',event=>{const toggle=event.target.closest('[data-toggle-map]');
      if(toggle)return map.toggle(toggle.dataset.toggleMap);
      const sortButton=event.target.closest('[data-detail-sort]');
      if(sortButton)return sortDetailTable(sortButton);
      const button=event.target.closest('[data-theme-id]');
      if(!button&&!event.target.closest('details,a,button')){
        const row=event.target.closest('[data-group-id]');
        if(row&&!excluded.has(row.dataset.groupId))map.select(row.dataset.groupId);
      }
      if(button){const id=button.dataset.themeId;const open=button.getAttribute('aria-expanded')!=='true';button.setAttribute('aria-expanded',String(open));if(!excluded.has(id))map.select(id,open);const panel=$('members-'+id);panel.hidden=!open;if(open){openGroups.add(id);panel.firstElementChild.innerHTML=renderMembers(data.narrative_groups[id],memberOrders.get(id));}else{openGroups.delete(id);}button.textContent=(open?'▾ ':'▸ ')+data.narrative_groups[id].name;}});
    document.querySelectorAll('[data-etf-sort]').forEach(b=>b.addEventListener('click',()=>{state.descending=state.sort===b.dataset.etfSort?!state.descending:true;state.sort=b.dataset.etfSort;render();}));
    render();
  }).catch(()=>{$('etfDataStatus').textContent='Die ETF-Daten konnten nicht geladen werden.';$('momentumMap').textContent='Die Momentum-Map konnte nicht geladen werden.';$('narrativeRows').innerHTML='<tr><td colspan="11">Keine ETF-Ergebnisse verfügbar.</td></tr>';});
}
