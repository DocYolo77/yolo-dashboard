import {installEtfMonitor} from './etf-monitor.mjs?v=20261128b';
import {loadOverview,fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261128b';
import {calculatePosition} from './trade-calculator.mjs?v=20261128b';
const $=id=>document.getElementById(id);
const metric=(label,value,note='')=>`<article class="card"><h2>${escape(label)}</h2><div class="metric-value">${escape(value)}</div><p class="metric-description">${escape(note)}</p></article>`;
const list=rows=>`<dl class="metric-list">${rows.map(([k,v])=>`<dt>${escape(k)}</dt><dd>${escape(v)}</dd>`).join('')}</dl>`;
function calculator(){
  try{
    const currency=$('calcCurrency').value;
    const result=calculatePosition({equity:Number($('calcEquity').value),riskPct:Number($('calcRisk').value),entry:Number($('calcEntry').value),stop:Number($('calcStop').value),fx:Number($('calcFx').value),currency,direction:$('calcDirection').value,mode:$('calcMode').value});
    $('calcFx').disabled=currency==='EUR';$('calcError').textContent=result.shares?'':'Das Risikobudget reicht nicht für eine Aktie.';
    const cells=[['Stückzahl',fmt(result.shares,0)],['Risikobudget',fmt(result.budget,2)+' EUR'],['Positionswert',fmt(result.positionValue,2)+' '+currency],['Risiko je Stück',fmt(result.riskPerShare,2)+' '+currency],['Anteil am Konto',fmt(result.accountPct,1)+' %'],['Risiko am Stop-System',fmt(result.actualRisk,2)+' EUR']];
    $('calculatorResults').innerHTML=cells.map(([k,v])=>`<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
    $('calculatorStops').innerHTML=result.stops.map((s,i)=>`<tr><td>Stop ${i+1}</td><td>${fmt(s.price,2)} ${currency}</td><td>${fmt(s.quantity,0)}</td><td>${fmt(s.percent)} %</td><td class="${tone(s.pnl)}">${signed(s.pnl)} EUR</td></tr>`).join('');
    $('calculatorTargets').innerHTML=result.targets.map(t=>`<div><p class="metric-description">${t.r}R</p><p>${t.price>0?fmt(t.price,2)+' '+currency:'Nicht erreichbar (Kurs ≤ 0)'}</p><p class="positive">${t.price>0?signed(t.pnl)+' EUR':'—'}</p></div>`).join('');
  }catch(error){$('calcError').textContent=error.message;for(const id of ['calculatorResults','calculatorStops','calculatorTargets'])$(id).innerHTML='';}
}
if(typeof document!=='undefined'){
  document.querySelectorAll('.sizer-inputs input,.sizer-inputs select').forEach(el=>{el.addEventListener('input',calculator);el.addEventListener('change',calculator);});calculator();
  const activate=()=>{
    const sections=[...document.querySelectorAll('.dashboard-section')];
    const requested=location.hash.slice(1);
    const current=sections.find(section=>section.id===requested)??sections[0];
    for(const section of sections)section.hidden=section!==current;
    document.querySelectorAll('.topbar nav a').forEach(a=>{
      const active=a.getAttribute('href')==='dashboard-details.html#'+current.id;
      a.classList.toggle('active',active);
      if(active)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
    });
    document.title=current.querySelector('h1,h2').textContent+' · YOLO Dashboard 2.0';
    window.scrollTo(0,0);
  };
  window.addEventListener('hashchange',activate);activate();
  installEtfMonitor();
  loadOverview().then(data=>{
    $('detailsDate').textContent=`Daten: ${data.meta.as_of_date} · EOD`;
    const r=data.regime,h=data.health;
    const componentNames={breadth:'Themenbreite',momentum:'Markt-Momentum',narrative_environment:'ETF-Themenumfeld'};
    $('regimePanels').innerHTML=metric('Market Regime',fmt(r.score)+' / 100',r.data_status!=='ready'?'Gesamtwert offen: ETF-Eingaben sind noch unvollständig.':`${r.state} · ETF-Basis${r.score_delta==null?'':` · Veränderung ${signed(r.score_delta)} Punkte`}`)+Object.entries(r.components??{}).map(([key,c])=>`<article class="card"><h2>${componentNames[key]??escape(key)}</h2><div class="metric-value">${fmt(c.score)}</div><div class="score-track"><i style="width:${Math.max(0,Math.min(100,c.score??0))}%"></i></div>${list(Object.entries(c).filter(([k,v])=>k!=='score'&&typeof v==='number').map(([k,v])=>[({pct_above_ema10:'Über EMA10',pct_above_ema20:'Über EMA20',pct_above_sma50:'Über SMA50',pct_positive_1w:'Positive 1W-Rendite',pct_positive_1m:'Positive 1M-Rendite',pct_positive_thrust_1w:'Positiver Thrust 1W',pct_positive_3m:'Positive 3M-Rendite',total_etfs:'ETFs in der Berechnung',avg_structural_score:'Ø Struktureller Score',avg_trend_participation:'Ø Trendbeteiligung',avg_structural_leadership_pct:'Ø Leadership',avg_breadth_pct_positive_1m:'Ø Positive Rendite 1M',ready_themes:'Auswertbare Themen',total_themes:'Themen insgesamt',coverage_pct:'Themenabdeckung (%)'})[k]??k,fmt(v)]))}</article>`).join('')+metric('VIX',fmt(r.vix?.price,2),`Veränderung 1T: ${signed(r.vix?.d1_pct,' %')} · Einordnung, kein Score-Bestandteil`);
    $('benchmarkStructure').innerHTML='<thead><tr><th>ETF</th><th>Kurs USD</th><th>EMA10</th><th>EMA20</th><th>SMA50</th><th>SMA200</th></tr></thead><tbody>'+Object.entries(data.benchmarks??{}).map(([s,b])=>`<tr><td>${escape(s)}</td><td>${fmt(b.c,2)}</td>${['ema10','ema20','sma50','sma200'].map(k=>{const value=b[k]>0?(b.c/b[k]-1)*100:null;return `<td class="${tone(value)}">${signed(value,' %')}</td>`;}).join('')}</tr>`).join('')+'</tbody>';
    const names={futures:'US Futures',europe:'Europa',global:'Globale Indizes',crypto:'Krypto',commodities:'Rohstoffe'};
    $('globalDate').textContent=`Markttabellen: Snapshot erzeugt ${data.meta.snapshot_updated_at??'unbekannt'}. Diese separaten Märkte haben eigene Handelszeiten; der Zeitstempel bestätigt keinen gemeinsamen Schlusskurs.`;
    $('globalMarkets').innerHTML=Object.entries(names).map(([key,title])=>`<article class="card"><h2>${title}</h2><div class="table-scroll"><table><thead><tr><th>Markt</th><th>Kurs</th><th>1T</th><th>1W</th><th>52W-Hoch</th><th>YTD</th></tr></thead><tbody>${(data.market_tables?.[key]??[]).map(row=>`<tr><td>${escape(row.name??row.symbol)}</td><td>${fmt(row.price,2)}</td>${['d1_pct','w1_pct','hi52w_pct','ytd_pct'].map(k=>`<td class="${tone(row[k])}">${signed(row[k],' %')}</td>`).join('')}</tr>`).join('')||'<tr><td colspan="6">Keine Daten verfügbar.</td></tr>'}</tbody></table></div></article>`).join('');
    $('sentimentPanels').innerHTML=metric('Fear & Greed',fmt(data.sentiment?.fear_greed?.score,0),data.sentiment?.fear_greed?.rating??'Keine Daten')+metric('Put/Call Ratio',fmt(data.sentiment?.put_call,2),'Aus dem bestehenden Markt-Snapshot');
    $('healthPanels').innerHTML=metric('QQQ Health',fmt(h.score)+' / 100',`${h.base_state} · ${(h.modifiers??[]).join(' · ')} · Veränderung ${signed(h.score_delta)} Punkte`)+Object.entries(h.components??{}).map(([k,v])=>metric(({trend:'Trend',breadth:'Nasdaq-100-Breite',mco:'McClellan Oscillator',mcsi:'Summation Index',high_low:'High/Low'})[k]??k,fmt(v)+' / 100',`${fmt((data.methodology?.qqq_health?.final_weights?.[k]??0)*100,0)} % Gewicht` )).join('');
    if(h.data_quality?.note)$('healthPanels').insertAdjacentHTML('beforeend',`<p class="section-note health-source-note">${escape(h.data_quality.note)}</p>`);
    const p=h.price_structure??{};
    $('qqqStructure').innerHTML=[['close','Schlusskurs'],['ema10','EMA10'],['ema20','EMA20'],['sma50','SMA50'],['sma200','SMA200'],['atr14','ATR14']].map(([k,label])=>`<div><p class="metric-description">${label}</p><p>${fmt(p[k],2)} USD</p></div>`).join('')+[['dist_ema10_pct','Abstand EMA10'],['dist_ema20_pct','Abstand EMA20'],['atr_extension','50-SMA (D) - ATR ext.']].map(([k,label])=>`<div><p class="metric-description">${label}</p><p class="${tone(p[k])}">${signed(p[k],k==='atr_extension'?'':' %')}</p></div>`).join('');
  }).catch(()=>{$('detailsDate').textContent='Daten nicht verfügbar';$('regimePanels').innerHTML='<p role="alert">Die Dashboard-Daten konnten nicht geladen werden.</p>';});
}
