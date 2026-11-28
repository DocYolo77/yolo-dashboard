import {breadthPanels} from './market-diagnostics.mjs?v=20261128e';
import {historyChart,loadOverview,fmt,signed,tone,escape} from './dashboard-charts.mjs?v=20261128b';
export const breadthSpecs=[
  {id:'mcsi',title:'McClellan Summation Index',keys:['summation_zscore_history','summation_zscore_sma10_history'],names:['MCSI (z)','10 SMA'],colors:['#ddd','#c9ba59'],dates:'summation_zscore_dates',sigma:true},
  {id:'mco',title:'McClellan Oscillator',keys:['mco_zscore_history'],names:['MCO (z)'],colors:['#bbb'],dates:'mco_zscore_dates',sigma:true},
  {id:'averages',title:'Aktien über wichtigen Durchschnitten',keys:['sma5','ema10','ema21','sma50','sma200'],names:['SMA5','EMA10','EMA21','SMA50','SMA200'],colors:['#eee','#bbb','#888','#c9ba59','#666'],percent:true,dates:'kma_dates'},
  {id:'sectors',title:'US-Sektoren · ETFs über SMA50',keys:['sector_history'],names:['11 US-Sektor-ETFs'],colors:['#ddd'],percent:true,dates:'sector_dates'},
  {id:'highlow',title:'High/Low Oscillator',keys:['hl_history'],names:['Neue Hochs minus neue Tiefs'],dates:'hl_dates',histogram:true},
];
if(typeof document!=='undefined'){
  loadOverview().then(data=>{
    const n=data.nasdaq;
    document.getElementById('breadthSummary').innerHTML=breadthPanels(data.diagnostics);
    const sector={sector_history:data.diagnostics?.sectors.history,sector_dates:data.diagnostics?.sectors.dates};
    document.getElementById('breadthDate').textContent=`Daten: ${data.meta.as_of_date} · EOD`;
    document.getElementById('breadthUniverse').textContent=`Nasdaq 100 · ${fmt(n.n_components,0)} erfasste Komponenten · Stand ${data.meta.as_of_date}. Mitgliederliste: ${n.meta?.membership_as_of??'—'} · Durchschnitte mit ausreichender Historie: SMA50 ${fmt(n.coverage_now?.sma50,0)}, SMA200 ${fmt(n.coverage_now?.sma200,0)}. Die Themenbreite im Market Regime verwendet separat die 45 Themen-ETFs.`;
    document.getElementById('breadthPanels').innerHTML=breadthSpecs.map(spec=>`<article class="card breadth-panel" id="${spec.id}"><div class="panel-heading"><h2>${spec.title}</h2><div class="series-legend" id="${spec.id}Legend"></div></div><div id="${spec.id}Chart"></div><div class="panel-footer"><span id="${spec.id}Period"></span><div class="ranges" role="group" aria-label="Zeitraum ${spec.title}">${['1M','3M','all'].map(r=>`<button type="button" data-chart="${spec.id}" data-period="${r}" aria-pressed="${r==='all'}" class="${r==='all'?'selected':''}">${r==='all'?'Alle':r}</button>`).join('')}</div></div></article>`).join('');
    for(const spec of breadthSpecs){
      let range='all';const hidden=new Set();
      const source=spec.id==='sectors'?sector:n;
      const getValues=key=>spec.id==='averages'?n.kma_history?.[key]:source[key];
      function draw(){
        const series=spec.keys.map((key,i)=>({name:spec.names[i],values:getValues(key),color:spec.colors?.[i],dashed:spec.id==='averages'&&i%2===1}));
        document.getElementById(spec.id+'Chart').innerHTML=hidden.size===series.length?'<p class="chart-unavailable">Wähle mindestens einen Durchschnitt aus.</p>':historyChart({...spec,series:series.filter((_,i)=>!hidden.has(i)),dates:source[spec.dates],range,label:spec.title,width:document.getElementById(spec.id+'Chart').clientWidth});
        const dates=source[spec.dates]??[],length=Math.min(dates.length,range==='1M'?21:range==='3M'?63:dates.length);
        document.getElementById(spec.id+'Period').textContent=length?`${dates[dates.length-length]} – ${dates.at(-1)} · ${length} Sitzungen${spec.id==='highlow'?` · ${fmt(n.new_highs,0)} neue Hochs / ${fmt(n.new_lows,0)} neue Tiefs`:''}`:'Historie fehlt';

        document.getElementById(spec.id+'Legend').innerHTML=series.map((s,i)=>`<button type="button" data-series-index="${i}" aria-pressed="${!hidden.has(i)}" style="--series-color:${s.color??'#aaa'}" class="${hidden.has(i)?'series-muted':''}">${escape(s.name)} <b class="${spec.percent?'':tone(s.values?.at(-1))}">${spec.percent?fmt(s.values?.at(-1))+' %':signed(s.values?.at(-1))}</b></button>`).join('');
        document.querySelectorAll(`[data-chart="${spec.id}"]`).forEach(b=>{const active=b.dataset.period===range;b.classList.toggle('selected',active);b.setAttribute('aria-pressed',String(active));});
      }
      window.addEventListener('resize',draw);
      document.getElementById(spec.id+'Legend').addEventListener('click',event=>{const b=event.target.closest('[data-series-index]');if(b){const i=Number(b.dataset.seriesIndex);hidden.has(i)?hidden.delete(i):hidden.add(i);draw();}});
      document.querySelectorAll(`[data-chart="${spec.id}"]`).forEach(b=>b.addEventListener('click',()=>{range=b.dataset.period;draw();}));draw();
    }
  }).catch(()=>{document.getElementById('breadthPanels').innerHTML='<p role="alert">Die Marktbreite-Daten konnten nicht geladen werden.</p>';document.getElementById('breadthDate').textContent='Daten nicht verfügbar';});
}
